// Copyright 2026 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "Frame.hpp"
#include "GpuLaunchers.hpp"
#include "GpuRuntime.hpp"
#include "SteaneLut.hpp"
#include "TransportABI.h"

#include <catch2/catch_test_macros.hpp>

using namespace catalyst::transport;
using namespace catalyst::transport::common;
using namespace catalyst::transport::coproc;

namespace {
// Runs `launcher` over `rounds` messages in `ring`'s layout, staging each request on the host the
// way a memcpy controller does, and returns the reply frames the kernel wrote.
struct Reply {
    std::vector<std::uint8_t> data;
    std::uint32_t fn_id;
    std::int32_t status;
    std::uint32_t request_id;
};
std::vector<Reply> run_kernel(CoprocessorLauncherFn launcher, frame::RingGeometry ring,
                              const std::vector<std::vector<std::uint8_t>> &requests) {
    GpuRuntime gpu(0);
    // The request ring is host-mapped like the reply ring; a second runtime owns it, so this file
    // calls no HIP API and builds as plain C++ on either HIP platform.
    GpuRuntime req_mem(0);
    const GpuRuntime::Handoff requests_ring = req_mem.alloc_handoff(ring.region_bytes());
    std::uint8_t *req_host = requests_ring.host;
    std::memset(req_host, 0, ring.region_bytes());
    void *req_dev = requests_ring.dev;
    // CUQR frames come with a flag per slot each way, after the reply ring, as gpu_verbs lays them.
    const bool cuqr = ring.mode == frame::Mode::CUQR;
    const std::size_t flag_bytes = cuqr ? 2 * ring.slots * sizeof(std::uint32_t) : 0;
    GpuRuntime::Handoff replies = gpu.alloc_handoff(ring.region_bytes() + flag_bytes);
    auto *rx_host = reinterpret_cast<std::uint32_t *>(replies.host + ring.region_bytes());
    auto *tx_host = rx_host + ring.slots;
    std::memset(rx_host, 0, flag_bytes);

    CoprocLaunchDesc desc{
        .ring = req_dev,
        .ring_slots = ring.slots,
        .handoff = replies.dev,
        .stop = replies.stop_dev,
        .total = requests.size(),
        .stream = gpu.stream(),
        .frame_mode = static_cast<std::uint32_t>(ring.mode),
        .slot_stride = ring.stride,
        .rx_flags = cuqr ? replies.dev + ring.region_bytes() : nullptr,
        .tx_flags =
            cuqr ? replies.dev + ring.region_bytes() + ring.slots * sizeof(std::uint32_t) : nullptr,
    };
    REQUIRE(launcher(&desc, nullptr) == 0);
    std::vector<Reply> out;
    for (std::uint64_t c = 0; c < requests.size(); ++c) {
        const auto expect = static_cast<std::uint32_t>(c + 1);
        std::uint8_t *slot = req_host + ring.slot_offset(c);
        frame::stage(ring, slot, /*fn_id=*/static_cast<std::uint32_t>(c + 5), requests[c].data(),
                     requests[c].size());
        frame::seal(ring, slot, expect);
        const std::size_t s = c & (ring.slots - 1);
        if (cuqr) { // what gpu_verbs does once the receive completion queue shows the request
            std::atomic_ref<std::uint32_t>(rx_host[s]).store(expect, std::memory_order_release);
            while (std::atomic_ref<std::uint32_t>(tx_host[s]).load(std::memory_order_acquire) !=
                   expect) {
            }
        }
        frame::FrameView view;
        while (!frame::poll(ring, replies.host + ring.slot_offset(c), expect, view)) {
        }
        out.push_back({std::vector<std::uint8_t>(view.data, view.data + view.len), view.fn_id,
                       view.status, view.request_id});
    }
    gpu.sync();
    return out;
}

// A send kernel's surroundings: requests staged on the host, its records, a send queue whose
// BlueFlame register is host memory, and its counters.
struct SendRig {
    static constexpr std::uint32_t QPN = 0x123;
    static constexpr std::uint32_t SIGNAL_EVERY = 4;
    frame::RingGeometry ring;
    GpuRuntime gpu{0}, req_mem{0}, bf_mem{0}, counter_mem{0};
    GpuRuntime::Handoff req, records, bf, counters;
    CoprocSendQueue sq{};

    SendRig(frame::RingGeometry ring, std::uint32_t reply_bytes, std::uint32_t slots = 64)
        : ring(ring), req(req_mem.alloc_handoff(ring.region_bytes())),
          records(
              gpu.alloc_handoff(std::max<std::size_t>(ring.region_bytes(),
                                                      REPLY_RECORDS * sizeof(CoprocReplyRecord)) +
                                2 * ring.slots * sizeof(std::uint32_t))),
          bf(bf_mem.alloc_handoff(2 * 64)), counters(counter_mem.alloc_handoff(64)) {
        sq = CoprocSendQueue{
            .blueflame = bf.dev,
            .blueflame_bytes = 64,
            .slots = slots,
            .qpn = QPN,
            .reply_bytes = reply_bytes,
            .signal_every = SIGNAL_EVERY,
            .retired = reinterpret_cast<const volatile std::uint32_t *>(counters.dev),
            .posted = reinterpret_cast<std::uint32_t *>(counters.dev) + 1,
        };
    }
    ~SendRig() {
        *records.stop_host = 1;
        gpu.sync();
    }
    std::uint32_t &retired() { return reinterpret_cast<std::uint32_t *>(counters.host)[0]; }
    std::uint32_t &posted() { return reinterpret_cast<std::uint32_t *>(counters.host)[1]; }

    // Launches the kernel as GpuCoprocessorSession::start() does; whether it took the queue.
    bool launch(CoprocessorLauncherFn launcher) {
        *records.stop_host = 0;
        sq.taken = 0;
        const bool cuqr = ring.mode == frame::Mode::CUQR;
        CoprocLaunchDesc desc{
            .ring = req.dev,
            .ring_slots = ring.slots,
            .handoff = records.dev,
            .stop = records.stop_dev,
            .total = 0,
            .stream = gpu.stream(),
            .frame_mode = static_cast<std::uint32_t>(ring.mode),
            .slot_stride = ring.stride,
            .rx_flags = cuqr ? records.dev + ring.region_bytes() : nullptr,
            .tx_flags = cuqr ? records.dev + ring.region_bytes() + ring.slots * 4 : nullptr,
            .send_queue = &sq,
        };
        REQUIRE(launcher(&desc, nullptr) == 0);
        return sq.taken != 0;
    }
    void stop() {
        *records.stop_host = 1;
        REQUIRE(within([&] { return gpu.idle(); }));
    }
    static bool within(const std::function<bool()> &done) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!done()) {
            if (std::chrono::steady_clock::now() > deadline) {
                return false;
            }
        }
        return true;
    }

    void stage(std::uint64_t c, const std::vector<std::uint8_t> &payload, std::uint32_t seq,
               std::uint64_t t_ptp_ns = 0) {
        std::uint8_t *slot = req.host + ring.slot_offset(c);
        frame::stage(ring, slot, /*fn_id=*/static_cast<std::uint32_t>(c + 5), payload.data(),
                     payload.size());
        if (ring.mode == frame::Mode::CUQR) {
            std::memcpy(slot + offsetof(frame::CuqrHeader, t_ptp_ns), &t_ptp_ns, sizeof(t_ptp_ns));
        }
        std::atomic_thread_fence(std::memory_order_release);
        frame::seal(ring, slot, seq);
    }
    CoprocReplyRecord record(std::uint64_t c, std::uint32_t seq) {
        auto &record = reinterpret_cast<CoprocReplyRecord *>(records.host)[c & (REPLY_RECORDS - 1)];
        REQUIRE(within([&] {
            return std::atomic_ref<std::uint32_t>(record.seq).load(std::memory_order_acquire) ==
                   seq;
        }));
        return record;
    }
    CoprocReplyRecord request(std::uint64_t c, const std::vector<std::uint8_t> &payload,
                              std::uint32_t seq, std::uint64_t t_ptp_ns = 0) {
        stage(c, payload, seq, t_ptp_ns);
        return record(c, seq);
    }
    // The WQE the kernel posted as its WQE number `index`, once the bulk copy has landed.
    std::array<std::uint32_t, 16> wqe(std::uint32_t index) {
        auto *half = reinterpret_cast<std::uint32_t *>(bf.host + (index & 1U) * 64);
        REQUIRE(within([&] {
            return std::atomic_ref<std::uint32_t>(half[0]).load(std::memory_order_acquire) ==
                   be32((index << 8) | 0x0a);
        }));
        std::array<std::uint32_t, 16> w{};
        std::memcpy(w.data(), half, sizeof(w));
        return w;
    }
    static std::uint32_t be32(std::uint32_t v) { return __builtin_bswap32(v); }
};
} // namespace

TEST_CASE("the GPU launchers report the frame layout they are built for") {
    CHECK(gpu_echo_launcher_info()->abi_version >= CATALYST_COPROCESSOR_LAUNCHER_MIN_ABI_VERSION);
    CHECK(gpu_steane_launcher_info()->abi_version >= CATALYST_COPROCESSOR_LAUNCHER_MIN_ABI_VERSION);
}

TEST_CASE("the GPU echo kernel answers 16 B frames with the request's payload and fn_id") {
    std::vector<std::vector<std::uint8_t>> requests;
    for (std::uint8_t r = 0; r < 3; ++r) {
        requests.push_back({r, 1, 2, 3, 4, 5, 6, 7});
    }
    const auto replies = run_kernel(gpu_echo_launcher, frame::BL16_RING, requests);
    for (std::size_t c = 0; c < requests.size(); ++c) {
        CHECK(replies[c].fn_id == c + 5);
        CHECK(replies[c].data == requests[c]);
    }
}

TEST_CASE("the GPU echo kernel answers BLV frames over 8 B, past one lap of the ring") {
    const auto ring = frame::geometry_for(frame::Mode::BLV, 300);
    std::vector<std::vector<std::uint8_t>> requests;
    for (std::uint32_t r = 0; r < ring.slots + 4; ++r) {
        std::vector<std::uint8_t> payload(300 -
                                          r % 7); // lengths vary, so a stale length would show
        for (std::size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<std::uint8_t>(i * 13 + r);
        }
        requests.push_back(payload);
    }
    const auto replies = run_kernel(gpu_echo_launcher, ring, requests);
    for (std::size_t c = 0; c < requests.size(); ++c) {
        REQUIRE(replies[c].fn_id == c + 5);
        REQUIRE(replies[c].data == requests[c]);
    }
}

TEST_CASE("the GPU echo kernel wraps a ring of the slot count it is given") {
    for (const auto mode : {frame::Mode::BL16, frame::Mode::BLV}) {
        auto ring = frame::geometry_for(mode, mode == frame::Mode::BL16 ? 8 : 64);
        ring.slots = 4;
        std::vector<std::vector<std::uint8_t>> requests;
        for (std::uint8_t r = 0; r < 3 * 4 + 1; ++r) {
            requests.push_back({r, 1, 2, 3, 4, 5, 6, 7});
        }
        const auto replies = run_kernel(gpu_echo_launcher, ring, requests);
        for (std::size_t c = 0; c < requests.size(); ++c) {
            REQUIRE(replies[c].data == requests[c]);
        }
    }
}

TEST_CASE("the GPU Steane kernel decodes an unpacked syndrome in every frame layout") {
    for (const auto ring : {frame::BL16_RING, frame::geometry_for(frame::Mode::BLV, 64),
                            frame::geometry_for(frame::Mode::CUQR, 64)}) {
        std::vector<std::vector<std::uint8_t>> requests;
        for (std::uint8_t packed = 0; packed < (1 << STEANE_CHECKS); ++packed) {
            // Check 0 is the most significant bit of the packed syndrome.
            requests.push_back({static_cast<std::uint8_t>(packed >> 2 & 1U),
                                static_cast<std::uint8_t>(packed >> 1 & 1U),
                                static_cast<std::uint8_t>(packed & 1U), 0, 0, 0, 0, 0});
        }
        const auto replies = run_kernel(gpu_steane_launcher, ring, requests);
        for (std::size_t packed = 0; packed < requests.size(); ++packed) {
            REQUIRE(replies[packed].data.size() >= sizeof(std::int64_t));
            std::int64_t qubit = 0;
            std::memcpy(&qubit, replies[packed].data.data(), sizeof(qubit));
            CHECK(qubit == STEANE_SYNDROME_TO_QUBIT[packed]);
        }
    }
}

TEST_CASE("the GPU echo kernel answers CUQR frames through the slot flags, echoing request ids") {
    const auto ring = frame::geometry_for(frame::Mode::CUQR, 300);
    std::vector<std::vector<std::uint8_t>> requests;
    for (std::uint32_t r = 0; r < ring.slots + 4; ++r) {
        std::vector<std::uint8_t> payload(300 - r % 7); // lengths vary, so a stale one would show
        for (std::size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<std::uint8_t>(i * 13 + r);
        }
        requests.push_back(payload);
    }
    const auto replies = run_kernel(gpu_echo_launcher, ring, requests);
    for (std::size_t c = 0; c < requests.size(); ++c) {
        REQUIRE(replies[c].status == 0);
        REQUIRE(replies[c].request_id == c + 1); // the request's id, echoed
        REQUIRE(replies[c].data == requests[c]);
    }
}

TEST_CASE("the GPU echo kernel sends 16 B replies itself, one inline SEND each") {
    SendRig rig(frame::BL16_RING, sizeof(Payload));
    if (!rig.launch(gpu_echo_launcher)) {
        SKIP("this GPU does not post through BlueFlame");
    }
    for (std::uint32_t c = 0; c < 2 * SendRig::SIGNAL_EVERY + 1; ++c) {
        const std::vector<std::uint8_t> payload{static_cast<std::uint8_t>(c), 1, 2, 3, 4, 5, 6, 7};
        const CoprocReplyRecord record = rig.request(c, payload, c + 1);
        const auto w = rig.wqe(c);
        std::uint64_t value = 0;
        std::memcpy(&value, payload.data(), sizeof(value));
        CHECK(w[1] == SendRig::be32((SendRig::QPN << 8) | 3));
        CHECK(w[2] == SendRig::be32((c + 1) % SendRig::SIGNAL_EVERY == 0 ? 0x08 : 0));
        CHECK(w[4] == SendRig::be32(sizeof(Payload) | 0x80000000U));
        CHECK(std::memcmp(&w[5], &value, sizeof(value)) == 0);
        CHECK(w[7] == c + 5); // decoder_id
        CHECK(w[8] == c + 1); // seq_num
        CHECK(record.answered == 1);
        CHECK(record.result == value);
    }
    rig.stop();
    CHECK(rig.posted() == 2 * SendRig::SIGNAL_EVERY + 1);
}

TEST_CASE("the GPU echo kernel sends CUQR replies itself, and refuses a request past 32 B") {
    SendRig rig(frame::geometry_for(frame::Mode::CUQR, 40),
                sizeof(frame::CuqrHeader) + PAYLOAD_DATA_BYTES);
    if (!rig.launch(gpu_echo_launcher)) {
        SKIP("this GPU does not post through BlueFlame");
    }
    const std::vector<std::uint8_t> payload{9, 8, 7, 6, 5, 4, 3, 2};
    const std::uint64_t t_ptp_ns = 0x1122334455667788ULL;
    CHECK(rig.request(0, payload, 1, t_ptp_ns).answered == 1);
    auto w = rig.wqe(0);
    CHECK(w[1] == SendRig::be32((SendRig::QPN << 8) | 4));
    CHECK(w[4] == SendRig::be32(32U | 0x80000000U));
    CHECK(w[5] == frame::CUQS_MAGIC);
    CHECK(w[6] == 0); // status
    CHECK(w[7] == 8); // result_len
    CHECK(w[8] == 1); // request_id
    CHECK(std::memcmp(&w[9], &t_ptp_ns, sizeof(t_ptp_ns)) == 0);
    CHECK(std::memcmp(&w[11], payload.data(), payload.size()) == 0);

    CHECK(rig.request(1, std::vector<std::uint8_t>(9, 1), 2).answered == 1);
    w = rig.wqe(1);
    CHECK(w[6] == 1); // status
    CHECK(w[7] == 0); // result_len
    rig.stop();
}

TEST_CASE("the GPU send kernel takes a later seq, and goes on from the WQEs posted before it") {
    SendRig rig(frame::BL16_RING, sizeof(Payload));
    rig.posted() = rig.retired() = 300; // past an 8-bit WQE index
    if (!rig.launch(gpu_echo_launcher)) {
        SKIP("this GPU does not post through BlueFlame");
    }
    const std::vector<std::uint8_t> payload(8, 1);
    CHECK(rig.request(0, payload, 1).seq == 1);
    CHECK(rig.request(1, payload, 3).seq == 3); // seq 2 was lost
    CHECK(rig.wqe(301)[8] == 3);
    rig.stop();
    CHECK(rig.posted() == 302);
}

TEST_CASE("the GPU send kernel keeps REPLY_RECORDS records, also for a one-slot ring") {
    frame::RingGeometry ring = frame::BL16_RING;
    ring.slots = 1; // as HSB writes a polled frame
    SendRig rig(ring, sizeof(Payload));
    if (!rig.launch(gpu_echo_launcher)) {
        SKIP("this GPU does not post through BlueFlame");
    }
    const std::vector<std::uint8_t> payload(8, 1);
    CHECK(rig.request(0, payload, 1).seq == 1);
    CHECK(rig.request(1, payload, 2).seq == 2);
    CHECK(rig.record(0, 1).seq == 1); // not overwritten by request 1's
    rig.stop();
}

TEST_CASE(
    "the GPU send kernel waits for the NIC to retire a full queue, and stops while it waits") {
    SendRig rig(frame::BL16_RING, sizeof(Payload), /*slots=*/8);
    if (!rig.launch(gpu_echo_launcher)) {
        SKIP("this GPU does not post through BlueFlame");
    }
    const std::vector<std::uint8_t> payload(8, 1);
    for (std::uint32_t c = 0; c < 8; ++c) {
        rig.request(c, payload, c + 1);
    }
    rig.retired() = 4;
    for (std::uint32_t c = 8; c < 12; ++c) {
        rig.request(c, payload, c + 1);
    }
    CHECK(rig.wqe(11)[8] == 12);
    rig.stage(12, payload, 13);
    std::this_thread::sleep_for(std::chrono::milliseconds(10)); // the kernel takes it and waits
    *rig.records.stop_host = 1;
    CHECK(rig.record(12, 13).answered == 0);
    REQUIRE(SendRig::within([&] { return rig.gpu.idle(); }));
    CHECK(rig.posted() == 12);
}

TEST_CASE("a GPU launcher leaves a send queue it cannot serve to the host") {
    for (const auto &[ring, reply_bytes] :
         {std::pair{frame::geometry_for(frame::Mode::BLV, 64), 32U},
          std::pair{frame::BL16_RING, 48U},
          std::pair{frame::geometry_for(frame::Mode::CUQR, 4), 28U}}) {
        SendRig rig(ring, reply_bytes);
        CHECK_FALSE(rig.launch(gpu_echo_launcher));
        rig.stop();
    }
}
