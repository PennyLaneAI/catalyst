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
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "Context.hpp"
#include "CpuControllerSession.hpp"
#include "CpuCoprocessorSession.hpp"
#include "Frame.hpp"
#include "HsbWire.hpp"
#include "OobSocket.hpp"
#include "PeerLink.hpp"
#include "WireProtocol.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <infiniband/verbs.h>

using namespace catalyst::transport;
using namespace catalyst::transport::cpu_verbs;
using namespace catalyst::transport::common; // DEMO_SYNDROME

static bool have_rxe() {
    int n = 0;
    ibv_device **devs = ibv_get_device_list(&n);
    bool found = false;
    for (int i = 0; i < n; i++) {
        if (std::string(ibv_get_device_name(devs[i])) == "rxe0") {
            found = true;
        }
    }
    if (devs) {
        ibv_free_device_list(devs);
    }
    return found;
}

// A custom coprocessor function (bitwise-invert) to exercise the set_coprocessor_fn
// path with a non-null, non-echo function.
static std::size_t invert_fn(const void *in, std::size_t in_len, std::uint32_t /*fn_id*/, void *out,
                             std::size_t out_cap, void * /*ctx*/) {
    std::uint64_t v = 0;
    std::memcpy(&v, in, std::min(in_len, sizeof(v)));
    v = ~v;
    const std::size_t n = std::min(out_cap, sizeof(v));
    std::memcpy(out, &v, n);
    return n;
}

TEST_CASE("controller and coprocessor connect: both reach INIT and open the "
          "OOB channel",
          "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    const std::uint16_t port = 18590;
    int coproc_rc = -99;
    std::thread t([&] {
        CpuCoprocessorSession coproc("rxe0", 1);
        ConnectInfo ci{
            .peer = "127.0.0.1",
            .oob_port = port,
        };
        coproc_rc = coproc.connect(ci);
    });
    CpuControllerSession controller("rxe0", 1);
    ConnectInfo ci{
        .peer = "127.0.0.1",
        .oob_port = port,
    };
    int controller_rc = controller.connect(ci);
    t.join();
    REQUIRE(controller_rc == 0);
    REQUIRE(coproc_rc == 0);
}

TEST_CASE("alloc_memory registers host RAM and exchange_keys swaps regions", "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    const std::uint16_t port = 18591;
    const std::size_t SIZE = frame::BL16_RING.region_bytes();
    std::uint32_t coproc_rkey = 0;
    std::uint64_t coproc_peer_addr = 0;
    std::uint64_t coproc_peer_size = 0;
    std::thread t([&] {
        CpuCoprocessorSession coproc("rxe0", 1);
        ConnectInfo ci{
            .peer = "127.0.0.1",
            .oob_port = port,
        };
        coproc.connect(ci);
        MemRegion m = coproc.alloc_memory(SIZE, MemKind::CpuRam);
        coproc_rkey = m.rkey;
        PeerRef p = coproc.exchange_keys(m);
        coproc_peer_addr = p.remote_addr;
        coproc_peer_size = p.size;
    });
    CpuControllerSession controller("rxe0", 1);
    ConnectInfo ci{
        .peer = "127.0.0.1",
        .oob_port = port,
    };
    controller.connect(ci);
    MemRegion mine = controller.alloc_memory(SIZE, MemKind::CpuRam);
    PeerRef peer = controller.exchange_keys(mine);
    t.join();

    REQUIRE(mine.addr != nullptr);
    REQUIRE(mine.lkey != 0);
    REQUIRE(mine.rkey != 0);
    REQUIRE(peer.size == SIZE);
    REQUIRE(peer.rkey == coproc_rkey);
    REQUIRE(coproc_peer_addr == reinterpret_cast<std::uint64_t>(mine.addr));
    REQUIRE(coproc_peer_size == SIZE);
}

TEST_CASE("round-trip: coprocessor gets request, controller gets bounced reply",
          "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    const std::uint16_t port = 18593;
    const std::size_t SIZE = frame::BL16_RING.region_bytes();
    std::uint64_t coproc_got = 0;
    std::thread t([&] {
        CpuCoprocessorSession coproc("rxe0", 1);
        ConnectInfo ci{
            .peer = "127.0.0.1",
            .oob_port = port,
        };
        coproc.connect(ci);
        MemRegion m = coproc.alloc_memory(SIZE, MemKind::CpuRam);
        PeerRef p = coproc.exchange_keys(m);
        ChannelDesc desc{
            .transport = "rdma",
        };
        coproc.establish_channel(desc, m, p);
        coproc.set_coprocessor_fn(nullptr, nullptr); // built-in echo
        coproc.start();
        void *outs[1] = {&coproc_got};
        std::uint64_t obytes[1] = {sizeof(coproc_got)};
        coproc.collect(outs, obytes, 1);
        coproc.stop();
    });
    CpuControllerSession controller("rxe0", 1);
    ConnectInfo ci{
        .peer = "127.0.0.1",
        .oob_port = port,
    };
    controller.connect(ci);
    MemRegion m = controller.alloc_memory(SIZE, MemKind::CpuRam);
    PeerRef p = controller.exchange_keys(m);
    ChannelDesc desc{
        .transport = "rdma",
    };
    controller.establish_channel(desc, m, p);
    controller.commit_work_item(0, sizeof(std::uint64_t), sizeof(std::uint64_t));
    controller.start();
    const std::uint64_t syndrome = DEMO_SYNDROME;
    std::memcpy(controller.data_slot(), &syndrome, sizeof(syndrome));
    controller.kick(0);
    std::uint64_t controller_got = 0;
    void *outs[1] = {&controller_got};
    std::uint64_t obytes[1] = {sizeof(controller_got)};
    controller.collect(outs, obytes, 1);
    controller.stop();
    t.join();

    REQUIRE(coproc_got == DEMO_SYNDROME);
    REQUIRE(controller_got == DEMO_SYNDROME); // echoed back unchanged
}

TEST_CASE("round-trip with a custom coprocessor function runs on the coprocessor",
          "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    const std::uint16_t port = 18595;
    const std::size_t SIZE = frame::BL16_RING.region_bytes();
    std::thread t([&] {
        CpuCoprocessorSession coproc("rxe0", 1);
        ConnectInfo ci{
            .peer = "127.0.0.1",
            .oob_port = port,
        };
        coproc.connect(ci);
        MemRegion m = coproc.alloc_memory(SIZE, MemKind::CpuRam);
        PeerRef p = coproc.exchange_keys(m);
        ChannelDesc desc{
            .transport = "rdma",
        };
        coproc.establish_channel(desc, m, p);
        coproc.set_coprocessor_fn(invert_fn, nullptr);
        coproc.start();
        std::uint64_t got = 0;
        void *outs[1] = {&got};
        std::uint64_t obytes[1] = {sizeof(got)};
        coproc.collect(outs, obytes, 1);
        coproc.stop();
    });
    CpuControllerSession controller("rxe0", 1);
    ConnectInfo ci{
        .peer = "127.0.0.1",
        .oob_port = port,
    };
    controller.connect(ci);
    MemRegion m = controller.alloc_memory(SIZE, MemKind::CpuRam);
    PeerRef p = controller.exchange_keys(m);
    ChannelDesc desc{
        .transport = "rdma",
    };
    controller.establish_channel(desc, m, p);
    controller.commit_work_item(0, sizeof(std::uint64_t), sizeof(std::uint64_t));
    controller.start();
    const std::uint64_t syndrome = DEMO_SYNDROME;
    std::memcpy(controller.data_slot(), &syndrome, sizeof(syndrome));
    controller.kick(0);
    std::uint64_t got = 0;
    void *outs[1] = {&got};
    std::uint64_t obytes[1] = {sizeof(got)};
    controller.collect(outs, obytes, 1);
    controller.stop();
    t.join();

    REQUIRE(got == ~DEMO_SYNDROME); // controller received the coprocessor's result
    REQUIRE(got != DEMO_SYNDROME);  // and it is not a mere echo
}

// Replies with each payload byte plus the fn_id, for as many bytes as the reply holds, and
// records the payload length it was handed.
static std::size_t g_blv_len = 0;
static std::size_t add_fn_id(const void *in, std::size_t in_len, std::uint32_t fn_id, void *out,
                             std::size_t out_cap, void * /*ctx*/) {
    g_blv_len = in_len;
    const std::size_t n = std::min(in_len, out_cap);
    for (std::size_t i = 0; i < n; ++i) {
        static_cast<std::uint8_t *>(out)[i] =
            static_cast<std::uint8_t>(static_cast<const std::uint8_t *>(in)[i] + fn_id);
    }
    return n;
}

TEST_CASE("cpu_verbs carries messages larger than 8 B in BLV frames", "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    namespace frame = catalyst::transport::common::frame;
    // 64 B fits a 128 B slot and is sent inline; 1000 B needs a 2 KiB slot, sent from the
    // registered buffer because it exceeds the queue pair's inline capacity.
    for (const std::size_t in_bytes : {std::size_t{64}, std::size_t{1000}}) {
        const std::size_t out_bytes = in_bytes / 2;
        const auto ring = frame::geometry_for(frame::Mode::BLV, in_bytes);
        const auto port = static_cast<std::uint16_t>(in_bytes == 64 ? 18598 : 18599);
        std::thread t([&] {
            CpuCoprocessorSession coproc("rxe0", 1, ring);
            coproc.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = port});
            MemRegion m = coproc.alloc_memory(ring.region_bytes(), MemKind::CpuRam);
            PeerRef p = coproc.exchange_keys(m);
            coproc.establish_channel(ChannelDesc{.transport = "rdma"}, m, p);
            coproc.set_coprocessor_fn(add_fn_id, nullptr);
            coproc.start();
            std::uint64_t first = 0;
            void *outs[1] = {&first};
            std::uint64_t obytes[1] = {sizeof(first)};
            coproc.collect(outs, obytes, 1);
            coproc.stop();
        });
        CpuControllerSession controller("rxe0", 1, ring);
        controller.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = port});
        MemRegion m = controller.alloc_memory(ring.region_bytes(), MemKind::CpuRam);
        PeerRef p = controller.exchange_keys(m);
        controller.establish_channel(ChannelDesc{.transport = "rdma"}, m, p);
        controller.commit_work_item(0, in_bytes, out_bytes);
        controller.start();
        std::vector<std::uint8_t> request(in_bytes);
        for (std::size_t i = 0; i < in_bytes; ++i) {
            request[i] = static_cast<std::uint8_t>(i);
        }
        controller.write_data_slot(request.data(), in_bytes, /*decoder_id=*/3);
        controller.kick(0);
        std::vector<std::uint8_t> reply(out_bytes);
        void *outs[1] = {reply.data()};
        std::uint64_t obytes[1] = {out_bytes};
        REQUIRE(controller.collect(outs, obytes, 1) == 0);
        controller.stop();
        t.join();

        CHECK(g_blv_len == in_bytes); // the payload's own length, not a padded frame
        for (std::size_t i = 0; i < out_bytes; ++i) {
            REQUIRE(reply[i] == static_cast<std::uint8_t>(i + 3));
        }
    }
}

namespace frame = catalyst::transport::common::frame;

// A coprocessor serving `fn` until it has answered `served` messages, and a controller of `bytes` B
// messages, over rxe0 in the layout `ring` sets; `drive` runs the controller's rounds.
template <class Drive>
static void rxe_pair(const frame::RingGeometry &ring, CoprocessorFn fn, std::uint16_t port,
                     std::size_t bytes, std::uint64_t served, Drive drive) {
    std::thread t([&] {
        CpuCoprocessorSession coproc("rxe0", 1, ring);
        coproc.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = port});
        MemRegion m = coproc.alloc_memory(ring.region_bytes(), MemKind::CpuRam);
        PeerRef p = coproc.exchange_keys(m);
        coproc.establish_channel(ChannelDesc{.transport = "rdma"}, m, p);
        coproc.set_coprocessor_fn(fn, nullptr);
        coproc.start();
        while (coproc.completed() < served) {
            std::this_thread::yield();
        }
        coproc.stop();
    });
    CpuControllerSession controller("rxe0", 1, ring);
    controller.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = port});
    MemRegion m = controller.alloc_memory(ring.region_bytes(), MemKind::CpuRam);
    PeerRef p = controller.exchange_keys(m);
    controller.establish_channel(ChannelDesc{.transport = "rdma"}, m, p);
    controller.commit_work_item(0, bytes, bytes);
    controller.start();
    drive(controller);
    controller.stop();
    t.join();
}

// Runs `rounds` CUQR round trips of `bytes` B, checking each reply.
static void cuqr_echo(std::size_t bytes, std::uint16_t port, std::uint32_t rounds,
                      std::uint32_t slots = 256) {
    auto ring = frame::geometry_for(frame::Mode::CUQR, bytes);
    ring.slots = slots;
    rxe_pair(ring, add_fn_id, port, bytes, rounds, [&](CpuControllerSession &controller) {
        std::vector<std::uint8_t> request(bytes), reply(bytes);
        for (std::uint32_t r = 0; r < rounds; ++r) {
            for (std::size_t i = 0; i < bytes; ++i) {
                request[i] = static_cast<std::uint8_t>(i * 7 + r);
            }
            controller.write_data_slot(request.data(), bytes, /*decoder_id=*/2);
            controller.kick(0);
            void *outs[1] = {reply.data()};
            std::uint64_t obytes[1] = {bytes};
            REQUIRE(controller.collect(outs, obytes, 1) == 0);
            for (std::size_t i = 0; i < bytes; ++i) {
                REQUIRE(reply[i] == static_cast<std::uint8_t>(request[i] + 2));
            }
        }
    });
}

TEST_CASE("cpu_verbs carries CUQR frames by write with immediate", "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    // 64 B goes inline, 4 KiB from the registered buffer; 300 rounds pass a 256-slot ring, so
    // receive requests must be reposted. 20 rounds wrap an 8-slot ring twice.
    cuqr_echo(64, 18720, 300);
    cuqr_echo(4096, 18721, 300);
    cuqr_echo(232, 18722, 20, /*slots=*/8);
}

// Fails fn 7 with the ABI's error value, answers fn 8 with an empty result, adds fn_id otherwise.
static std::size_t fail_on_fn_7(const void *in, std::size_t in_len, std::uint32_t fn_id, void *out,
                                std::size_t out_cap, void *ctx) {
    if (fn_id == 7) {
        return COPROCESSOR_FN_ERROR;
    }
    return fn_id == 8 ? 0 : add_fn_id(in, in_len, fn_id, out, out_cap, ctx);
}

TEST_CASE("a CUQR coprocessor answers a failing function with a status and keeps serving",
          "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    const auto ring = frame::geometry_for(frame::Mode::CUQR, 8);
    rxe_pair(ring, fail_on_fn_7, 18740, 8, 3, [](CpuControllerSession &controller) {
        std::uint64_t word = 5, reply = 0;
        void *outs[1] = {&reply};
        std::uint64_t obytes[1] = {8};
        controller.write_data_slot(&word, 8, /*decoder_id=*/7);
        controller.kick(0);
        CHECK_THROWS_WITH(controller.collect(outs, obytes, 1),
                          Catch::Matchers::ContainsSubstring("status 1"));
        controller.write_data_slot(&word, 8, /*decoder_id=*/8); // an empty result is not a failure
        controller.kick(0);
        reply = 0xFFFF;
        REQUIRE(controller.collect(outs, obytes, 1) == 0);
        CHECK(reply == 0);
        controller.write_data_slot(&word, 8, /*decoder_id=*/1); // the coprocessor is still serving
        controller.kick(0);
        REQUIRE(controller.collect(outs, obytes, 1) == 0);
        CHECK(reply == 0x0101010101010106ULL); // add_fn_id adds fn_id 1 to every byte of 5
    });
}

TEST_CASE("an idle CUQR coprocessor stops promptly", "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    const auto ring = frame::geometry_for(frame::Mode::CUQR, 8);
    std::thread t([&] {
        CpuControllerSession controller("rxe0", 1, ring);
        controller.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = 18760});
        MemRegion m = controller.alloc_memory(ring.region_bytes(), MemKind::CpuRam);
        PeerRef p = controller.exchange_keys(m);
        controller.establish_channel(ChannelDesc{.transport = "rdma"}, m, p);
    });
    CpuCoprocessorSession coproc("rxe0", 1, ring);
    coproc.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = 18760});
    MemRegion m = coproc.alloc_memory(ring.region_bytes(), MemKind::CpuRam);
    PeerRef p = coproc.exchange_keys(m);
    coproc.establish_channel(ChannelDesc{.transport = "rdma"}, m, p);
    t.join();
    coproc.start(); // waits on its receive completion queue; nothing arrives
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto t0 = std::chrono::steady_clock::now();
    coproc.stop();
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1));
}

// Echoes a request of 0xEE bytes in full, and only the first half of any other.
static std::size_t half_fn(const void *in, std::size_t in_len, std::uint32_t /*fn_id*/, void *out,
                           std::size_t /*out_cap*/, void * /*ctx*/) {
    const std::size_t n = *static_cast<const std::uint8_t *>(in) == 0xEE ? in_len : in_len / 2;
    std::memcpy(out, in, n);
    return n;
}

TEST_CASE("a short CUQR reply reads as zeros past its length, also after the ring wraps",
          "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    const auto ring = frame::geometry_for(frame::Mode::CUQR, 64);
    constexpr std::uint32_t rounds = 300; // past a 256-slot lap
    rxe_pair(ring, half_fn, 18770, 64, rounds, [&](CpuControllerSession &controller) {
        std::vector<std::uint8_t> request(64), reply(64);
        for (std::uint32_t r = 0; r < rounds; ++r) {
            // The first lap's replies fill the slot; the second lap's are half as long, so a tail
            // left over from the first lap would show.
            const bool first_lap = r < ring.slots;
            std::memset(request.data(), first_lap ? 0xEE : 0x11, request.size());
            controller.write_data_slot(request.data(), 64, 0);
            controller.kick(0);
            // Odd rounds collect in place, as compiled programs do; even rounds copy out.
            auto *out = static_cast<std::uint8_t *>(r % 2 ? controller.reply_slot() : reply.data());
            void *outs[1] = {out};
            std::uint64_t obytes[1] = {64};
            REQUIRE(controller.collect(outs, obytes, 1) == 0);
            for (std::size_t i = 32; i < 64; ++i) {
                REQUIRE(out[i] == (first_lap ? 0xEE : 0));
            }
        }
    });
}

TEST_CASE("collect refuses a reply capacity larger than the frame, also in place",
          "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    std::uint16_t port = 18780;
    for (const auto mode : {frame::Mode::BL16, frame::Mode::BLV, frame::Mode::CUQR}) {
        const auto ring = frame::geometry_for(mode, 8);
        rxe_pair(ring, add_fn_id, port++, 8, 2, [&](CpuControllerSession &controller) {
            std::uint64_t word = 5, reply = 0;
            for (const bool in_place : {false, true}) {
                controller.write_data_slot(&word, 8, /*decoder_id=*/1);
                controller.kick(0);
                void *outs[1] = {in_place ? controller.reply_slot() : &reply};
                std::uint64_t obytes[1] = {frame::data_capacity(ring) + 1};
                CHECK_THROWS_WITH(controller.collect(outs, obytes, 1),
                                  Catch::Matchers::ContainsSubstring("exceeds"));
            }
        });
    }
}

// Plays the HSB board against a CUQR coprocessor over rxe0: the handshake, then each request as a
// plain UC write of one 64 B beat into the one slot, as HSB's are, and each reply taken as a SEND.
TEST_CASE("a CUQR coprocessor facing HSB polls one slot and replies by SEND", "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    namespace hsb = catalyst::transport::common::hsb;
    constexpr std::uint16_t port = 18790;
    constexpr std::uint32_t rounds = 20, fn_id = 3, arg_len = 8;
    std::atomic<bool> quit{false};
    std::thread t([&] {
        CpuCoprocessorSession coproc(make_coprocessor_link(
            "dev=rxe0;gid=1;peer=hsb;frame=cuqr;frame_payload=8", "cpu_verbs"));
        coproc.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = port});
        MemRegion m = coproc.alloc_memory(0, MemKind::CpuRam);
        PeerRef p = coproc.exchange_keys(m);
        coproc.establish_channel(ChannelDesc{.transport = "rdma"}, m, p);
        coproc.set_coprocessor_fn(add_fn_id, nullptr);
        coproc.start();
        while (coproc.completed() < rounds && !quit) {
            std::this_thread::yield();
        }
        coproc.stop();
    });
    // Stops the coprocessor however the test ends, a failed REQUIRE included.
    struct Joiner {
        std::thread &t;
        std::atomic<bool> &quit;
        ~Joiner() {
            quit = true;
            t.join();
        }
    } joiner{t, quit};

    // The handshake: HostInfo in, FpgaInfo out (this QP stands in for HSB's sensor-TX), Ready in.
    FdGuard fd = tcp_connect("127.0.0.1", port);
    hsb::HostInfo hi{};
    recv_exact(fd.get(), &hi, sizeof(hi));
    REQUIRE(hi.magic == hsb::HS_MAGIC);
    REQUIRE(hi.imm == 0);
    REQUIRE(hi.frame == static_cast<std::uint32_t>(frame::Mode::CUQR));
    REQUIRE(hi.ring_iova == 0);
    REQUIRE(hi.ring_slots == 1);
    REQUIRE(hi.ring_pitch == hsb::SLOT_BYTES);
    auto ctx = std::make_shared<Context>("rxe0");
    auto pd = std::make_shared<ProtectionDomain>(ctx);
    auto cq = std::make_shared<CompletionQueue>(ctx, 64);
    QueuePair qp(pd, cq, cq, 16, hsb::FRAME_BYTES, QpType::UC, 16);
    qp.to_init(1);
    const Ipv4Gid me = ctx->ipv4_gid(1, 1);
    hsb::FpgaInfo fo{};
    fo.magic = hsb::HS_MAGIC;
    fo.version = hsb::HS_VERSION;
    fo.ip = me.ip;
    std::memcpy(fo.mac, me.mac, sizeof(fo.mac));
    fo.qpn = qp.qpn();
    fo.frame_bytes = hsb::FRAME_BYTES;
    fo.reply_bytes = sizeof(frame::CuqrHeader) + arg_len;
    fo.seq_off = offsetof(frame::CuqrHeader, request_id);
    send_exact(fd.get(), &fo, sizeof(fo));
    hsb::Ready rd{};
    recv_exact(fd.get(), &rd, sizeof(rd));
    REQUIRE(rd.magic == hsb::HS_MAGIC);
    const ibv_gid dgid = ipv4_mapped_gid(hi.ip);
    qp.to_rtr(hi.qpn, 0, dgid.raw, 1, 1, IBV_MTU_1024);
    qp.to_rts(0);

    // One 64 B request beat, then the reply.
    std::vector<std::uint8_t> buf(2 * hsb::FRAME_BYTES, 0);
    std::uint8_t *req = buf.data(), *rep = buf.data() + hsb::FRAME_BYTES;
    MemoryRegion mr(pd, buf.data(), buf.size(), MemAccess::LOCAL_WRITE);
    for (std::uint32_t n = 0; n < rounds; ++n) {
        ibv_sge rsge{.addr = reinterpret_cast<std::uint64_t>(rep),
                     .length = hsb::FRAME_BYTES,
                     .lkey = mr.lkey()};
        ibv_recv_wr rwr{.sg_list = &rsge, .num_sge = 1};
        ibv_recv_wr *rbad = nullptr;
        REQUIRE(ibv_post_recv(qp.get(), &rwr, &rbad) == 0);

        const frame::CuqrHeader h{.magic = frame::CUQR_MAGIC,
                                  .word = fn_id,
                                  .len = arg_len,
                                  .request_id = n + 1,
                                  .t_ptp_ns = 0};
        std::memset(req, 0, hsb::FRAME_BYTES);
        std::memcpy(req, &h, sizeof(h));
        for (std::uint32_t i = 0; i < arg_len; ++i) {
            req[sizeof(h) + i] = static_cast<std::uint8_t>(n * 5 + i);
        }
        ibv_sge sge{.addr = reinterpret_cast<std::uint64_t>(req),
                    .length = hsb::FRAME_BYTES,
                    .lkey = mr.lkey()};
        ibv_send_wr wr{};
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.wr.rdma.remote_addr = hi.ring_iova;
        wr.wr.rdma.rkey = hi.rkey;
        ibv_send_wr *bad = nullptr;
        REQUIRE(ibv_post_send(qp.get(), &wr, &bad) == 0);

        // The write's completion and the reply's. A lost reply fails the test instead of hanging
        // it.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        bool replied = false;
        for (int done = 0; done < 2;) {
            ibv_wc wc{};
            const int got = ibv_poll_cq(cq->get(), 1, &wc);
            REQUIRE(got >= 0);
            if (got == 0) {
                REQUIRE(std::chrono::steady_clock::now() < deadline);
                continue;
            }
            REQUIRE(wc.status == IBV_WC_SUCCESS);
            if (wc.opcode == IBV_WC_RECV) {
                CHECK(wc.byte_len == fo.reply_bytes);
                replied = true;
            }
            ++done;
        }
        REQUIRE(replied);
        frame::CuqrHeader r{};
        std::memcpy(&r, rep, sizeof(r));
        REQUIRE(r.magic == frame::CUQS_MAGIC);
        REQUIRE(r.word == 0); // status
        REQUIRE(r.len == arg_len);
        REQUIRE(r.request_id == n + 1);
        for (std::uint32_t i = 0; i < arg_len; ++i) {
            REQUIRE(rep[sizeof(r) + i] == static_cast<std::uint8_t>(req[sizeof(h) + i] + fn_id));
        }
    }
}

TEST_CASE("cpu_verbs wraps a ring of the slot count its config sets", "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    namespace frame = catalyst::transport::common::frame;
    std::uint16_t port = 18610;
    for (const std::uint32_t slots : {1u, 8u}) {
        for (const std::size_t bytes : {std::size_t{8}, std::size_t{64}}) {
            auto ring =
                frame::geometry_for(bytes > 8 ? frame::Mode::BLV : frame::Mode::BL16, bytes);
            ring.slots = slots;
            ++port;
            std::atomic<bool> done{false};
            std::thread t([&] {
                CpuCoprocessorSession coproc("rxe0", 1, ring);
                coproc.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = port});
                MemRegion m = coproc.alloc_memory(ring.region_bytes(), MemKind::CpuRam);
                PeerRef p = coproc.exchange_keys(m);
                coproc.establish_channel(ChannelDesc{.transport = "rdma"}, m, p);
                coproc.set_coprocessor_fn(invert_fn, nullptr);
                coproc.start();
                while (!done.load()) {
                    std::this_thread::yield();
                }
                coproc.stop();
            });
            CpuControllerSession controller("rxe0", 1, ring);
            controller.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = port});
            MemRegion m = controller.alloc_memory(ring.region_bytes(), MemKind::CpuRam);
            PeerRef p = controller.exchange_keys(m);
            controller.establish_channel(ChannelDesc{.transport = "rdma"}, m, p);
            controller.commit_work_item(0, bytes, bytes);
            controller.start();
            // Enough rounds to reuse every slot several times.
            for (std::uint64_t round = 0; round < 3 * slots + 1; ++round) {
                std::vector<std::uint8_t> request(bytes, 0);
                const std::uint64_t word = 0x2000 + round;
                std::memcpy(request.data(), &word, sizeof(word));
                controller.write_data_slot(request.data(), bytes, /*decoder_id=*/0);
                controller.kick(0);
                std::vector<std::uint8_t> reply(bytes, 0);
                void *outs[1] = {reply.data()};
                std::uint64_t obytes[1] = {bytes};
                REQUIRE(controller.collect(outs, obytes, 1) == 0);
                std::uint64_t got = 0;
                std::memcpy(&got, reply.data(), sizeof(got));
                REQUIRE(got == ~word);
            }
            controller.stop();
            done.store(true);
            t.join();
        }
    }
}

TEST_CASE("cpu_verbs refuses a peer with a different slot count", "[cpu_libibverbs]") {
    if (!have_rxe()) {
        SKIP("no rxe0 RDMA device");
    }
    namespace frame = catalyst::transport::common::frame;
    const auto ring = frame::BL16_RING;
    auto other = ring;
    other.slots = 8;
    const std::uint16_t port = 18620;
    std::thread t([&] {
        CpuCoprocessorSession coproc("rxe0", 1, ring);
        coproc.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = port});
        MemRegion m = coproc.alloc_memory(ring.region_bytes(), MemKind::CpuRam);
        CHECK_THROWS_WITH(coproc.exchange_keys(m), Catch::Matchers::ContainsSubstring("slots"));
    });
    CpuControllerSession controller("rxe0", 1, other);
    controller.connect(ConnectInfo{.peer = "127.0.0.1", .oob_port = port});
    MemRegion m = controller.alloc_memory(other.region_bytes(), MemKind::CpuRam);
    CHECK_THROWS_WITH(controller.exchange_keys(m), Catch::Matchers::ContainsSubstring("slots"));
    t.join();
}
