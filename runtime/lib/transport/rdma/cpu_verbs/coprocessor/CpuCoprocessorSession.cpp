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

#include "CpuCoprocessorSession.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <type_traits>
#include <utility>

#include "BalboaLink.hpp"
#include "Error.hpp"
#include "HsbLink.hpp"
#include "RcLink.hpp"
#include "RealtimeThread.hpp"
#include "WireProtocol.hpp"

#include <unistd.h>

namespace catalyst::transport::cpu_verbs {
using namespace catalyst::transport::common;

CpuCoprocessorSession::CpuCoprocessorSession(std::string dev, int gid_idx, frame::RingGeometry ring)
    : CpuCoprocessorSession(std::make_unique<RcLink>(std::move(dev), gid_idx, "cpu_verbs",
                                                     RcLink::Side::Coprocessor, ring)) {}

CpuCoprocessorSession::CpuCoprocessorSession(std::unique_ptr<PeerLink> link)
    : link_(std::move(link)), ring_(link_->ring()) {
    TP_CHECK(link_->peer() != Peer::HSB || !static_cast<const HsbLink &>(*link_).signaled(),
             "cpu_verbs: the session polls HSB's requests, so its config cannot set hsb_imm=1");
}

int CpuCoprocessorSession::connect(const ConnectInfo &info) {
    link_->connect(info);
    return 0;
}

MemRegion CpuCoprocessorSession::alloc_memory(std::size_t size, MemKind kind) {
    TP_CHECK(kind == MemKind::CpuRam, "cpu_verbs: only MemKind::CpuRam supported");
    // The peer writes a ring of frames into the region, which may be larger than asked for. It is
    // zeroed, so no stale seq looks like a request, and page-aligned (64 KiB pages on Grace).
    size = std::max(size, ring_.region_bytes());
    const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const std::size_t rounded = (size + page - 1) / page * page;
    void *buf = std::aligned_alloc(page, rounded);
    TP_CHECK_ERRNO(buf, "aligned_alloc(%zu)", rounded);
    std::memset(buf, 0, rounded);
    regions_.emplace_back(link_->pd(), buf, size, link_->ring_iova(buf), MemAccess::REMOTE_WRITE,
                          std::shared_ptr<void>(buf, std::free));
    const MemoryRegion &mr = regions_.back();
    return MemRegion{
        .addr = buf,
        .size = size,
        .lkey = mr.lkey(),
        .rkey = mr.rkey(),
        .kind = MemKind::CpuRam,
    };
}

PeerRef CpuCoprocessorSession::exchange_keys(const MemRegion &local) {
    return link_->exchange(local);
}

void CpuCoprocessorSession::establish_channel(const ChannelDesc &desc, const MemRegion &local,
                                              const PeerRef &peer) {
    TP_CHECK(desc.transport == "rdma", "cpu_verbs: only transport \"rdma\" supported");
    ring_buf_ = static_cast<std::uint8_t *>(local.addr);
    link_->establish(local, peer);
}

void CpuCoprocessorSession::set_coprocessor_fn(CoprocessorFn fn, void *ctx) {
    coproc_fn_ = fn;
    coproc_ctx_ = ctx;
}

void CpuCoprocessorSession::start() {
    stop();
    failed_.store(false, std::memory_order_relaxed);
    error_ = nullptr;
    completed_.store(0, std::memory_order_relaxed);
    last_word_.store(0, std::memory_order_relaxed);
    // jthread injects the stop_token. A data-path TP_CHECK throws TransportError;
    // it must not escape the thread function (that would std::terminate).
    // Capture it into error_ and publish via failed_ (release) so collect()
    // can rethrow the real exception.
    auto body = [this](std::stop_token st) {
        try {
            run(st);
        } catch (...) {
            error_ = std::current_exception();
            failed_.store(true, std::memory_order_release);
        }
    };
    engine_ = std::jthread(body);
}

int CpuCoprocessorSession::collect(void *const *replies, const std::uint64_t *replies_bytes,
                                   std::size_t n) {
    while (completed_.load(std::memory_order_acquire) == 0) {
        if (failed_.load(std::memory_order_acquire)) {
            std::rethrow_exception(error_); // surface the engine's real error
        }
        if (!engine_.joinable() || engine_.get_stop_token().stop_requested()) {
            break;
        }
        std::this_thread::yield();
    }
    if (failed_.load(std::memory_order_acquire)) {
        std::rethrow_exception(error_);
    }
    // Stopped before any round completed -> no data (non-exceptional).
    if (completed_.load(std::memory_order_acquire) == 0) {
        return -1;
    }
    if (n > 0 && replies && replies[0]) {
        const std::uint64_t w = last_word_.load(std::memory_order_relaxed);
        const std::size_t cap = replies_bytes ? replies_bytes[0] : sizeof(w);
        TP_CHECK(cap <= sizeof(w), "reply capacity (%zu) exceeds the %zu B payload", cap,
                 sizeof(w));
        std::memcpy(replies[0], &w, cap);
    }
    return 0;
}

void CpuCoprocessorSession::stop() {
    if (engine_.joinable()) {
        engine_.request_stop();
        engine_.join();
    }
}

// The loop is compiled once per link and frame mode, and calls the final link directly.
void CpuCoprocessorSession::run(std::stop_token st) {
    pin_thread(pin_cpu_, pin_realtime_);
    if (ring_.stream) {
        return serve_stream(*link_, st);
    }
    switch (link_->peer()) {
    case Peer::CATALYST: // BL16, BLV and CUQR
        CATALYST_FRAME_DISPATCH(ring_.mode, serve, static_cast<RcLink &>(*link_), st);
    case Peer::HSB: // BL16 and CUQR, both polled
        if (ring_.mode == frame::Mode::CUQR) {
            return serve<frame::Mode::CUQR>(static_cast<HsbLink &>(*link_), st);
        }
        return serve<frame::Mode::BL16>(static_cast<HsbLink &>(*link_), st);
    case Peer::BALBOA: // BL16
        return serve<frame::Mode::BL16>(static_cast<BalboaLink &>(*link_), st);
    }
}

// Whether the link reports each request's arrival.
template <frame::Mode M, class Link> constexpr bool signaled() {
    return frame::signaled(M) && !std::is_same_v<Link, HsbLink>;
}

// The next request, if one has arrived, decoded into `r`; r.seq is the seq to reply with. Polled
// request n lands in slot n mod slots with seq n + 1, and a later seq is taken too, so a lost
// request does not stall a one-slot ring. The link reports a signaled one. A frame that is not a
// request is dropped, as cudaq-realtime does.
template <frame::Mode M, class Link>
bool CpuCoprocessorSession::next_request(Link &link, std::uint64_t &slot, std::uint32_t &expect,
                                         frame::FrameView &r) {
    if constexpr (signaled<M, Link>()) {
        std::uint32_t landed = 0;
        if (!link.arrived(landed) ||
            !frame::poll<M>(ring_, ring_buf_ + std::size_t{landed} * ring_.stride, 0, r) ||
            r.reply) {
            return false;
        }
        r.seq = landed + 1; // reply into the slot it arrived in; request_id is only echoed
        return true;
    } else {
        std::uint8_t *req = ring_buf_ + ring_.slot_offset(slot);
        const std::uint32_t seq = std::atomic_ref<std::uint32_t>(
                                      *reinterpret_cast<std::uint32_t *>(req + ring_.poll_offset()))
                                      .load(std::memory_order_acquire);
        if (!frame::seq_reached(seq, expect)) {
            return false;
        }
        ++slot;
        expect = seq + 1;
        return frame::poll<M>(ring_, req, seq, r) && !r.reply;
    }
}

// Wait for a request, run the coprocessor function into the send frame, then send the reply. A null
// fn is the built-in echo. A function that fails or overflows the reply stops the engine; with a
// status (CUQR) it is answered with status 1 and no result instead, as cudaq-realtime does.
template <frame::Mode M, class Link>
void CpuCoprocessorSession::serve(Link &link, std::stop_token st) {
    const std::size_t cap = link.template reply_capacity<M>();
    // A completion queue is slower to poll than the ring, so check `st` every fewer spins.
    constexpr std::uint64_t stop_mask = signaled<M, Link>() ? CQ_STOP_CHECK_MASK : STOP_CHECK_MASK;
    std::uint64_t slot = 0;   // polled: the slot polled next
    std::uint32_t expect = 1; // polled: the lowest seq to take
    for (std::uint64_t spin = 0;; ++spin) {
        frame::FrameView r; // the incoming message
        if (next_request<M>(link, slot, expect, r)) {
            const std::size_t len = M == frame::Mode::BL16 ? PAYLOAD_DATA_BYTES : r.len;
            std::uint64_t word = 0;
            std::memcpy(&word, r.data, std::min<std::size_t>(len, sizeof(word)));
            last_word_.store(word, std::memory_order_relaxed);
            completed_.fetch_add(1, std::memory_order_release);
            // The reply goes back under the request's fn_id. Its payload area is zero-filled for
            // the function to fill, so the controller reads zeros past what it wrote; the built-in
            // echo copies the request's payload instead.
            void *send = link.send_frame();
            std::uint8_t *reply = frame::data<M>(ring_, send);
            std::memset(reply, 0, cap);
            std::size_t nb = std::min(len, cap);
            if (coproc_fn_) {
                nb = coproc_fn_(r.data, len, r.fn_id, reply, cap, coproc_ctx_);
                if constexpr (frame::has_status(M)) {
                    if (nb == COPROCESSOR_FN_ERROR || nb > cap) {
                        r.status = 1; // sent with no result, so nothing past the header is cleared
                        nb = 0;
                    }
                } else {
                    TP_CHECK(nb > 0 && nb <= cap,
                             "coprocessor function wrote %zu bytes, expected 1..%zu", nb, cap);
                }
            } else {
                std::memcpy(reply, r.data, nb);
            }
            // A CUQR reply echoes the request's id and timestamp, and carries its status.
            frame::stage<M>(ring_, send, r.fn_id, reply, nb, &r);
            link.template post<M>(r.seq); // the controller matches the reply by it
            continue;
        }

        // Idle. PAUSE leaves the spin faster when the line changes.
        cpu_relax();
        link.idle();
        if ((spin & stop_mask) == 0 && st.stop_requested()) {
            break;
        }
    }
    link.drain();
}

// Each frame fills one slot. The link says which, and numbers the frames, so a jump in the number
// is a frame lost on the way.
void CpuCoprocessorSession::serve_stream(PeerLink &link, std::stop_token st) {
    using clock = std::chrono::steady_clock;
    const std::size_t bytes = ring_.stride;
    std::uint64_t frames = 0;
    std::uint64_t lost = 0;
    std::uint64_t expect = 0;
    clock::time_point first{};
    clock::time_point last{};
    for (std::uint64_t spin = 0;; ++spin) {
        std::uint32_t slot = 0;
        std::uint64_t number = 0;
        if (link.next_frame(slot, number)) {
            lost += number - expect;
            expect = number + 1;
            const std::uint8_t *frame = ring_buf_ + std::size_t{slot} * ring_.stride;
            if (coproc_fn_ != nullptr &&
                coproc_fn_(frame, bytes, static_cast<std::uint32_t>(number), nullptr, 0,
                           coproc_ctx_) == COPROCESSOR_FN_ERROR) {
                TP_FAIL("cpu_verbs: the coprocessor function failed on stream frame %llu",
                        static_cast<unsigned long long>(number));
            }
            last = clock::now();
            if (frames == 0) {
                first = last;
            }
            ++frames;
            completed_.fetch_add(1, std::memory_order_release);
            continue;
        }
        cpu_relax();
        if ((spin & CQ_STOP_CHECK_MASK) == 0 && st.stop_requested()) {
            break;
        }
    }
    const double secs = std::chrono::duration<double>(last - first).count();
    std::fprintf(
        stderr, "[cpu_verbs stream] %llu frames of %zu B in %.3f s (%.2f Gb/s), %llu lost\n",
        static_cast<unsigned long long>(frames), bytes, secs,
        secs > 0 ? static_cast<double>(frames - 1) * static_cast<double>(bytes) * 8 / secs / 1e9
                 : 0.0,
        static_cast<unsigned long long>(lost));
}

} // namespace catalyst::transport::cpu_verbs
