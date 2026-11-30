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

#include "GpuCoprocessorSession.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <memory>
#include <thread>
#include <utility>

#include "BalboaLink.hpp"
#include "Error.hpp"
#include "GpuLaunchers.hpp"
#include "HsbLink.hpp"
#include "RcLink.hpp"
#include "RealtimeThread.hpp"

#ifdef CATALYST_GPU_DEVICE_SEND
#include <infiniband/mlx5dv.h>
#endif
#include <unistd.h>

namespace catalyst::transport::gpu_verbs {
using namespace catalyst::transport;
using namespace catalyst::transport::common;
using namespace catalyst::transport::coproc; // GpuRuntime, launchers

GpuCoprocessorSession::GpuCoprocessorSession(std::string dev, int gid_idx, int gpu_device,
                                             frame::RingGeometry ring)
    : GpuCoprocessorSession(
          gpu_device, std::make_unique<RcLink>(std::move(dev), gid_idx, "gpu_verbs",
                                               RcLink::Side::Coprocessor, ring, FWD_QP_SHAPE)) {}

GpuCoprocessorSession::GpuCoprocessorSession(int gpu_device, std::unique_ptr<PeerLink> link)
    : link_(std::move(link)), ring_(link_->ring()), gpu_(gpu_device) {
    TP_CHECK(link_->peer() != Peer::HSB || ring_.mode != frame::Mode::CUQR ||
                 static_cast<const HsbLink &>(*link_).signaled(),
             "gpu_verbs: the host relays each CUQR request from HSB to the kernel, so its config "
             "needs hsb_imm=1");
}

int GpuCoprocessorSession::connect(const ConnectInfo &info) {
    link_->connect(info);
    return 0;
}

MemRegion GpuCoprocessorSession::alloc_memory(std::size_t size, MemKind kind) {
    TP_CHECK(kind == MemKind::GpuHbm, "gpu_verbs: only MemKind::GpuHbm supported");
    // The peer writes a ring of frames into the region, which may be larger than asked for. It
    // comes zeroed, so no stale seq looks like a request.
    const std::size_t bytes = std::max(size, ring_.region_bytes());
    // A kernel that posts its replies reads each request in one load, which a device sharing host
    // memory does sooner from there.
    if (offers_send_queue() && gpu_.shares_host_memory()) {
        requests_ = gpu_.alloc_host_ring(bytes);
        requests_mr_.emplace(link_->pd(), requests_.host, requests_.size,
                             link_->ring_iova(requests_.host), MemAccess::REMOTE_WRITE, nullptr);
    } else {
        requests_ = gpu_.alloc_device_ring(bytes);
        requests_mr_.emplace(link_->pd(), /*offset=*/std::uint64_t{0}, requests_.size,
                             link_->ring_iova(requests_.ptr), requests_.dmabuf_fd,
                             MemAccess::REMOTE_WRITE);
        ::close(requests_.dmabuf_fd); // MR holds its own reference
        requests_.dmabuf_fd = -1;
    }
    return MemRegion{
        .addr = requests_.ptr,
        .size = requests_.size,
        .lkey = requests_mr_->lkey(),
        .rkey = requests_mr_->rkey(),
        .kind = requests_.host ? MemKind::CpuRam : MemKind::GpuHbm,
    };
}

PeerRef GpuCoprocessorSession::exchange_keys(const MemRegion &local) {
    return link_->exchange(local);
}

void GpuCoprocessorSession::establish_channel(const ChannelDesc &desc, const MemRegion &local,
                                              const PeerRef &peer) {
    TP_CHECK(desc.transport == "rdma", "gpu_verbs: only transport \"rdma\" supported");
    handoff_ = gpu_.alloc_handoff(counters_offset() + sizeof(SendCounters));
    link_->establish(local, peer);
    if (offers_send_queue()) {
        offer_send_queue(static_cast<HsbLink &>(*link_));
    }
}

bool GpuCoprocessorSession::offers_send_queue() const {
#ifdef CATALYST_GPU_DEVICE_SEND
    return device_send_ && link_->peer() == Peer::HSB && gpu_.blueflame();
#else
    return false; // built without libmlx5
#endif
}

void GpuCoprocessorSession::offer_send_queue(HsbLink &link) {
#ifdef CATALYST_GPU_DEVICE_SEND
    mlx5dv_qp qp{};
    mlx5dv_obj obj{};
    obj.qp.in = link.verbs_qp();
    obj.qp.out = &qp;
    if (mlx5dv_init_obj(&obj, MLX5DV_OBJ_QP) != 0 || qp.bf.size == 0) {
        return;
    }
    static_assert(std::has_single_bit(HsbLink::SIGNAL_EVERY));
    TP_CHECK(std::has_single_bit(qp.sq.wqe_cnt) && qp.sq.wqe_cnt >= 2 * HsbLink::SIGNAL_EVERY &&
                 qp.sq.stride == 64 && qp.bf.size >= 64,
             "gpu_verbs: a send queue of %u slots of %u B, with a %u B BlueFlame register",
             qp.sq.wqe_cnt, qp.sq.stride, qp.bf.size);
    send_queue_ = CoprocSendQueue{
        .blueflame = gpu_.map_io(qp.bf.reg, 2 * qp.bf.size),
        .blueflame_bytes = qp.bf.size,
        .slots = qp.sq.wqe_cnt,
        .qpn = link.verbs_qp()->qp_num,
        .reply_bytes = link.reply_bytes(),
        .signal_every = HsbLink::SIGNAL_EVERY,
        .retired = &counters_dev()->retired,
        .posted = &counters_dev()->posted,
    };
#endif
}

void GpuCoprocessorSession::set_coprocessor_launcher(CoprocessorLauncherFn fn, void *ctx) {
    // Store the launcher; start() invokes it once to launch the on-device decode
    // kernel. nullptr selects the built-in echo launcher.
    coproc_launcher_ = fn;
    coproc_ctx_ = ctx;
}

// The loop is compiled once per link and frame mode, and calls the final link directly.
void GpuCoprocessorSession::run(std::stop_token st) {
    pin_thread(pin_cpu_, pin_realtime_);
    switch (link_->peer()) {
    case Peer::CATALYST: // BL16, BLV and CUQR
        CATALYST_FRAME_DISPATCH(ring_.mode, serve, static_cast<RcLink &>(*link_), st);
    case Peer::HSB: // BL16 polled, CUQR signaled
        if (device_posts_) {
            return serve_records(static_cast<HsbLink &>(*link_), st);
        }
        if (ring_.mode == frame::Mode::CUQR) {
            return serve<frame::Mode::CUQR>(static_cast<HsbLink &>(*link_), st);
        }
        return serve<frame::Mode::BL16>(static_cast<HsbLink &>(*link_), st);
    case Peer::BALBOA: // BL16
        return serve<frame::Mode::BL16>(static_cast<BalboaLink &>(*link_), st);
    }
}

// The kernel's next reply, if it is ready, decoded into `reply`; reply.seq is the seq to send it
// with. Polled: the kernel publishes reply n in handoff slot n. Signaled: a kernel cannot read a
// completion queue, so this thread relays each arrival through rx_flags and waits on tx_flags
// (CoprocLaunchDesc); `relayed` says request `served` is with the kernel. A request in another slot
// than expected, after a lost one, stops the session; a slot without a request is dropped.
template <frame::Mode M, class Link>
bool GpuCoprocessorSession::next_reply(Link &link, std::uint64_t &served, std::uint32_t &expect,
                                       bool &relayed, frame::FrameView &reply) {
    std::uint8_t *rep = handoff_.host + ring_.slot_offset(served);
    if constexpr (frame::signaled(M)) {
        const auto slot = static_cast<std::uint32_t>(served & (ring_.slots - 1));
        const auto seq = static_cast<std::uint32_t>(served + 1);
        if (!relayed) {
            std::uint32_t landed = 0;
            if (!link.arrived(landed)) {
                return false;
            }
            TP_CHECK(landed == slot, "gpu_verbs: a request arrived in slot %u, expected slot %u",
                     landed, slot);
            std::atomic_ref<std::uint32_t>(rx_flags_host()[slot])
                .store(seq, std::memory_order_release);
            relayed = true;
        }
        if (std::atomic_ref<std::uint32_t>(tx_flags_host()[slot]).load(std::memory_order_acquire) !=
            seq) {
            return false;
        }
        relayed = false;
        ++served;
        if (!frame::poll<M>(ring_, rep, seq, reply)) {
            return false;
        }
        reply.seq = slot + 1; // reply into the slot it arrived in; request_id is only echoed
        return true;
    } else {
        const std::uint32_t seq = std::atomic_ref<std::uint32_t>(
                                      *reinterpret_cast<std::uint32_t *>(rep + ring_.poll_offset()))
                                      .load(std::memory_order_acquire);
        if (!frame::seq_reached(seq, expect) || !frame::poll<M>(ring_, rep, seq, reply)) {
            return false;
        }
        ++served;
        expect = seq + 1;
        return true;
    }
}

// Send the kernel's replies, inline when they fit. A CUQR reply longer than the link carries is
// answered with status 1 and no result.
template <frame::Mode M, class Link>
void GpuCoprocessorSession::serve(Link &link, std::stop_token st) {
    const std::size_t cap = link.template reply_capacity<M>();
    // A completion queue is slower to poll than the ring, so check `st` every fewer spins.
    constexpr std::uint64_t stop_mask = frame::signaled(M) ? CQ_STOP_CHECK_MASK : STOP_CHECK_MASK;
    std::uint64_t served = 0; // replies taken from the kernel
    std::uint32_t expect = 1; // polled: the lowest seq to take
    bool relayed = false;     // signaled: request `served` is with the kernel
    for (std::uint64_t spin = 0;; ++spin) {
        frame::FrameView reply; // the kernel's reply, published with one store
        if (next_reply<M>(link, served, expect, relayed, reply)) {
            if constexpr (frame::has_status(M)) {
                if (reply.len > cap) {
                    reply.status = 1;
                    reply.len = 0;
                }
            }
            std::int64_t first = 0;
            std::memcpy(&first, reply.data, std::min<std::size_t>(reply.len, sizeof(first)));
            last_word_.store(first, std::memory_order_relaxed);
            void *send = link.send_frame();
            // A CUQR reply echoes the request's id and timestamp, and carries its status.
            frame::stage<M>(ring_, send, reply.fn_id, reply.data, reply.len, &reply);
            // The kernel writes only the reply's bytes; zero the rest of the payload area, as
            // every other coprocessor's reply is.
            std::memset(frame::data<M>(ring_, send) + reply.len, 0, cap - reply.len);
            link.template post<M>(reply.seq); // the controller matches the reply by it
            completed_.fetch_add(1, std::memory_order_release);
            continue;
        }

        cpu_relax();
        link.idle();
        if ((spin & stop_mask) == 0 && st.stop_requested()) {
            break;
        }
    }
    link.drain();
}

// The kernel posts each reply and leaves a record of it. Read the records in order, retire the send
// completions the kernel waits for, and take the arrivals of signaled requests so their receives
// are reposted.
void GpuCoprocessorSession::serve_records(HsbLink &link, std::stop_token st) {
    auto *records = reinterpret_cast<CoprocReplyRecord *>(handoff_.host);
    std::uint32_t retired = counters_host()->retired;
    std::uint64_t served = 0;   // records taken from the kernel
    std::uint64_t arrivals = 0; // receive completions taken
    std::uint32_t expect = 1;
    for (std::uint64_t spin = 0;; ++spin) {
        CoprocReplyRecord &rec = records[served & (REPLY_RECORDS - 1)];
        const std::uint32_t seq =
            std::atomic_ref<std::uint32_t>(rec.seq).load(std::memory_order_acquire);
        if (frame::seq_reached(seq, expect)) {
            ++served;
            expect = seq + 1;
            if (rec.answered) {
                last_word_.store(static_cast<std::int64_t>(rec.result), std::memory_order_relaxed);
                completed_.fetch_add(1, std::memory_order_release);
            }
            std::uint32_t slot = 0;
            while (signaled() && link.arrived(slot)) {
                const auto want = static_cast<std::uint32_t>(arrivals++ & (ring_.slots - 1));
                TP_CHECK(slot == want, "gpu_verbs: a request arrived in slot %u, expected slot %u",
                         slot, want);
            }
            continue;
        }
        if (link.retire_send()) {
            retired += HsbLink::SIGNAL_EVERY;
            std::atomic_ref<std::uint32_t>(counters_host()->retired)
                .store(retired, std::memory_order_release);
        }
        cpu_relax();
        if ((spin & STOP_CHECK_MASK) == 0 && st.stop_requested()) {
            break;
        }
    }
}

void GpuCoprocessorSession::start() {
    stop();
    failed_.store(false, std::memory_order_relaxed);
    error_ = nullptr;
    completed_.store(0, std::memory_order_relaxed);
    last_word_.store(0, std::memory_order_relaxed);
    if (handoff_.stop_host) {
        *handoff_.stop_host = 0;
    }
    // A relaunched kernel counts from message 0 again. On the first launch the ring is already
    // zero, and may hold a request HSB sent after Ready.
    if (launched_) {
        std::memset(handoff_.host, 0, replies_bytes());
        gpu_.zero(requests_.ptr, requests_.size);
    }
    std::memset(rx_flags_host(), 0, flags_bytes());
    // Launch the persistent kernel once via the bound launcher (nullptr selects
    // the built-in echo launcher). The kernel runs until the stop flag is set
    // (total = 0); the session keeps owning the stream/stop/sync + reply thread.
    // CoprocLaunchDesc is the HIP-free bridge to the launcher.
    CoprocLaunchDesc L{
        .ring = requests_.ptr,
        .ring_slots = ring_.slots,
        .handoff = handoff_.dev,
        .stop = handoff_.stop_dev,
        .total = 0,
        .stream = gpu_.stream(),
        .frame_mode = static_cast<std::uint32_t>(ring_.mode),
        .slot_stride = ring_.stride,
        .rx_flags = signaled() ? handoff_.dev + replies_bytes() : nullptr,
        .tx_flags = signaled() ? handoff_.dev + replies_bytes() + flags_bytes() / 2 : nullptr,
        .send_queue = send_queue_ ? &*send_queue_ : nullptr,
    };
    if (send_queue_) {
        send_queue_->taken = 0;
    }
    CoprocessorLauncherFn launch = coproc_launcher_ ? coproc_launcher_ : &default_echo_launcher;
    const int lrc = launch(&L, coproc_ctx_);
    TP_CHECK(lrc == 0, "gpu_verbs: coprocessor kernel launch failed");
    const bool device_posts = send_queue_ && send_queue_->taken;
    TP_CHECK(!launched_ || device_posts == device_posts_,
             "gpu_verbs: the kernel and the host cannot take turns sending on one queue pair");
    device_posts_ = device_posts;
    launched_ = true;
    // A data-path TP_CHECK throws TransportError; capture it here so it doesn't
    // escape the thread (which would std::terminate), and publish via failed_.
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

int GpuCoprocessorSession::collect(void *const *outputs, const std::uint64_t *output_bytes,
                                   std::size_t n) {
    while (completed_.load(std::memory_order_acquire) == 0) {
        if (failed_.load(std::memory_order_acquire)) {
            std::rethrow_exception(error_);
        }
        if (!engine_.joinable() || engine_.get_stop_token().stop_requested()) {
            break;
        }
        std::this_thread::yield();
    }
    if (failed_.load(std::memory_order_acquire)) {
        std::rethrow_exception(error_);
    }
    if (completed_.load(std::memory_order_acquire) == 0) {
        return -1;
    }
    if (n > 0 && outputs && outputs[0]) {
        const std::int64_t w = last_word_.load(std::memory_order_relaxed);
        const std::size_t cap = output_bytes ? output_bytes[0] : sizeof(w);
        TP_CHECK(cap <= sizeof(w), "output capacity (%zu) exceeds the %zu B payload", cap,
                 sizeof(w));
        std::memcpy(outputs[0], &w, cap);
    }
    return 0;
}

void GpuCoprocessorSession::stop() {
    if (handoff_.stop_host) {
        *handoff_.stop_host = 1; // let the fused kernel exit its loop
    }
    if (engine_.joinable()) {
        engine_.request_stop();
        engine_.join();
    }
    gpu_.sync(); // wait for the kernel to observe stop and finish
}

} // namespace catalyst::transport::gpu_verbs
