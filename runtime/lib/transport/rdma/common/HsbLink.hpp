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

/**
 * @file
 * A coprocessor's end of the HSB protocol (HsbWire.hpp), `peer=hsb`: one UC QP, HSB's out-of-band
 * handshake, and the reply as an inline SEND to FPGA_RX_QPN. HSB writes each request into a ring at
 * IOVA 0. A polled frame (BL16, or CUQR without immediates) comes as a plain WRITE into one slot. A
 * signaled CUQR frame comes as a write with immediate, which takes one of the receives the link
 * keeps posted. So does each frame of a one-way stream (`stream=<frame bytes>`), which gets no
 * reply.
 */

#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "CompletionQueue.hpp"
#include "HsbWire.hpp"
#include "OobSocket.hpp"
#include "PeerLink.hpp"
#include "WireProtocol.hpp"

namespace catalyst::transport::common {

class HsbLink final : public PeerLink {
  public:
    static constexpr unsigned MAX_SEND = 64;
    // Every SIGNAL_EVERY-th reply is signaled; its completion retires that many.
    static constexpr unsigned SIGNAL_EVERY = 32;
    // A signaled link keeps at least this many receives posted: UC drops a write with immediate
    // that finds none.
    static constexpr std::uint32_t MIN_RECEIVES = 64;
    // A stream keeps many more, so a reader that falls behind loses frames to the ring wrapping
    // rather than to the NIC holding the port up for want of a receive.
    static constexpr std::uint32_t STREAM_RECEIVES = 16384;

    /// `ring` and `signal_cuqr` from hsb::ring_from_config and hsb::signal_cuqr_from_config.
    HsbLink(std::string dev, int gid_idx, frame::RingGeometry ring, bool signal_cuqr);

    void connect(const ConnectInfo &info) override;
    /// HSB addresses slot n at n * pitch from IOVA 0.
    std::uint64_t ring_iova(const void * /*addr*/) const override { return 0; }
    /// Send HostInfo for `local` and take FpgaInfo back. HSB takes the reply on FPGA_RX_QPN, so
    /// there is no peer ring to return.
    PeerRef exchange(const MemRegion &local) override;
    /// Bring the QP to RTS toward HSB, then tell the controller it may start.
    void establish(const MemRegion &local, const PeerRef &peer) override;

    void *send_frame() override { return send_frame_; }
    void send(std::uint32_t seq) override {
        ring_.mode == frame::Mode::CUQR ? post<frame::Mode::CUQR>(seq)
                                        : post<frame::Mode::BL16>(seq);
    }
    /// send() for frame mode M: BL16 or CUQR.
    template <frame::Mode M> void post(std::uint32_t seq);
    /// Payload bytes a reply carries: what fits the reply HSB asked for.
    template <frame::Mode M> std::size_t reply_capacity() const {
        return frame::capacity(M, fpga_.reply_bytes);
    }
    /// Retire send completions.
    void idle() override {
        if (inflight_ >= SIGNAL_EVERY) {
            reap_send();
        }
    }
    void drain() override {}

    /// Whether each request comes with an immediate, rather than being polled for.
    bool signaled() const { return signaled_; }
    /// For a signaled frame: whether a request has arrived, and if so its `slot`, which the
    /// immediate names. Takes one receive completion and reposts its receive.
    bool arrived(std::uint32_t &slot);
    /// arrived(), also giving the PSN of the packet that carried the immediate (20 bits).
    bool arrived(std::uint32_t &slot, std::uint32_t &psn);
    /// A stream's next frame. Its number comes from the PSN of its last packet: the PSN steps by
    /// the packets per frame, seen between the first two frames, so a bigger step skipped frames.
    bool next_frame(std::uint32_t &slot, std::uint64_t &number) override;

    /// The queue pair, for a session whose GPU posts the replies on it.
    ibv_qp *verbs_qp() const { return qp_->get(); }
    /// Bytes each reply carries.
    std::uint32_t reply_bytes() const { return fpga_.reply_bytes; }
    /// Take a send completion, if one is there; replies ask for one every SIGNAL_EVERY.
    bool retire_send();

  private:
    /// Whether HSB ends each frame with a write with immediate: a signaled request or a stream.
    bool takes_imm() const { return signaled_ || ring_.stream; }
    void reap_send();
    void post_recv();
    std::uint32_t receives() const {
        return std::max(ring_.slots, ring_.stream ? STREAM_RECEIVES : MIN_RECEIVES);
    }

    bool signaled_;
    std::uint8_t port_ = 1;
    std::uint32_t active_mtu_ = 0;
    Ipv4Gid local_{}; // the RoCE address HSB sends to
    std::shared_ptr<CompletionQueue> cq_, recv_cq_;
    std::shared_ptr<QueuePair> qp_;
    FdGuard oob_;
    hsb::FpgaInfo fpga_{};

    alignas(Payload) std::uint8_t send_frame_[hsb::FRAME_BYTES] = {}; // the reply, one beat at most
    std::uint64_t sent_ = 0;
    unsigned inflight_ = 0; // sends posted and not yet known complete

    // A stream's frames so far, the PSN of the latest, and the packets per frame (0 until known).
    std::uint64_t frames_ = 0;
    std::uint64_t number_ = 0;
    std::uint32_t psn_ = 0;
    std::uint32_t psn_per_frame_ = 0;
};

} // namespace catalyst::transport::common
