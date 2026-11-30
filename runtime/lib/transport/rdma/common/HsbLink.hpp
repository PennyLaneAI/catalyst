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
 * handshake, and the reply as an inline SEND to FPGA_RX_QPN. HSB writes each request into a ring of
 * BL16 frames at IOVA 0 as a plain RDMA WRITE, so nothing is ever received.
 */

#pragma once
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

    HsbLink(std::string dev, int gid_idx, frame::RingGeometry ring);

    void connect(const ConnectInfo &info) override;
    /// HSB addresses slot n at n * pitch from IOVA 0.
    std::uint64_t ring_iova(const void * /*addr*/) const override { return 0; }
    /// Send HostInfo for `local` and take FpgaInfo back. HSB takes the reply on FPGA_RX_QPN, so
    /// there is no peer ring to return.
    PeerRef exchange(const MemRegion &local) override;
    /// Bring the QP to RTS toward HSB, then tell the controller it may start.
    void establish(const MemRegion &local, const PeerRef &peer) override;

    void *send_frame() override { return &send_frame_; }
    void send(std::uint32_t seq) override;
    /// send() for frame mode M: HSB carries only BL16 frames.
    template <frame::Mode M> void post(std::uint32_t seq) {
        static_assert(M == frame::Mode::BL16, "HSB carries only BL16 frames");
        send(seq);
    }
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

  private:
    void reap_send();

    std::uint8_t port_ = 1;
    std::uint32_t active_mtu_ = 0;
    Ipv4Gid local_{}; // the RoCE address HSB sends to
    std::shared_ptr<CompletionQueue> cq_;
    std::shared_ptr<QueuePair> qp_;
    FdGuard oob_;
    hsb::FpgaInfo fpga_{};

    Payload send_frame_{};
    std::uint64_t sent_ = 0;
    unsigned inflight_ = 0; // sends posted and not yet known complete
};

} // namespace catalyst::transport::common
