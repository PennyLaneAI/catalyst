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

#include "HsbLink.hpp"

#include <cstring>
#include <utility>

#include "Error.hpp"

#include <arpa/inet.h>

namespace catalyst::transport::common {

HsbLink::HsbLink(std::string dev, int gid_idx, frame::RingGeometry ring, bool signal_cuqr)
    : PeerLink(Peer::HSB, std::move(dev), gid_idx, ring),
      signaled_(signal_cuqr && ring.mode == frame::Mode::CUQR) {}

void HsbLink::connect(const ConnectInfo &info) {
    ctx_ = std::make_shared<Context>(dev_name_);
    pd_ = std::make_shared<ProtectionDomain>(ctx_);
    cq_ = std::make_shared<CompletionQueue>(ctx_, 2 * MAX_SEND);
    // A signaled request or a stream's frame takes a receive; a polled request is a plain WRITE.
    recv_cq_ =
        takes_imm() ? std::make_shared<CompletionQueue>(ctx_, static_cast<int>(receives())) : cq_;
    qp_ = std::make_shared<QueuePair>(pd_, cq_, recv_cq_, MAX_SEND, /*max_inline=*/hsb::FRAME_BYTES,
                                      QpType::UC, takes_imm() ? receives() : 4);
    qp_->to_init(port_);
    active_mtu_ = static_cast<std::uint32_t>(ctx_->port_attr(port_).active_mtu);
    // HSB speaks RoCE v2 over IPv4 and is told the GID's address and netdev MAC to send to.
    local_ = ctx_->ipv4_gid(port_, gid_idx_);
    oob_ = tcp_listen_accept(info.oob_port);
}

PeerRef HsbLink::exchange(const MemRegion &local) {
    TP_CHECK(oob_.valid(), "hsb: exchange before connect()");
    hsb::HostInfo hi{};
    hi.magic = hsb::HS_MAGIC;
    hi.version = hsb::HS_VERSION;
    hi.qpn = qp_->qpn();
    hi.rkey = local.rkey;
    hi.ring_iova = 0;
    hi.ring_pitch = ring_.stride;
    hi.ring_slots = ring_.slots;
    hi.ip = local_.ip;
    std::memcpy(hi.mac, local_.mac, sizeof(local_.mac));
    // A polled frame comes by plain WRITE; a signaled one by write with immediate, which names
    // its slot.
    hi.imm = takes_imm() ? 1 : 0;
    hi.frame = static_cast<std::uint32_t>(ring_.mode);
    send_exact(oob_.get(), &hi, sizeof(hi));
    recv_exact(oob_.get(), &fpga_, sizeof(fpga_));

    TP_CHECK(fpga_.magic == hsb::HS_MAGIC && fpga_.version == hsb::HS_VERSION,
             "hsb: bad handshake from the controller (magic 0x%08x version %u)", fpga_.magic,
             fpga_.version);
    if (ring_.stream) {
        // A stream controller fills one slot per frame and expects nothing back.
        TP_CHECK(fpga_.reply_bytes == 0 && fpga_.frame_bytes == ring_.stride,
                 "hsb: this coprocessor takes a stream of %u-byte frames, but the controller "
                 "sends %u-byte frames and expects %u-byte replies (give the controller stream=1)",
                 ring_.stride, fpga_.frame_bytes, fpga_.reply_bytes);
        return PeerRef{};
    }
    TP_CHECK(fpga_.reply_bytes != 0,
             "hsb: the controller streams frames and expects no reply; give this coprocessor "
             "stream=%u",
             fpga_.frame_bytes);
    // The controller's requests and replies must be whole frames of this layout, with the seq
    // where the layout keeps it.
    const std::size_t min = frame::min_bytes(ring_.mode);
    const std::size_t seq_off = frame::seq_offset(ring_.mode);
    TP_CHECK(fpga_.seq_off == seq_off && fpga_.frame_bytes >= min &&
                 fpga_.frame_bytes <= ring_.stride && fpga_.reply_bytes >= min &&
                 fpga_.reply_bytes <= hsb::FRAME_BYTES,
             "hsb: the controller asks for %u-byte frames, %u-byte replies and the seq at %u; this "
             "coprocessor's frames take %zu to %u bytes with the seq at %zu (set the same frame on "
             "both ends)",
             fpga_.frame_bytes, fpga_.reply_bytes, fpga_.seq_off, min, hsb::FRAME_BYTES, seq_off);
    return PeerRef{};
}

void HsbLink::establish(const MemRegion & /*local*/, const PeerRef & /*peer*/) {
    const ibv_gid dgid = ipv4_mapped_gid(fpga_.ip);
    qp_->to_rtr(fpga_.qpn, /*dest_psn=*/0, dgid.raw, gid_idx_, port_, active_mtu_);
    // Posted before HSB may write.
    if (takes_imm()) {
        for (std::uint32_t i = 0; i < receives(); ++i) {
            post_recv();
        }
    }
    qp_->to_rts(/*sq_psn=*/0);

    const hsb::Ready rd{hsb::HS_MAGIC, IBV_QPS_RTS};
    send_exact(oob_.get(), &rd, sizeof(rd));
}

template <frame::Mode M> void HsbLink::post(std::uint32_t seq) {
    static_assert(M == frame::Mode::BL16 || M == frame::Mode::CUQR,
                  "HSB carries BL16 and CUQR frames");
    frame::seal<M>(ring_, send_frame_, seq); // a reply that echoes its request's seq keeps it
    // The data is copied into the WQE (inline), so the lkey is never used.
    ibv_sge sge{
        .addr = reinterpret_cast<std::uint64_t>(send_frame_),
        .length = fpga_.reply_bytes,
        .lkey = 0,
    };
    const bool signaled = (++sent_ % SIGNAL_EVERY) == 0;
    ibv_send_wr wr{};
    wr.wr_id = sent_;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_INLINE | (signaled ? IBV_SEND_SIGNALED : 0u);
    while (inflight_ >= MAX_SEND) { // only if idle reaping fell behind
        reap_send();
    }
    ibv_send_wr *bad = nullptr;
    const int rc = ibv_post_send(qp_->get(), &wr, &bad);
    TP_CHECK(rc == 0, "hsb: ibv_post_send rc=%d (%s)", rc, std::strerror(rc));
    ++inflight_;
}

bool HsbLink::arrived(std::uint32_t &slot) {
    std::uint32_t psn = 0;
    return arrived(slot, psn);
}

bool HsbLink::arrived(std::uint32_t &slot, std::uint32_t &psn) {
    ibv_wc wc{};
    const int n = ibv_poll_cq(recv_cq_->get(), 1, &wc);
    if (n == 0) {
        return false;
    }
    TP_CHECK(n > 0, "hsb: ibv_poll_cq (receive) rc=%d", n);
    TP_CHECK(wc.status == IBV_WC_SUCCESS && wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM,
             "hsb: receive completion %s, opcode %d", ibv_wc_status_str(wc.status), wc.opcode);
    const std::uint32_t imm = ntohl(wc.imm_data);
    slot = frame::imm_slot(imm) & (ring_.slots - 1);
    psn = imm >> 12;
    post_recv();
    return true;
}

bool HsbLink::next_frame(std::uint32_t &slot, std::uint64_t &number) {
    std::uint32_t psn = 0;
    if (!arrived(slot, psn)) {
        return false;
    }
    if (frames_ != 0) {
        // The immediate holds 20 PSN bits, so a gap of 2^20 packets or more counts short.
        const std::uint32_t step = (psn - psn_) & 0xFFFFFu;
        psn_per_frame_ = psn_per_frame_ != 0 ? psn_per_frame_ : step;
        number_ += psn_per_frame_ != 0 && step > psn_per_frame_ ? step / psn_per_frame_ : 1;
    }
    psn_ = psn;
    ++frames_;
    number = number_;
    return true;
}

// A write with immediate takes a receive request but lands where the write names, so the request
// needs no buffer.
void HsbLink::post_recv() {
    ibv_recv_wr wr{};
    ibv_recv_wr *bad = nullptr;
    const int rc = ibv_post_recv(qp_->get(), &wr, &bad);
    TP_CHECK(rc == 0, "hsb: ibv_post_recv rc=%d (%s)", rc, std::strerror(rc));
}

bool HsbLink::retire_send() {
    ibv_wc wc{};
    const int n = ibv_poll_cq(cq_->get(), 1, &wc);
    TP_CHECK(n >= 0, "hsb: ibv_poll_cq (send) rc=%d", n);
    if (n == 0) {
        return false;
    }
    TP_CHECK(wc.status == IBV_WC_SUCCESS, "hsb: send completion %s", ibv_wc_status_str(wc.status));
    return true;
}

void HsbLink::reap_send() {
    if (retire_send()) {
        inflight_ -= SIGNAL_EVERY;
    }
}

template void HsbLink::post<frame::Mode::BL16>(std::uint32_t);
template void HsbLink::post<frame::Mode::CUQR>(std::uint32_t);

} // namespace catalyst::transport::common
