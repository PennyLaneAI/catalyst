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
 * The HSB wire: a controller on an FPGA running NVIDIA's Holoscan Sensor Bridge (HSB) IP talking
 * to a coprocessor's NIC.
 *
 * - Request: HSB writes each 64 B request into the coprocessor's ring at IOVA 0, slot n mod the
 *   ring's slots for request n. It starts with a frame (Frame.hpp) whose u32 at byte 12 the
 *   controller stamps with its seq, counting from 1: BL16's seq_num, CUQR's request_id.
 *   - Polled: a one-slot ring, written by plain UC WRITE. BL16 always, and CUQR for a coprocessor
 *     that reads the ring itself, as HSB writes the whole frame in one 64 B write.
 *   - Signaled, CUQR only: up to 4096 slots, written by UC WRITE with immediate,
 *     imm = {psn[19:0], slot[11:0]}.
 * - Reply: the coprocessor sends reply_bytes back as an inline UC SEND to FPGA_RX_QPN, echoing the
 *   request's seq, which is how the controller matches it: a Payload, or a CUQR reply.
 * - Immediates: a coprocessor config with `hsb_imm=1` asks for signaled CUQR.
 * - Stream: a coprocessor config with `stream=<frame bytes>` (frame::stream_from_config) asks for a
 *   one-way stream instead. HSB writes frame n into slot n mod frame_slots, a slot of the frame's
 *   size, as UC WRITEs whose last is a write with immediate, imm = {psn[19:0], slot[11:0]}. The
 *   controller, with `stream=1`, answers with FpgaInfo::frame_bytes the slot size and reply_bytes
 *   0, and no reply is ever sent.
 * - Session setup: the coprocessor listens on its out-of-band port; once the controller has
 *   connected, the coprocessor sends HostInfo, the controller answers with FpgaInfo, the
 *   coprocessor moves its QP to RTS and sends Ready. The coprocessor names its frame
 *   (HostInfo::frame) and a CUQR controller asks for CUQR replies (FpgaInfo::reply_bytes), so each
 *   end refuses the other frame.
 *
 * The three structs are byte for byte backline-hsb's common/include/hsb_handshake.h, so its
 * hsbctl and hsb-echo interoperate with these backends.
 */

#pragma once
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "Error.hpp"
#include "Frame.hpp"
#include "WireProtocol.hpp"

namespace catalyst::transport::common::hsb {

inline constexpr std::uint32_t HS_MAGIC = 0x31425348u; // "HSB1"
inline constexpr std::uint32_t HS_VERSION = 1;

// HSB's page is 128 B, the smallest slot pitch it can express.
inline constexpr std::uint32_t SLOT_BYTES = 128;
// One 512-bit beat: HSB's data path cannot carry less per message.
inline constexpr std::uint32_t FRAME_BYTES = 64;
inline constexpr std::uint32_t REPLY_BYTES = sizeof(Payload);
// The most a CUQR request or reply carries: its header and payload fill one beat.
inline constexpr std::uint32_t CUQR_MAX_PAYLOAD = frame::capacity(frame::Mode::CUQR, FRAME_BYTES);
// Sensor-TX port 0, which hands the reply to the controller.
inline constexpr std::uint32_t FPGA_RX_QPN = 2;

/// Coprocessor -> controller: where HSB writes.
struct HostInfo {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint32_t qpn;        // UC QP receiving HSB's WRITEs
    std::uint32_t rkey;       // of the ring
    std::uint64_t ring_iova;  // IOVA of slot 0
    std::uint32_t ring_pitch; // bytes between slots, a multiple of 128
    std::uint32_t ring_slots; // <= 4096
    std::uint32_t ip;         // RoCE IPv4, host byte order
    std::uint8_t mac[6];      // RoCE netdev MAC
    std::uint16_t imm;        // 1: WRITE_WITH_IMM (stock HSB), 0: plain WRITE
    std::uint32_t frame;      // the coprocessor's frame::Mode
};
static_assert(sizeof(HostInfo) == 48, "HostInfo layout");

/// Controller -> coprocessor: where the reply goes.
struct FpgaInfo {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint32_t ip; // HSB host port IPv4, host byte order
    std::uint8_t mac[6];
    std::uint16_t pad0;
    std::uint32_t qpn;         // FPGA_RX_QPN
    std::uint32_t frame_bytes; // request bytes HSB writes per message
    std::uint32_t reply_bytes; // reply SEND payload the controller expects
    std::uint32_t seq_off;     // byte offset of the u32 seq in request and reply
};
static_assert(sizeof(FpgaInfo) == 36, "FpgaInfo layout");

/// Coprocessor -> controller: the QP is at RTS, HSB may start writing.
struct Ready {
    std::uint32_t magic;
    std::uint32_t qp_state; // IBV_QPS_RTS
};
static_assert(sizeof(Ready) == 8, "Ready layout");

static_assert(offsetof(Payload, seq_num) + sizeof(Payload::seq_num) <= FRAME_BYTES,
              "the seq a request carries must fall inside the frame HSB writes");
static_assert(frame::seq_offset(frame::Mode::BL16) == frame::seq_offset(frame::Mode::CUQR),
              "the engine stamps one seq offset for both frames");

/// Whether a config asks HSB to send each CUQR request with an immediate (`hsb_imm=1`), for a
/// session that takes arrivals from the completion queue. BL16 is always polled.
inline bool signal_cuqr_from_config(std::string_view config) {
    const auto imm = configparser::find(config, "hsb_imm");
    return imm && configparser::parse_index(*imm, "hsb_imm") != 0;
}

/// The ring HSB writes into, one 128 B page per slot. A polled frame gets one slot, so the request
/// after a lost one lands where the coprocessor polls. A CUQR frame signaled by immediate gets
/// frame_slots slots (256 unless set), as the immediate names the slot.
inline frame::RingGeometry ring_from_config(std::string_view config) {
    if (const auto stream = frame::stream_from_config(config)) {
        // HSB writes whole 128 B pages, and the immediate names the slot, so up to 4096 of them.
        TP_CHECK(stream->stride % SLOT_BYTES == 0 && stream->slots <= frame::IMM_SLOTS,
                 "peer=hsb: a stream takes frames of a multiple of %u B in at most %u slots, not "
                 "%u B in %u",
                 SLOT_BYTES, frame::IMM_SLOTS, stream->stride, stream->slots);
        return *stream;
    }
    frame::RingGeometry ring = frame::geometry_from_config(config);
    TP_CHECK(ring.mode == frame::Mode::BL16 || ring.mode == frame::Mode::CUQR,
             "peer=hsb: HSB carries BL16 and CUQR frames, not BLV");
    TP_CHECK(ring.stride <= FRAME_BYTES,
             "peer=hsb: a frame must fit HSB's %u B beat, which carries at most %zu B here",
             FRAME_BYTES, frame::capacity(ring.mode, FRAME_BYTES));
    if (ring.mode != frame::Mode::CUQR || !signal_cuqr_from_config(config)) {
        TP_CHECK(!configparser::find(config, "frame_slots") || ring.slots == 1,
                 "peer=hsb: HSB writes a polled frame into a one-slot ring, so frame_slots must be "
                 "1, not %u",
                 ring.slots);
        ring.slots = 1;
    }
    ring.stride = SLOT_BYTES;
    return ring;
}

} // namespace catalyst::transport::common::hsb
