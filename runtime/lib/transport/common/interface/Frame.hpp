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

// The frame codec: how a message is laid out in a ring slot. A session's config picks the layout
// (geometry_from_config):
//
//   BL16  | payload 8 | fn_id 4 | seq 4 |              16 B, Payload in WireProtocol.hpp
//   BLV   | header 32 | payload ... | completion 4 |   one slot
//   CUQR  | header 24 | payload ... |                  cudaq-realtime's RPC format
//
// A receiver polls the word written last: BL16's seq or BLV's completion word. A CUQR frame has no
// such word and comes by write with immediate, unless its sender writes it whole: then its
// request_id, where BL16 keeps its seq, is polled.

#pragma once
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>

#include "ConfigParser.hpp"
#include "Error.hpp"
#include "WireProtocol.hpp"

// Marks the helpers a GPU kernel calls too.
#if defined(__HIPCC__) || defined(__CUDACC__)
#define FRAME_HOST_DEVICE __host__ __device__
#else
#define FRAME_HOST_DEVICE
#endif

namespace catalyst::transport::common::frame {

/// A frame layout. Matches the CATALYST_TRANSPORT_FRAME_* bit a backend's caps report.
enum class Mode : std::uint8_t {
    BL16 = 0,
    BLV = 1,
    CUQR = 2,
};

#pragma pack(push, 1)
/// The header that starts every BLV frame.
struct BlvHeader {
    std::uint32_t magic;    // BLV_MAGIC
    std::uint16_t version;  // BLV_VERSION
    std::uint16_t flags;    // 0
    std::uint32_t fn_id;    // which function on the coprocessor handles the message
    std::uint32_t seq;      // the round's seq, also in the completion word
    std::uint32_t round;    // syndrome round or window index; 0 if unused
    std::uint32_t len;      // payload bytes
    std::uint64_t t_ptp_ns; // sender timestamp; 0 if unavailable
};
#pragma pack(pop)
static_assert(sizeof(BlvHeader) == 32, "a BLV header is 32 B");

inline constexpr std::uint32_t BLV_MAGIC = 0x31564C42; // "BLV1", little-endian
inline constexpr std::uint16_t BLV_VERSION = 1;
inline constexpr std::size_t BLV_COMPLETION_BYTES = sizeof(std::uint32_t);
#pragma pack(push, 1)
/// cudaq-realtime's RPCHeader (request) and RPCResponse (reply), which share this layout.
struct CuqrHeader {
    std::uint32_t magic;      // CUQR_MAGIC (request) or CUQS_MAGIC (reply)
    std::uint32_t word;       // request: function_id (our fn_id); reply: int32 status
    std::uint32_t len;        // payload bytes (arg_len / result_len)
    std::uint32_t request_id; // opaque: set by the sender of a request, echoed in its reply
    std::uint64_t t_ptp_ns;   // opaque, echoed
};
#pragma pack(pop)
static_assert(sizeof(CuqrHeader) == 24, "a CUQR header is 24 B");
static_assert(offsetof(CuqrHeader, request_id) == offsetof(Payload, seq_num),
              "a CUQR request_id is polled where a BL16 seq is");
inline constexpr std::uint32_t CUQR_MAGIC = 0x43555152; // 'CUQR'
inline constexpr std::uint32_t CUQS_MAGIC = 0x43555153; // 'CUQS'
/// The most slots a ring of signaled frames has: the immediate names the slot in its low 12 bits.
inline constexpr std::uint32_t IMM_SLOTS = 4096;

/// The slot an immediate (in host byte order) names.
FRAME_HOST_DEVICE constexpr std::uint32_t imm_slot(std::uint32_t imm) {
    return imm & (IMM_SLOTS - 1);
}

/// The smallest slot a ring uses.
inline constexpr std::size_t MIN_STRIDE = 64;

// What a transport asks of a layout.

/// Whether a frame has no word written last, so it comes by write with immediate unless its
/// sender writes it whole: CUQR.
constexpr bool signaled(Mode mode) { return mode == Mode::CUQR; }

/// Whether a reply carries a status: CUQR.
constexpr bool has_status(Mode mode) { return mode == Mode::CUQR; }

/// Byte offset of the u32 seq a sender stamps: BL16's seq_num, BLV's seq, CUQR's request_id.
constexpr std::size_t seq_offset(Mode mode) {
    return mode == Mode::BL16  ? offsetof(Payload, seq_num)
           : mode == Mode::BLV ? offsetof(BlvHeader, seq)
                               : offsetof(CuqrHeader, request_id);
}

/// The smallest frame: BL16's fixed 16 B, or a BLV or CUQR header with no payload.
constexpr std::size_t min_bytes(Mode mode) {
    return mode == Mode::BL16  ? sizeof(Payload)
           : mode == Mode::BLV ? sizeof(BlvHeader) + BLV_COMPLETION_BYTES
                               : sizeof(CuqrHeader);
}

/// Payload bytes a frame of `bytes` carries: always 8 for BL16, what the header leaves otherwise.
constexpr std::size_t capacity(Mode mode, std::size_t bytes) {
    return mode == Mode::BL16 ? PAYLOAD_DATA_BYTES : bytes - min_bytes(mode);
}

/// How a ring of frames is laid out: `slots` frames, each starting `stride` bytes after the last.
struct RingGeometry {
    Mode mode = Mode::BL16;
    std::uint32_t slots = 256;                  // a power of two; config key frame_slots
    std::uint32_t stride = sizeof(PayloadSlot); // a power of two, >= 64; a stream's frame size
    bool stream = false; // a one-way stream: each slot takes a whole frame of raw bytes, no reply

    FRAME_HOST_DEVICE constexpr std::size_t region_bytes() const {
        return std::size_t{slots} * stride;
    }
    /// Byte offset of the slot round `cursor` uses.
    FRAME_HOST_DEVICE constexpr std::size_t slot_offset(std::uint64_t cursor) const {
        return static_cast<std::size_t>(cursor & (slots - 1)) * stride;
    }
    /// Byte offset of the word a receiver polls: the seq, or BLV's completion word.
    FRAME_HOST_DEVICE std::size_t poll_offset() const {
        return mode == Mode::BLV ? stride - BLV_COMPLETION_BYTES : offsetof(Payload, seq_num);
    }
};

/// The ring a session uses unless its config asks for another: BL16 in 256 slots of 64 B.
inline constexpr RingGeometry BL16_RING{};

/// The ring for `mode` and messages of up to `max_payload` bytes: the smallest power-of-two slot
/// that holds a frame.
inline RingGeometry geometry_for(Mode mode, std::size_t max_payload) {
    if (mode == Mode::BL16) {
        TP_CHECK(max_payload <= PAYLOAD_DATA_BYTES, "a BL16 frame carries at most %zu B, not %zu B",
                 PAYLOAD_DATA_BYTES, max_payload);
        return BL16_RING;
    }
    TP_CHECK(mode == Mode::BLV || mode == Mode::CUQR, "frame mode %d is not implemented",
             static_cast<int>(mode));
    const std::size_t frame = mode == Mode::CUQR
                                  ? sizeof(CuqrHeader) + max_payload
                                  : sizeof(BlvHeader) + max_payload + BLV_COMPLETION_BYTES;
    const std::size_t stride = std::bit_ceil(frame < MIN_STRIDE ? MIN_STRIDE : frame);
    TP_CHECK(stride <= UINT32_MAX, "a %zu B payload is too large for a frame", max_payload);
    return RingGeometry{.mode = mode, .stride = static_cast<std::uint32_t>(stride)};
}

/// The ring a backend config asks for with `frame=bl16|blv|cuqr`, `frame_payload=<bytes>` and
/// `frame_slots=<n>`, a power of two (256 by default). BL16 without `frame`.
inline RingGeometry geometry_from_config(std::string_view config) {
    RingGeometry ring = BL16_RING;
    if (const auto mode = configparser::find(config, "frame")) {
        const auto payload = configparser::find(config, "frame_payload");
        const std::size_t max_payload =
            payload ? configparser::parse_u64(*payload, "frame_payload") : PAYLOAD_DATA_BYTES;
        TP_CHECK(*mode == "bl16" || *mode == "blv" || *mode == "cuqr",
                 "config: 'frame' must be 'bl16', 'blv' or 'cuqr', got '%.*s'",
                 static_cast<int>(mode->size()), mode->data());
        ring = geometry_for(*mode == "blv"    ? Mode::BLV
                            : *mode == "cuqr" ? Mode::CUQR
                                              : Mode::BL16,
                            max_payload);
    }
    if (const auto slots = configparser::find(config, "frame_slots")) {
        const std::uint64_t n = configparser::parse_u64(*slots, "frame_slots");
        TP_CHECK(std::has_single_bit(n) && n <= UINT32_MAX,
                 "config: 'frame_slots' must be a power of two, got %llu",
                 static_cast<unsigned long long>(n));
        ring.slots = static_cast<std::uint32_t>(n);
    }
    TP_CHECK(!signaled(ring.mode) || ring.slots <= IMM_SLOTS,
             "config: a CUQR ring has at most %u slots, not %u", IMM_SLOTS, ring.slots);
    return ring;
}

/// The ring a one-way stream asks for with `stream=<frame bytes>`, a multiple of 64 up to 1 GiB:
/// one frame per slot, in `frame_slots` slots (256 by default), with no frame layout and no reply.
/// Empty when the config does not ask for a stream. A link that takes streams calls this.
inline std::optional<RingGeometry> stream_from_config(std::string_view config) {
    const auto bytes = configparser::find(config, "stream");
    if (!bytes) {
        return std::nullopt;
    }
    const std::uint64_t n = configparser::parse_u64(*bytes, "stream");
    TP_CHECK(n != 0 && n % MIN_STRIDE == 0 && n <= (std::uint64_t{1} << 30),
             "config: 'stream' is the frame size, a multiple of %zu B up to 1 GiB, not %llu",
             MIN_STRIDE, static_cast<unsigned long long>(n));
    TP_CHECK(!configparser::find(config, "frame"),
             "config: a stream's frames have no layout, so 'frame' does not apply");
    RingGeometry ring = geometry_from_config(config);
    ring.stride = static_cast<std::uint32_t>(n);
    ring.stream = true;
    return ring;
}

/// A received frame, decoded.
struct FrameView {
    std::uint8_t *data = nullptr; // the payload
    std::uint32_t len = 0;        // payload bytes the frame carries (BL16: always 8, zero-padded)
    std::uint32_t fn_id = 0;      // which function on the coprocessor handles it
    std::uint32_t seq = 0;        // the seq the sender stamped: cursor + 1 (CUQR: request_id)
    std::int32_t status = 0;      // CUQR reply: 0 ok, nonzero the coprocessor function failed
    std::uint32_t request_id = 0; // CUQR: the sender's opaque request id
    std::uint64_t t_ptp_ns = 0;   // CUQR: the sender's opaque timestamp
    bool reply = false;           // CUQR: a reply (CUQS) rather than a request
};

/// Whether `seq` is `expect` or later, across the 32-bit wrap.
FRAME_HOST_DEVICE inline bool seq_reached(std::uint32_t seq, std::uint32_t expect) {
    return static_cast<std::int32_t>(seq - expect) >= 0;
}

namespace detail {
inline void require_mode(Mode mode) {
    TP_CHECK(mode == Mode::BL16 || mode == Mode::BLV || mode == Mode::CUQR,
             "frame mode %d is not implemented", static_cast<int>(mode));
}
inline BlvHeader *blv(void *frame) { return static_cast<BlvHeader *>(frame); }
inline CuqrHeader *cuqr(void *frame) { return static_cast<CuqrHeader *>(frame); }
inline std::uint32_t *completion(const RingGeometry &ring, void *frame) {
    return reinterpret_cast<std::uint32_t *>(static_cast<std::uint8_t *>(frame) + ring.stride -
                                             BLV_COMPLETION_BYTES);
}
} // namespace detail

// Each operation takes the mode at compile time; the plain forms at the end read it from the ring.

/// Bytes one frame takes in its slot: 16 for BL16, the whole slot for BLV and CUQR.
template <Mode M> inline std::size_t frame_bytes(const RingGeometry &ring) {
    return M == Mode::BL16 ? sizeof(Payload) : ring.stride;
}

/// Payload bytes one frame carries.
template <Mode M> inline std::size_t data_capacity(const RingGeometry &ring) {
    return capacity(M, ring.stride);
}

/// Where a frame's payload starts, for a caller that writes or reads it in place.
template <Mode M> inline std::uint8_t *data(const RingGeometry &, void *frame) {
    return static_cast<std::uint8_t *>(frame) + (M == Mode::BL16   ? 0
                                                 : M == Mode::CUQR ? sizeof(CuqrHeader)
                                                                   : sizeof(BlvHeader));
}

/// Fill a frame's payload, length and fn_id, leaving the seq to seal(). `src` may be the payload
/// area itself. With `reply_to`, a CUQR frame is its reply: it echoes the request's id and
/// timestamp and carries `reply_to->status`.
template <Mode M>
inline void stage(const RingGeometry &ring, void *frame, std::uint32_t fn_id, const void *src,
                  std::size_t len, const FrameView *reply_to = nullptr) {
    const std::size_t cap = data_capacity<M>(ring);
    TP_CHECK(len <= cap, "payload (%zu B) exceeds the %zu B frame", len, cap);
    if constexpr (M == Mode::BL16) {
        Payload *p = static_cast<Payload *>(frame);
        std::uint64_t value = 0;
        if (src == &p->value) {
            value =
                len < sizeof(value) ? p->value & ((std::uint64_t{1} << (8 * len)) - 1) : p->value;
        } else if (len != 0) {
            std::memcpy(&value, src, len);
        }
        p->value = value;
        p->decoder_id = fn_id;
        return;
    }
    std::uint8_t *payload = data<M>(ring, frame);
    if (len != 0 && src != payload) {
        std::memmove(payload, src, len);
    }
    if constexpr (M == Mode::CUQR) {
        *detail::cuqr(frame) = CuqrHeader{
            .magic = reply_to ? CUQS_MAGIC : CUQR_MAGIC,
            .word = reply_to ? static_cast<std::uint32_t>(reply_to->status) : fn_id,
            .len = static_cast<std::uint32_t>(len),
            .request_id = reply_to ? reply_to->request_id : 0,
            .t_ptp_ns = reply_to ? reply_to->t_ptp_ns : 0,
        };
        return;
    }
    *detail::blv(frame) = BlvHeader{
        .magic = BLV_MAGIC,
        .version = BLV_VERSION,
        .flags = 0,
        .fn_id = fn_id,
        .seq = 0,
        .round = 0,
        .len = static_cast<std::uint32_t>(len),
        .t_ptp_ns = 0,
    };
}

/// Set a staged frame's seq, writing the polled word last.
template <Mode M> inline void seal(const RingGeometry &ring, void *frame, std::uint32_t seq) {
    if constexpr (M == Mode::BL16) {
        std::atomic_ref<std::uint32_t>(static_cast<Payload *>(frame)->seq_num)
            .store(seq, std::memory_order_release);
        return;
    }
    if constexpr (M == Mode::CUQR) {
        // A reply keeps the request_id it echoes.
        CuqrHeader *h = detail::cuqr(frame);
        if (h->magic == CUQR_MAGIC) {
            h->request_id = seq;
        }
        return;
    }
    detail::blv(frame)->seq = seq;
    std::atomic_ref<std::uint32_t>(*detail::completion(ring, frame))
        .store(seq, std::memory_order_release);
}

/// Whether `frame` holds the frame for seq `expect`; if so, decode it into `out`. The polled word
/// is read with acquire ordering.
template <Mode M>
inline bool poll(const RingGeometry &ring, void *frame, std::uint32_t expect, FrameView &out) {
    if constexpr (M == Mode::BL16) {
        Payload *p = static_cast<Payload *>(frame);
        if (std::atomic_ref<std::uint32_t>(p->seq_num).load(std::memory_order_acquire) != expect) {
            return false;
        }
        out = FrameView{
            .data = reinterpret_cast<std::uint8_t *>(&p->value),
            .len = static_cast<std::uint32_t>(PAYLOAD_DATA_BYTES),
            .fn_id = p->decoder_id,
            .seq = expect,
        };
        return true;
    }
    if constexpr (M == Mode::CUQR) {
        // `expect` is not compared. False means no valid CUQR frame, which the caller drops.
        const CuqrHeader *h = detail::cuqr(frame);
        if ((h->magic != CUQR_MAGIC && h->magic != CUQS_MAGIC) || h->len > data_capacity<M>(ring)) {
            return false;
        }
        const bool reply = h->magic == CUQS_MAGIC;
        out = FrameView{
            .data = data<M>(ring, frame),
            .len = h->len,
            .fn_id = reply ? 0 : h->word,
            .seq = h->request_id,
            .status = reply ? static_cast<std::int32_t>(h->word) : 0,
            .request_id = h->request_id,
            .t_ptp_ns = h->t_ptp_ns,
            .reply = reply,
        };
        return true;
    }
    if (std::atomic_ref<std::uint32_t>(*detail::completion(ring, frame))
            .load(std::memory_order_acquire) != expect) {
        return false;
    }
    const BlvHeader *h = detail::blv(frame);
    TP_CHECK(h->magic == BLV_MAGIC && h->version == BLV_VERSION,
             "slot holds no BLV frame (magic 0x%08x, version %u)", h->magic, h->version);
    TP_CHECK(h->len <= data_capacity<M>(ring),
             "BLV frame claims %u B, more than its %zu B slot holds", h->len,
             data_capacity<M>(ring));
    out = FrameView{
        .data = data<M>(ring, frame),
        .len = h->len,
        .fn_id = h->fn_id,
        .seq = expect,
    };
    return true;
}

// `return F<M>(args...)` for frame mode `mode`; the BL16, BLV and CUQR forms are compiled apart.
#define CATALYST_FRAME_DISPATCH(mode, F, ...)                                                      \
    do {                                                                                           \
        const ::catalyst::transport::common::frame::Mode mode_ = (mode);                           \
        if (mode_ == ::catalyst::transport::common::frame::Mode::BL16) [[likely]] {                \
            return F<::catalyst::transport::common::frame::Mode::BL16>(__VA_ARGS__);               \
        }                                                                                          \
        if (mode_ == ::catalyst::transport::common::frame::Mode::BLV) {                            \
            return F<::catalyst::transport::common::frame::Mode::BLV>(__VA_ARGS__);                \
        }                                                                                          \
        ::catalyst::transport::common::frame::detail::require_mode(mode_);                         \
        return F<::catalyst::transport::common::frame::Mode::CUQR>(__VA_ARGS__);                   \
    } while (false)

inline std::size_t frame_bytes(const RingGeometry &ring) {
    CATALYST_FRAME_DISPATCH(ring.mode, frame_bytes, ring);
}

inline std::size_t data_capacity(const RingGeometry &ring) {
    CATALYST_FRAME_DISPATCH(ring.mode, data_capacity, ring);
}

inline std::uint8_t *data(const RingGeometry &ring, void *frame) {
    CATALYST_FRAME_DISPATCH(ring.mode, data, ring, frame);
}

/// Bytes to send for a staged and sealed frame: CUQR sends only its header and payload.
template <Mode M> inline std::size_t wire_bytes(const RingGeometry &ring, const void *frame) {
    if constexpr (M == Mode::CUQR) {
        return sizeof(CuqrHeader) + static_cast<const CuqrHeader *>(frame)->len;
    }
    return frame_bytes<M>(ring);
}

inline std::size_t wire_bytes(const RingGeometry &ring, const void *frame) {
    CATALYST_FRAME_DISPATCH(ring.mode, wire_bytes, ring, frame);
}

inline void stage(const RingGeometry &ring, void *frame, std::uint32_t fn_id, const void *src,
                  std::size_t len, const FrameView *reply_to = nullptr) {
    CATALYST_FRAME_DISPATCH(ring.mode, stage, ring, frame, fn_id, src, len, reply_to);
}

inline void seal(const RingGeometry &ring, void *frame, std::uint32_t seq) {
    CATALYST_FRAME_DISPATCH(ring.mode, seal, ring, frame, seq);
}

inline bool poll(const RingGeometry &ring, void *frame, std::uint32_t expect, FrameView &out) {
    CATALYST_FRAME_DISPATCH(ring.mode, poll, ring, frame, expect, out);
}

} // namespace catalyst::transport::common::frame
