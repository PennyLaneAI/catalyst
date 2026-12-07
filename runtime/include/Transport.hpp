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

#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "TransportABI.h"

namespace catalyst::transport {

/**
 * @brief Memory kind: selects the allocation and registration path.
 */
enum class MemKind : int {
    CpuRam,
    GpuHbm,
    Ddr,
    Other,
};

/**
 * @brief Out-of-band connection parameters for bringing up a session.
 */
struct ConnectInfo {
    std::string peer;
    std::uint16_t oob_port;
};

/**
 * @brief Locally allocated and registered memory region.
 */
struct MemRegion {
    void *addr = nullptr;
    std::uint64_t size = 0;
    std::uint32_t lkey = 0;
    std::uint32_t rkey = 0;
    MemKind kind = MemKind::CpuRam;
};

/**
 * @brief Handle to a peer's memory region, exchanged over the out-of-band channel.
 */
struct PeerRef {
    std::uint32_t rkey = 0;
    std::uint64_t remote_addr = 0;
    std::uint64_t size = 0;
};

/**
 * @brief Transport kind a session uses for request/reply movement.
 */
struct ChannelDesc {
    std::string transport = "rdma";
};

/**
 * @brief Stateful transport session shared by the controller and coprocessor roles.
 *
 * Methods must be called in this order:
 *   1. connect           - bring up QPs + the out-of-band channel
 *   2. alloc_memory      - register the region (needs the connected context)
 *   3. exchange_keys     - swap region handles over the out-of-band channel
 *   4. establish_channel - program the channel from the local + peer regions
 *   5. (coprocessor) bind a coprocessor function before start()
 *   6. start / collect / stop
 */
class TransportSession {
  public:
    virtual ~TransportSession() = default;

    /**
     * @brief Bring up the connection (out-of-band handshake and QP transition to RTS).
     *
     * @param info Peer address and out-of-band port.
     *
     * @return `int`
     */
    virtual int connect(const ConnectInfo &info) = 0;

    /**
     * @brief Allocate and register a memory region on the device.
     *
     * @param size Size of the region in bytes.
     * @param kind Memory kind selecting the allocation and registration path.
     *
     * @return `MemRegion` The allocated and registered region.
     */
    virtual MemRegion alloc_memory(std::size_t size, MemKind kind) = 0;

    /**
     * @brief Where this backend wants the regions the core provisions for it.
     *
     * The core does not know which memory a backend can register; a device-side one may accept
     * only its own. Reported here so the core asks for what the backend supports.
     *
     * @return `MemKind`
     */
    virtual MemKind preferred_mem_kind() const { return MemKind::CpuRam; }

    /**
     * @brief Advertise a local region and receive the peer's region over the out-of-band channel.
     *
     * @param local The local region to advertise.
     *
     * @return `PeerRef` The peer's advertised region.
     */
    virtual PeerRef exchange_keys(const MemRegion &local) = 0;

    /**
     * @brief Program the data movement this session will run (single channel per session).
     *
     * @param desc Channel configuration.
     * @param local The local memory region.
     * @param peer The peer's memory region.
     */
    virtual void establish_channel(const ChannelDesc &desc, const MemRegion &local,
                                   const PeerRef &peer) = 0;

    /**
     * @brief Launch the engine (non-blocking; runs until stop()).
     */
    virtual void start() = 0;

    /**
     * @brief Wait for a result and scatter it into the reply buffers.
     *
     * @param replies Array of `n` buffers to write the results into.
     * @param replies_bytes Array of `n` capacities (bytes), one per reply buffer.
     * @param n Number of reply buffers.
     *
     * @return `int`
     */
    virtual int collect(void *const *replies, const std::uint64_t *replies_bytes,
                        std::size_t n) = 0;

    /**
     * @brief Stop the engine and join. Idempotent.
     */
    virtual void stop() = 0;

    /**
     * @brief Last round-trip time, in nanoseconds (for testing purposes).
     *
     * @return `std::uint64_t`
     */
    virtual std::uint64_t last_rtt_ns() const { return 0; }
};

/**
 * @brief Controller role: writes messages out and receives replies.
 */
class ControllerSession : public TransportSession {
  public:
    // Build the work item in slot `work_item_idx` from in_bytes and out_bytes.
    virtual void commit_work_item(std::uint32_t work_item_idx, std::uint64_t in_bytes,
                                  std::uint64_t out_bytes) = 0;

    // Fire one round using work item `work_item_idx` and whatever payload is currently in
    // data_slot(). Pairs with a subsequent collect(). Returns 0 on success.
    virtual int kick(std::uint32_t work_item_idx) = 0;

    // Current round's outbound slot in the transport-owned ring. The slot's capacity is
    // backend-defined and not exposed here; prefer write_data_slot(), which enforces it.
    virtual void *data_slot() = 0;

    // Copy `bytes` of payload into the current round's outbound slot, ready for kick().
    // Throws if `bytes` exceeds what the round was committed to carry, so an oversized
    // payload will fail. `decoder_id` picks the coprocessor-side decoder for this round.
    virtual void write_data_slot(const void *src, std::uint64_t bytes,
                                 std::uint32_t decoder_id) = 0;

    // Current round's reply slot in the transport-owned reply ring.
    virtual void *reply_slot() { return nullptr; }

    // Whether the backend issues its own rounds (a hardware pacer) instead of one per kick().
    virtual bool self_paced() const { return false; }

    // Self-paced backends only: start the backend's rounds and wait until it has run them all.
    // Returns 0 once the run completes; the backend keeps its own record of the rounds.
    virtual int run_paced() { throw std::logic_error("this backend does not pace its own rounds"); }
};

/**
 * @brief Per-message coprocessor function (CPU-style), invoked once per received message with
 * its payload, the payload's length and its fn_id (see CatalystCoprocessorFn in TransportABI.h).
 * Every transport and frame layout calls it the same way; the frame itself is never exposed.
 *
 * Returning COPROCESSOR_FN_ERROR reports that the message could not be processed. A memcpy
 * backend fails that round instead of delivering the reply. The cpu_verbs coprocessor treats it,
 * like any return outside 1..out_cap, as an error that stops its engine, so the controller
 * receives no reply; with CUQR frames it answers it (or any return over out_cap) with status 1
 * instead and keeps serving, and 0 is an empty result.
 */
using CoprocessorFn = CatalystCoprocessorFn;

/// The value a CoprocessorFn returns when it cannot process a message.
inline constexpr std::size_t COPROCESSOR_FN_ERROR = std::numeric_limits<std::size_t>::max();

/// The lifecycle hooks a coprocessor function's library may export as `<symbol>_info`. See
/// CatalystCoprocessorFnInfo in TransportABI.h.
using CoprocessorFnInfo = CatalystCoprocessorFnInfo;

/// The highest CoprocessorFnInfo version this runtime knows.
inline constexpr std::uint32_t COPROCESSOR_FN_ABI_VERSION = CATALYST_COPROCESSOR_FN_ABI_VERSION;

/// A ConnectX send queue a GPU engine posts its replies on, through the NIC's BlueFlame register.
struct CoprocSendQueue {
    void *blueflame;               // device mapping of the register's two halves
    std::uint32_t blueflame_bytes; // bytes in each half
    std::uint32_t slots;           // 64 B WQE slots
    std::uint32_t qpn;
    std::uint32_t reply_bytes;             // inline bytes each SEND carries
    std::uint32_t signal_every;            // WQEs per completion
    const volatile std::uint32_t *retired; // WQEs the NIC has completed, from the session
    std::uint32_t *posted;                 // WQEs posted, kept across engine restarts
    std::uint32_t taken;                   // set to 1 by a launcher whose engine posts on it
};

/// What an engine that posts its own replies writes into the handoff ring for each request.
struct alignas(16) CoprocReplyRecord {
    std::uint64_t result;   // the first 8 bytes of the reply's result
    std::uint32_t answered; // 0 for a request it dropped
    std::uint32_t seq;      // the request's seq
};
static_assert(sizeof(CoprocReplyRecord) == 16);
/// The records such an engine keeps in the handoff ring: request n's at n mod REPLY_RECORDS.
inline constexpr std::uint32_t REPLY_RECORDS = 256;

/**
 * @brief Data description for a persistent engine to receive and consume request messages, then
 * autonomously write a reply frame per request into the handoff ring, which the session reads.
 *
 * Both rings hold `ring_slots` frames, `slot_stride` bytes apart, in the frame layout
 * `frame_mode` names (the CATALYST_TRANSPORT_FRAME_* bit index: 0 for the 16 B frame, 1 for
 * BLV, 2 for CUQR; see doc/dev/backline.rst). Message n arrives in request slot n mod ring_slots,
 * complete once its polled word holds n + 1, and the engine answers it with a frame in the same
 * slot of the handoff ring: the reply's payload, the request's fn_id and, written last, n + 1.
 * CUQR frames have no polled word: `rx_flags` and `tx_flags` carry n + 1 instead (see below). A
 * launcher built for this layout reports CATALYST_COPROCESSOR_LAUNCHER_MIN_ABI_VERSION in its
 * `_info`, and returns nonzero for a `frame_mode` or message size its engine cannot handle.
 *
 * The session owns the buffers and keeps it valid until the engine has stopped
 * (set `*stop` nonzero, then synchronize) or has processed `total` messages.
 */
struct CoprocLaunchDesc {
    void *ring;                // recv request-slot ring base (device HBM or host RAM)
    std::uint32_t ring_slots;  // slot count of both rings; must be a power of two
    void *handoff;             // reply-slot ring base (engine -> session, e.g. gpu to cpu)
    void *stop;                // uint32_t teardown flag the engine polls
    std::uint64_t total;       // messages to process, or 0 = run until stopped
    void *stream;              // device queue to launch on (e.g. hipStream_t); null for host
    std::uint32_t frame_mode;  // layout of the frames in both rings
    std::uint32_t slot_stride; // bytes from one slot to the next, a power of two
    // CUQR only, else null: one host-mapped uint32 per slot each. The session sets
    // rx_flags[slot] = n + 1 once message n has arrived (shown only on the receive completion
    // queue), and the engine sets tx_flags[slot] = n + 1 once its reply frame is complete.
    void *rx_flags;
    void *tx_flags;
    // Optional. A launcher whose engine posts on it sets send_queue->taken, and its engine writes
    // CoprocReplyRecords instead of reply frames.
    CoprocSendQueue *send_queue;
};

/**
 * @brief Launch-once coprocessor function (GPU-style). Invoked once at start():
 * launches a persistent worker on the given datapath. Returns 0 on a successful
 * launch, nonzero on failure.
 */
using CoprocessorLauncherFn = int (*)(const CoprocLaunchDesc *desc, void *ctx);

/**
 * @brief Which of the two bind methods below a coprocessor function is passed to.
 */
enum class CoprocConvention : std::int32_t {
    PerMessage = 0, // CoprocessorFn: host, invoked once per received message
    LaunchOnce = 1, // CoprocessorLauncherFn: launches a persistent engine
};

/**
 * @brief Coprocessor role: receives messages, process, and returns replies.
 *
 * A coprocessor function comes in two conventions:
 * - a host/cpu per-message function vs.
 * - a device kernel launched once.
 * Each backend overrides only the setter it supports; the other keeps
 * the throwing default, so a mis-bind fails loudly at bind time.
 */
class CoprocessorSession : public TransportSession {
  public:
    /**
     * @brief Bind a per-message coprocessor function (CPU-style).
     *
     * Call before start(). `fn` is invoked once per received message, receiving the
     * message's decoder_id so it can dispatch internally; `ctx` is passed back on
     * every invocation and may be null.
     */
    virtual void set_coprocessor_fn(CoprocessorFn /*fn*/, void * /*ctx*/) {
        throw std::logic_error(
            "transport: per-message coprocessor function not supported by this backend");
    }

    /**
     * @brief Bind a launch-once coprocessor function (GPU-style).
     *
     * Call before start(). `fn` is invoked once (in start()) to launch a
     * persistent engine on the session's datapath; `ctx` may be null.
     */
    virtual void set_coprocessor_launcher(CoprocessorLauncherFn /*fn*/, void * /*ctx*/) {
        throw std::logic_error(
            "transport: launch-once coprocessor function not supported by this backend");
    }

    /**
     * @brief Which of the two coprocessor function convention this backend takes.
     *
     * Defaults to per-message.
     */
    virtual CoprocConvention coprocessor_fn_convention() const {
        return CoprocConvention::PerMessage;
    }
};

} // namespace catalyst::transport
