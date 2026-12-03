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

/// Posting a reply as an inline SEND from an NVIDIA GPU thread (CoprocSendQueue).

#pragma once
#include <cstdint>

#include <hip/hip_runtime.h>

#if !defined(__HIP_PLATFORM_NVIDIA__)
#error "DeviceSend.hpp needs an NVIDIA GPU"
#endif

namespace catalyst::transport::coproc {

inline constexpr std::uint32_t SEND_WQE_BYTES = 64;
inline constexpr std::uint32_t SEND_FRAME_BYTES = 32;
static_assert(SEND_FRAME_BYTES == 2 * sizeof(int4), "two lanes read a frame in one instruction");
static_assert(SEND_WQE_BYTES - 16 - 4 >= SEND_FRAME_BYTES, "a reply fits one WQE inline");

__device__ inline std::uint32_t to_be32(std::uint32_t v) { return __byte_perm(v, 0, 0x0123); }

/// Write into `wqe`, in shared memory, an inline SEND of the first `bytes` of `frame`.
__device__ inline void write_send_wqe(int4 *wqe, std::uint32_t index, std::uint32_t qpn,
                                      std::uint32_t bytes, bool signaled,
                                      const std::uint32_t *frame) {
    constexpr std::uint32_t OPCODE_SEND = 0x0a;
    constexpr std::uint32_t CQ_UPDATE = 0x08;
    constexpr std::uint32_t INLINE = 0x80000000U;
    const std::uint32_t units = 1 + (4 + bytes + 15) / 16;
    wqe[0] = int4{static_cast<int>(to_be32(((index & 0xFFFFU) << 8) | OPCODE_SEND)),
                  static_cast<int>(to_be32((qpn << 8) | units)),
                  static_cast<int>(to_be32(signaled ? CQ_UPDATE : 0U)), 0};
    wqe[1] = int4{static_cast<int>(to_be32(bytes | INLINE)), static_cast<int>(frame[0]),
                  static_cast<int>(frame[1]), static_cast<int>(frame[2])};
    wqe[2] = int4{static_cast<int>(frame[3]), static_cast<int>(frame[4]),
                  static_cast<int>(frame[5]), static_cast<int>(frame[6])};
    wqe[3] = int4{static_cast<int>(frame[7]), 0, 0, 0};
}

/// Copy the WQE to the BlueFlame register at `reg` in one write, with Hopper's bulk copy engine.
/// The NIC takes the WQE from this write alone: the send queue buffer and the doorbell record,
/// which libmlx5 writes too, are left alone. That needs one reply in flight at a time, which the
/// HSB controller keeps by starting a round only after the last one's reply.
__device__ inline void copy_to_blueflame(void *reg, const int4 *wqe) {
#if __CUDA_ARCH__ >= 900
    const auto src = static_cast<std::uint32_t>(__cvta_generic_to_shared(wqe));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(reg), "r"(src),
                 "n"(SEND_WQE_BYTES)
                 : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
#else
    __trap();
#endif
}

/// Wait until the last copy_to_blueflame has read its WQE, so the buffer can be written again.
__device__ inline void wait_blueflame_read() {
#if __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
#endif
}

/// Wait until the last copy_to_blueflame has written its WQE.
__device__ inline void wait_blueflame() {
#if __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}

} // namespace catalyst::transport::coproc
