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

namespace catalyst::transport::coproc {

class GpuRuntime {
  public:
    explicit GpuRuntime(int device);
    ~GpuRuntime();
    GpuRuntime(const GpuRuntime &) = delete;
    GpuRuntime &operator=(const GpuRuntime &) = delete;

    /// The ring a peer writes requests into, in device memory or in host memory. One per runtime.
    struct RequestRing {
        void *ptr = nullptr;  // device pointer; for a device ring also the NIC's I/O address
        void *host = nullptr; // host pointer of a ring in host memory
        std::size_t size = 0; // ring size, in whole host pages
        int dmabuf_fd = -1;   // a device ring's export fd; caller closes after ibv_reg_dmabuf_mr
    };
    RequestRing alloc_device_ring(std::size_t bytes);
    RequestRing alloc_host_ring(std::size_t bytes);

    // The host-mapped GPU->CPU reply ring: the persistent kernel writes a reply frame per message
    // into it, laid out like the request ring, and a CPU thread polls it.
    struct Handoff {
        std::uint8_t *host = nullptr;       // CPU-side view of the ring
        std::uint8_t *dev = nullptr;        // device-side view of the same pages
        std::uint32_t *stop_host = nullptr; // CPU-side teardown flag
        std::uint32_t *stop_dev = nullptr;  // device-side view of the same flag
    };
    Handoff alloc_handoff(std::size_t bytes);

    void sync(); // hipStreamSynchronize
    bool idle(); // whether the stream has finished its work

    /// Whether the device can copy a WQE to a NIC's BlueFlame register: NVIDIA, Hopper or later.
    bool blueflame() const;
    /// Whether the device shares host memory coherently, as a GH200 does over NVLink-C2C.
    bool shares_host_memory() const;
    /// A device pointer to `bytes` of a device's registers mapped at `reg`, such as a NIC's.
    void *map_io(void *reg, std::size_t bytes);
    /// Zero `bytes` at the device pointer `dev`, in stream order.
    void zero(void *dev, std::size_t bytes);

    // Session owns the stream; expose it (as void*) so a launcher can enqueue the
    // persistent kernel on it via a CoprocLaunchDesc descriptor.
    void *stream() const { return stream_; }

  private:
    int device_;
    void *stream_ = nullptr;               // hipStream_t
    void *device_ring_ = nullptr;          // owned; hipFree in dtor
    void *host_ring_ = nullptr;            // owned; hipHostFree in dtor
    std::uint8_t *handoff_host_ = nullptr; // owned; hipHostFree in dtor
    std::uint32_t *stop_host_ = nullptr;   // owned; hipHostFree in dtor
    void *io_ = nullptr;                   // map_io's pages; hipHostUnregister in dtor
};

} // namespace catalyst::transport::coproc
