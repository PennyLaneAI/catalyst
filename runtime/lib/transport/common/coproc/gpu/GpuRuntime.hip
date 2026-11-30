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

#include <algorithm>
#include <cstdint>
#include <string>

#include "Error.hpp"
#include "GpuRuntime.hpp"
#include "HipCheck.hpp"

#include <hip/hip_runtime.h>
#include <unistd.h>

namespace catalyst::transport::coproc {

GpuRuntime::GpuRuntime(int device) : device_(device) {
    int dc = 0;
    HIP_CHECK(hipGetDeviceCount(&dc), "hipGetDeviceCount");
    TP_CHECK(dc > 0, "GpuRuntime: no HIP device");
    TP_CHECK(device >= 0 && device < dc, "GpuRuntime: HIP device %d out of range (%d present)",
             device, dc);
    HIP_CHECK(hipSetDevice(device), "hipSetDevice");
    hipStream_t s = nullptr;
    HIP_CHECK(hipStreamCreate(&s), "hipStreamCreate");
    stream_ = s;
}

GpuRuntime::~GpuRuntime() {
    if (io_) {
        (void)hipHostUnregister(io_);
    }
    if (stop_host_) {
        (void)hipHostFree(stop_host_);
    }
    if (handoff_host_) {
        (void)hipHostFree(handoff_host_);
    }
    if (host_ring_) {
        (void)hipHostFree(host_ring_);
    }
    if (device_ring_) {
        (void)hipFree(device_ring_);
    }
    if (stream_) {
        (void)hipStreamDestroy(static_cast<hipStream_t>(stream_));
    }
}

GpuRuntime::RequestRing GpuRuntime::alloc_device_ring(std::size_t bytes) {
    TP_CHECK(!device_ring_ && !host_ring_, "GpuRuntime: a runtime allocates one request ring");
    // dma-buf export needs a page-aligned range, so round the size up and align the start.
    const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    RequestRing r{.size = (bytes + page - 1) / page * page};
    void *base = nullptr;
#if defined(__HIP_PLATFORM_AMD__)
    // NOTE: fine grained coherence is AMD specific and does not have
    // a CUDA equivalent, therefore, use standard `hipMalloc` in that case
    HIP_CHECK(hipExtMallocWithFlags(&base, r.size + page, hipDeviceMallocFinegrained),
              "hipExtMallocWithFlags(finegrained)");
#elif defined(__HIP_PLATFORM_NVIDIA__)
    HIP_CHECK(hipMalloc(&base, r.size + page), "hipMalloc");
#else
#error "Unsupported HIP platform"
#endif
    device_ring_ = base;
    r.ptr = reinterpret_cast<void *>((reinterpret_cast<std::uintptr_t>(base) + page - 1) &
                                     ~static_cast<std::uintptr_t>(page - 1));
    HIP_CHECK(hipMemset(r.ptr, 0, r.size), "hipMemset(ring)");
#if defined(__HIP_PLATFORM_NVIDIA__)
    const CUresult rc =
        cuMemGetHandleForAddressRange(&r.dmabuf_fd, reinterpret_cast<CUdeviceptr>(r.ptr), r.size,
                                      CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    TP_CHECK(rc == CUDA_SUCCESS, "cuMemGetHandleForAddressRange(DmaBufFd) failed: %d",
             static_cast<int>(rc));
#else
    HIP_CHECK(hipMemGetHandleForAddressRange(&r.dmabuf_fd, reinterpret_cast<hipDeviceptr_t>(r.ptr),
                                             r.size, hipMemRangeHandleTypeDmaBufFd, 0),
              "hipMemGetHandleForAddressRange(DmaBufFd)");
#endif
    return r;
}

GpuRuntime::RequestRing GpuRuntime::alloc_host_ring(std::size_t bytes) {
    TP_CHECK(!device_ring_ && !host_ring_, "GpuRuntime: a runtime allocates one request ring");
    const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    RequestRing r{.size = (bytes + page - 1) / page * page};
    HIP_CHECK(hipHostMalloc(&r.host, r.size, hipHostMallocMapped), "hipHostMalloc(ring)");
    host_ring_ = r.host;
    std::fill_n(static_cast<std::uint8_t *>(r.host), r.size, std::uint8_t{0});
    HIP_CHECK(hipHostGetDevicePointer(&r.ptr, r.host, 0), "hipHostGetDevicePointer(ring)");
    return r;
}

GpuRuntime::Handoff GpuRuntime::alloc_handoff(std::size_t bytes) {
    TP_CHECK(!handoff_host_, "GpuRuntime: alloc_handoff allocates one handoff");
    Handoff h;
    HIP_CHECK(hipHostMalloc((void **)&h.host, bytes, hipHostMallocMapped | hipHostMallocCoherent),
              "hipHostMalloc(handoff)");
    // Zero every slot so a stale seq can never look like a published reply.
    std::fill_n(h.host, bytes, std::uint8_t{0});
    HIP_CHECK(hipHostGetDevicePointer((void **)&h.dev, h.host, 0),
              "hipHostGetDevicePointer(handoff)");
    HIP_CHECK(hipHostMalloc((void **)&h.stop_host, sizeof(std::uint32_t),
                            hipHostMallocMapped | hipHostMallocCoherent),
              "hipHostMalloc(stop)");
    *h.stop_host = 0;
    HIP_CHECK(hipHostGetDevicePointer((void **)&h.stop_dev, h.stop_host, 0),
              "hipHostGetDevicePointer(stop)");
    handoff_host_ = h.host;
    stop_host_ = h.stop_host;
    return h;
}

bool GpuRuntime::blueflame() const {
#if defined(__HIP_PLATFORM_NVIDIA__)
    int major = 0;
    HIP_CHECK(hipDeviceGetAttribute(&major, hipDeviceAttributeComputeCapabilityMajor, device_),
              "hipDeviceGetAttribute(major)");
    return major >= 9;
#else
    return false;
#endif
}

bool GpuRuntime::shares_host_memory() const {
    int ats = 0;
    HIP_CHECK(hipDeviceGetAttribute(&ats, hipDeviceAttributePageableMemoryAccessUsesHostPageTables,
                                    device_),
              "hipDeviceGetAttribute(pageableMemoryAccessUsesHostPageTables)");
    return ats != 0;
}

void *GpuRuntime::map_io(void *reg, std::size_t bytes) {
    TP_CHECK(!io_, "GpuRuntime: map_io maps one register range");
    const auto page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
    const auto at = reinterpret_cast<std::uintptr_t>(reg);
    const std::uintptr_t first = at & ~(page - 1);
    const std::uintptr_t end = (at + bytes + page - 1) & ~(page - 1);
    void *base = reinterpret_cast<void *>(first);
    HIP_CHECK(hipHostRegister(base, end - first, hipHostRegisterMapped | hipHostRegisterIoMemory),
              "hipHostRegister(io)");
    io_ = base;
    void *dev = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(&dev, reg, 0), "hipHostGetDevicePointer(io)");
    return dev;
}

void GpuRuntime::zero(void *dev, std::size_t bytes) {
    HIP_CHECK(hipMemsetAsync(dev, 0, bytes, static_cast<hipStream_t>(stream_)), "hipMemsetAsync");
}

bool GpuRuntime::idle() { return hipStreamQuery(static_cast<hipStream_t>(stream_)) == hipSuccess; }

void GpuRuntime::sync() {
    if (stream_) {
        HIP_CHECK(hipStreamSynchronize(static_cast<hipStream_t>(stream_)), "hipStreamSynchronize");
    }
}

} // namespace catalyst::transport::coproc
