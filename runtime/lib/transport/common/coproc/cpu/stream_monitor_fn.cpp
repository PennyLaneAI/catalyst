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
 * A CoprocessorFn for a one-way stream (cpu_verbs with `stream=<frame bytes>`): it reads each
 * frame as 16-bit samples and publishes counts, a histogram and a recent run of samples in POSIX
 * shared memory, where a viewer on the same machine can draw them while the stream runs.
 *
 * `fn.` config keys: `shm=<name>` (default /catalyst-stream), `snap_ms=<n>` (default 50), how
 * often the run of samples is refreshed.
 */

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <new>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>

#include "TransportABI.h"

#include <fcntl.h>
#include <unistd.h>

namespace {

constexpr std::uint32_t kMagic = 0x4D525453; // "STRM"
constexpr std::uint32_t kVersion = 1;
constexpr std::size_t kSnapSamples = 4096;
constexpr std::size_t kHistBins = 256;
constexpr std::size_t kHistStride = 1024; // samples between two the histogram takes

/// What the viewer reads, little-endian and fixed. `seq` is odd while `snap` is being written.
struct Shared {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint64_t seq;
    std::uint64_t frames;
    std::uint64_t lost; // gaps in the frame numbers the session hands over as fn_id
    std::uint64_t bytes;
    std::uint64_t first_ns; // CLOCK_MONOTONIC, first and latest frame
    std::uint64_t last_ns;
    std::uint32_t frame_bytes;
    std::uint32_t snap_samples;
    std::uint64_t snap_frame;      // the frame `snap` was copied from
    std::uint64_t hist[kHistBins]; // sampled values by their top 8 bits, offset by 0x8000
    std::int16_t snap[kSnapSamples];
};

struct Ctx {
    Shared *shm = nullptr;
    std::uint64_t snap_ns = 50'000'000;
    std::uint64_t next_snap = 0;
    std::uint32_t expect = 0;
    bool started = false;
};

std::uint64_t now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<std::uint64_t>(ts.tv_sec) * 1'000'000'000ULL +
           static_cast<std::uint64_t>(ts.tv_nsec);
}

void store(std::uint64_t &field, std::uint64_t v) {
    std::atomic_ref<std::uint64_t>(field).store(v, std::memory_order_relaxed);
}

/// The value of `key` in a `key=value;...` config, or `dflt`.
std::string value(std::string_view config, std::string_view key, std::string_view dflt) {
    std::size_t pos = 0;
    while (pos <= config.size()) {
        const std::size_t end = std::min(config.find(';', pos), config.size());
        const std::string_view item = config.substr(pos, end - pos);
        const std::size_t eq = item.find('=');
        if (eq != std::string_view::npos && item.substr(0, eq) == key) {
            return std::string(item.substr(eq + 1));
        }
        pos = end + 1;
    }
    return std::string(dflt);
}

void *monitor_init(const char *config) {
    const std::string_view cfg = config != nullptr ? config : "";
    const std::string name = value(cfg, "shm", "/catalyst-stream");
    const int fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0644);
    if (fd < 0) {
        std::perror("stream_monitor: shm_open");
        return nullptr;
    }
    fchmod(fd, 0644); // readable by a viewer that is not root, whatever the umask
    if (ftruncate(fd, sizeof(Shared)) != 0) {
        std::perror("stream_monitor: ftruncate");
        close(fd);
        return nullptr;
    }
    void *p = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        std::perror("stream_monitor: mmap");
        return nullptr;
    }
    auto *shm = static_cast<Shared *>(p);
    std::memset(shm, 0, sizeof(Shared));
    shm->version = kVersion;
    std::atomic_ref<std::uint32_t>(shm->magic).store(kMagic, std::memory_order_release);

    auto *ctx = new (std::nothrow) Ctx;
    if (ctx == nullptr) {
        munmap(p, sizeof(Shared));
        return nullptr;
    }
    ctx->shm = shm;
    ctx->snap_ns = std::stoull(value(cfg, "snap_ms", "50")) * 1'000'000ULL;
    std::fprintf(stderr, "[stream_monitor] publishing in /dev/shm%s\n", name.c_str());
    return ctx;
}

void monitor_fini(void *p) {
    auto *ctx = static_cast<Ctx *>(p);
    if (ctx == nullptr) {
        return;
    }
    munmap(ctx->shm, sizeof(Shared)); // left in place, so the viewer still shows the end
    delete ctx;
}

} // namespace

/**
 * @brief Count one frame of the stream and publish what it holds.
 *
 * @param in The frame.
 * @param len Its bytes.
 * @param fn_id The frame's number, counted by the session from the first frame.
 * @param out Unused: a stream sends nothing back.
 * @param out_cap Unused.
 * @param ctx From stream_monitor_info()->init.
 * @return 0, as nothing goes back.
 */
extern "C" std::size_t stream_monitor(const void *in, std::size_t len, std::uint32_t fn_id,
                                      void * /*out*/, std::size_t /*out_cap*/, void *ctx) {
    auto *c = static_cast<Ctx *>(ctx);
    if (c == nullptr || in == nullptr) {
        return 0;
    }
    Shared *s = c->shm;
    const std::uint64_t t = now_ns();
    if (!c->started) {
        c->started = true;
        c->expect = fn_id;
        s->frame_bytes = static_cast<std::uint32_t>(len);
        store(s->first_ns, t);
    }
    if (fn_id > c->expect) {
        store(s->lost, s->lost + (fn_id - c->expect));
    }
    c->expect = fn_id + 1;

    const auto *v = static_cast<const std::int16_t *>(in);
    const std::size_t n = len / sizeof(std::int16_t);
    for (std::size_t i = 0; i < n; i += kHistStride) {
        const auto bin =
            static_cast<std::uint16_t>(static_cast<std::uint16_t>(v[i]) ^ 0x8000u) >> 8;
        store(s->hist[bin], s->hist[bin] + 1);
    }

    if (t >= c->next_snap) {
        c->next_snap = t + c->snap_ns;
        std::atomic_ref<std::uint64_t> seq(s->seq);
        seq.store(s->seq + 1, std::memory_order_relaxed); // odd: being written
        std::atomic_thread_fence(std::memory_order_release);
        const std::size_t m = n < kSnapSamples ? n : kSnapSamples;
        std::memcpy(s->snap, v, m * sizeof(std::int16_t));
        s->snap_samples = static_cast<std::uint32_t>(m);
        s->snap_frame = fn_id;
        seq.store(s->seq + 1, std::memory_order_release); // even: whole
    }

    store(s->bytes, s->bytes + len);
    store(s->last_ns, t);
    store(s->frames, s->frames + 1);
    return 0;
}

/// The lifecycle hooks: init opens the shared memory, fini unmaps it.
extern "C" const CatalystCoprocessorFnInfo *stream_monitor_info() {
    static const CatalystCoprocessorFnInfo info = {2, 0, monitor_init, monitor_fini};
    return &info;
}
