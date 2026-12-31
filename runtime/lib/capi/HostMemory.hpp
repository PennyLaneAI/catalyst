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

// Buffers that compiled programs allocate through the runtime.
//
// Windows has no aligned_alloc, and memory from _aligned_malloc must be freed with _aligned_free.
// So that one free function works for every buffer, all of them come from _aligned_malloc there.

#pragma once

#include <cstddef>
#include <cstdlib>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace Catalyst::Runtime {

#ifdef _WIN32
// The alignment of malloc on x64, which MLIR's lowering of memref.alloc relies on.
inline constexpr size_t MallocAlignment = 16;

inline void *hostAlloc(size_t size) { return _aligned_malloc(size, MallocAlignment); }

inline void *hostAlignedAlloc(size_t alignment, size_t size) {
    return _aligned_malloc(size, alignment < MallocAlignment ? MallocAlignment : alignment);
}

inline void hostFree(void *ptr) { _aligned_free(ptr); }
#else
inline void *hostAlloc(size_t size) { return malloc(size); }

inline void *hostAlignedAlloc(size_t alignment, size_t size) {
    return aligned_alloc(alignment, size);
}

inline void hostFree(void *ptr) { free(ptr); }
#endif

} // namespace Catalyst::Runtime
