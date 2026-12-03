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

#include <cstdint>

#include "llvm/Support/MathExtras.h"
#include "mlir/IR/BuiltinTypes.h"

namespace catalyst {
namespace transport {

// The bytes one buffer element takes in a round: eight per index, and otherwise the element's bit
// width rounded up to whole bytes, so one per i1, since the syndrome is not bit-packed.
inline int64_t roundElementBytes(mlir::Type elemTy) {
    return mlir::isa<mlir::IndexType>(elemTy) ? 8
                                              : llvm::divideCeil(elemTy.getIntOrFloatBitWidth(), 8);
}

} // namespace transport
} // namespace catalyst
