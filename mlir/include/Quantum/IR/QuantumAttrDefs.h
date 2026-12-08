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
#include <optional>
#include <string>
#include <utility>

#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Types.h"

namespace catalyst {
namespace quantum {

/// The dynamic parameter arguments of an operator with their types, in operand order.
using DynamicShape = llvm::SmallVector<std::pair<std::string, llvm::SmallVector<mlir::Type>>>;

/// Named wire-group lengths, excluding control wires.
using WireLens = llvm::SmallVector<std::pair<std::string, size_t>>;

/// The length of a wire group whose number of wires is only known at run time, printed `?`.
inline constexpr size_t kDynamicNumWires = std::numeric_limits<size_t>::max();

/// The modifiers applied to an operator. The type of the work wires is only meaningful when there
/// are work wires.
struct OpModifiers {
    bool adjoint = false;
    unsigned numCtrls = 0;
    unsigned numWorkWires = 0;
    bool borrowedWorkWires = false;

    bool operator==(const OpModifiers &) const = default;
};

/// Move the work wires available to the controls into `modifiers`. Operators and graph op ids
/// spell them as a `ctrl_work_wires` wire argument and a `ctrl_work_wire_type` static argument.
void extractControlWorkWires(WireLens &wires, mlir::NamedAttrList &staticData,
                             OpModifiers &modifiers);

} // namespace quantum
} // namespace catalyst

#include "Quantum/IR/QuantumEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "Quantum/IR/QuantumAttributes.h.inc"
