// Copyright 2025 Xanadu Quantum Technologies Inc.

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

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "Catalyst/Analysis/ResourceInterfaces.h"
#include "PBC/IR/PBCOpInterfaces.h"

//===----------------------------------------------------------------------===//
// PBC ops declarations.
//===----------------------------------------------------------------------===//

#include "PBC/IR/PBCDialect.h"
#include "QRef/IR/QRefTypes.h"
#define GET_OP_CLASSES
#include "PBC/IR/PBCOps.h.inc"

namespace catalyst {
namespace pbc {

/// Whether a state is a magic or catalyst state, which can only be fabricated.
bool isNonStabilizerState(LogicalInitKind initState);

/// Whether a state is a catalyst state of arXiv:2612.13839.
bool isCatalystState(LogicalInitKind initState);

/// The angle beta with RY(beta)|0⟩ equal to a catalyst state.
double catalystStateAngle(LogicalInitKind initState);

} // namespace pbc
} // namespace catalyst
