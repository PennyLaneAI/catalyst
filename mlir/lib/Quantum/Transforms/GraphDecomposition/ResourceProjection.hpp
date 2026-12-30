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

#include "llvm/ADT/StringMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "Catalyst/Analysis/ResourceResult.h"

#include "GraphPrep.hpp"

namespace catalyst {
namespace quantum {

/**
 * @brief Project the resources of each function onto the decomposition chosen for the module,
 * without applying it.
 *
 * As in the program after `graph-decomposition`, each decomposable op becomes a call to the
 * function of its chosen rule, which holds the rule's basis gates and calls the functions of the
 * rules of its other operators. The other operations are kept as they are.
 *
 * The decomposable ops left as they are keep their specializations, so the result can be projected
 * onto a later decomposition. The specializations that resource effects add are decomposed as
 * those of the program: their rules come from the module, the rule library, or are traced on
 * demand.
 *
 * @param module The module that holds the decomposition rules.
 * @param resources The resources of each function, with detailed operations.
 * @param entryFunc The function whose operations, and those of its callees, are decomposed.
 * @param options The options of the decomposition, as those of `graph-decomposition`.
 * @param loc Where to report a chosen rule whose resources cannot be found.
 * @param verbose Whether to print the decomposition rule chosen for each operator to stderr.
 * @return The resources of each function and rule function, or failure if the decomposition graph
 * cannot be built, or the resources of a chosen rule cannot be found.
 */
mlir::FailureOr<llvm::StringMap<ResourceResult>>
projectDecomposition(mlir::ModuleOp module, const llvm::StringMap<ResourceResult> &resources,
                     llvm::StringRef entryFunc, const GraphPrep::PrepOptions &options,
                     mlir::Location loc, bool verbose = false);

} // namespace quantum
} // namespace catalyst
