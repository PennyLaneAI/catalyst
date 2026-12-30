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

#include <functional>
#include <memory>
#include <optional>
#include <utility>

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Location.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"

#include "Catalyst/Analysis/ResourceResult.h"

namespace catalyst {

/// An operation that replaces another, with its count per replaced operation. `decomposable` says
/// whether it is the operation of a decomposable op, which a later decomposition decomposes; the
/// others, such as Pauli product rotations, are kept as they are.
struct SubstitutedOp {
    quantum::OpSpecializationAttr specialization;
    double count;
    bool decomposable;
};

/// What replaces an operation, in any order. The counts of an operation listed twice are added.
/// Counts may be fractional, such as expected counts. An empty `ops` removes the operation.
/// `numAllocQubits` qubits are added to the allocations of the function for every replaced
/// operation.
struct Substitution {
    llvm::SmallVector<SubstitutedOp> ops;
    double numAllocQubits = 0;
};

/// The specialization of the `quantum.custom` gate `name` on `numWires` wires with `numParams` f64
/// parameters, as the resource analysis counts it.
quantum::OpSpecializationAttr getGateSpecialization(mlir::MLIRContext *ctx, llvm::StringRef name,
                                                    size_t numWires, size_t numParams = 0,
                                                    bool adjoint = false);

/// The specialization of an uncontrolled `quantum.gphase`.
quantum::OpSpecializationAttr getGlobalPhaseSpecialization(mlir::MLIRContext *ctx);

/// The specialization of the PBC operation `name` (e.g. "PPR-pi/4" or "PPM") on the qubits of
/// `pauliWord`.
quantum::OpSpecializationAttr getPauliSpecialization(mlir::MLIRContext *ctx, llvm::StringRef name,
                                                     llvm::StringRef pauliWord);

/// How a compilation pass changes the resources of a function, declared next to the pass so that
/// the resources after it can be estimated without running it.
///
/// An effect updates the operations of the function by specialization, in `detailedOperations`,
/// and the specializations of its decomposable ops, in `observedSpecializations`. The counts by
/// name, in `operations`, follow from them.
class ResourceEffect {
  public:
    virtual ~ResourceEffect() = default;

    /// Check that the effect is declared for the options of `pass`, or emit an error at `loc`.
    virtual mlir::LogicalResult verify(const mlir::Pass &pass, mlir::Location loc) const = 0;

    /// Update the resources of one function for `pass`, configured with its options.
    virtual void apply(ResourceResult &function, const mlir::Pass &pass) const = 0;
};

/// Returns what replaces an operation, given by its specialization with its modifiers, or
/// std::nullopt to keep it.
using SubstitutionRule = std::function<std::optional<Substitution>(
    quantum::OpSpecializationAttr specialization, const mlir::Pass &pass)>;
using TransferFunction = std::function<void(ResourceResult &function, const mlir::Pass &pass)>;
using OptionsVerifier = std::function<mlir::LogicalResult(const mlir::Pass &, mlir::Location)>;

/// The effect of a pass that changes nothing the analysis counts.
std::unique_ptr<ResourceEffect> makeIdentityEffect();

/// The effect of a pass that replaces each operation independently of the others. `rule` is called
/// once per distinct specialization of each function.
std::unique_ptr<ResourceEffect> makeSubstitutionEffect(SubstitutionRule rule,
                                                       OptionsVerifier verifier = nullptr);

/// The effect of a pass that needs a whole function's resources, but not their order. `transfer`
/// updates `detailedOperations`, and adds the specializations of the decomposable ops it adds to
/// `observedSpecializations`.
std::unique_ptr<ResourceEffect> makeTransferEffect(TransferFunction transfer,
                                                   OptionsVerifier verifier = nullptr);

/// The resource effects of compilation passes, by pass argument (e.g. "to-ppr").
class ResourceEffectRegistry {
  public:
    static ResourceEffectRegistry &get();

    void add(llvm::StringRef passArgument, std::unique_ptr<ResourceEffect> effect);

    /// Returns nullptr if no effect is registered for `passArgument`.
    const ResourceEffect *lookup(llvm::StringRef passArgument) const;

  private:
    llvm::StringMap<std::unique_ptr<ResourceEffect>> effects;
};

/// Register the resource effects of the upstream MLIR passes that Catalyst pipelines use.
void registerUpstreamResourceEffects();

} // namespace catalyst
