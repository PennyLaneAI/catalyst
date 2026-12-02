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
#include <string>
#include <utility>

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Location.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"

#include "Catalyst/Analysis/ResourceResult.h"

namespace catalyst {

/// The qubits that the replacement of an operation allocates. `alloc` is added to the allocations
/// of the function for every replaced operation. `peak` is how many of them are live at once.
/// Since each replacement releases its qubits before the next operation, the peak of the function
/// rises by the largest `peak` among its replaced operations, not by their sum. This is an upper
/// bound: it assumes that this operation runs where the qubits of the function peak.
struct WireEffect {
    double alloc = 0;
    double peak = 0;
};

/// What replaces an operation: each operation with its count per replaced operation, in any order.
/// The counts of an operation listed twice are added. Counts may be fractional, such as expected
/// counts. An empty `ops` removes the operation.
struct Substitution {
    llvm::SmallVector<std::pair<OpKey, double>> ops;
    WireEffect wires = {};
};

/// How a compilation pass changes the resources of a function, declared next to the pass so that
/// the resources after it can be estimated without running it.
///
/// An effect updates the operations that the function counts, and their graph op ids with them,
/// so that a later decomposition can be projected: an operation that the effect keeps keeps its
/// graph op id, and an operation that it adds has none, in `unidentifiedOperations`.
class ResourceEffect {
  public:
    virtual ~ResourceEffect() = default;

    /// Check that the effect is declared for the options of `pass`, or emit an error at `loc`.
    virtual mlir::LogicalResult verify(const mlir::Pass &pass, mlir::Location loc) const = 0;

    /// Update the resources of one function for `pass`, configured with its options.
    virtual void apply(ResourceResult &function, const mlir::Pass &pass) const = 0;
};

/// Returns what replaces an operation, or std::nullopt to keep it.
using SubstitutionRule =
    std::function<std::optional<Substitution>(const OpKey &op, const mlir::Pass &pass)>;
using TransferFunction = std::function<void(ResourceResult &function, const mlir::Pass &pass)>;
using OptionsVerifier = std::function<mlir::LogicalResult(const mlir::Pass &, mlir::Location)>;

/// The effect of a pass that changes nothing the analysis counts.
std::unique_ptr<ResourceEffect> makeIdentityEffect();

/// The effect of a pass that replaces each operation independently of the others. `rule` is called
/// once per distinct operation of each function. An operation that its own replacement lists keeps
/// its graph op id.
std::unique_ptr<ResourceEffect> makeSubstitutionEffect(SubstitutionRule rule,
                                                       OptionsVerifier verifier = nullptr);

/// The effect of a pass that needs a whole function's resources, but not their order. `transfer`
/// updates `operations`, and the graph op ids follow their counts: those of an operation whose
/// count drops are scaled down with it, and the operations whose count rises are added to
/// `unidentifiedOperations`.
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
