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

#include "Catalyst/Analysis/ResourceEffect.h"

#include <optional>
#include <string>

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/WithColor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;

namespace catalyst {

namespace {

using quantum::OpSpecializationAttr;

/// Remove the specializations of `function` that have no count left.
void eraseUncounted(ResourceResult &function) {
    function.detailedOperations.remove_if([](const auto &entry) { return entry.second == 0; });
    function.observedSpecializations.remove_if([&](OpSpecializationAttr specialization) {
        return !function.detailedOperations.contains(specialization);
    });
}

class EffectWithVerifier : public ResourceEffect {
  public:
    explicit EffectWithVerifier(OptionsVerifier verifier) : verifier(std::move(verifier)) {}

    LogicalResult verify(const Pass &pass, Location loc) const override {
        return verifier ? verifier(pass, loc) : success();
    }

  private:
    OptionsVerifier verifier;
};

class IdentityEffect : public EffectWithVerifier {
  public:
    IdentityEffect() : EffectWithVerifier(nullptr) {}

    void apply(ResourceResult &, const Pass &) const override {}
};

class SubstitutionEffect : public EffectWithVerifier {
  public:
    SubstitutionEffect(SubstitutionRule rule, OptionsVerifier verifier)
        : EffectWithVerifier(std::move(verifier)), rule(std::move(rule)) {}

    void apply(ResourceResult &function, const Pass &pass) const override {
        // An operation that its own replacement lists is kept, not replaced again.
        llvm::MapVector<OpSpecializationAttr, double> operations;
        llvm::SetVector<OpSpecializationAttr> observed;
        for (const auto &[specialization, count] : function.detailedOperations) {
            std::optional<Substitution> substitution = rule(specialization, pass);
            if (!substitution) {
                operations[specialization] += count;
                if (function.observedSpecializations.contains(specialization)) {
                    observed.insert(specialization);
                }
                continue;
            }
            for (const SubstitutedOp &op : substitution->ops) {
                operations[op.specialization] += op.count * count;
                if (op.decomposable) {
                    observed.insert(op.specialization);
                }
            }
            function.numAllocQubits += substitution->numAllocQubits * count;
        }
        function.detailedOperations = std::move(operations);
        function.observedSpecializations = std::move(observed);
        eraseUncounted(function);
        function.setOperationsFromSpecializations();
    }

  private:
    SubstitutionRule rule;
};

class TransferEffect : public EffectWithVerifier {
  public:
    TransferEffect(TransferFunction transfer, OptionsVerifier verifier)
        : EffectWithVerifier(std::move(verifier)), transfer(std::move(transfer)) {}

    void apply(ResourceResult &function, const Pass &pass) const override {
        transfer(function, pass);
        eraseUncounted(function);
        function.setOperationsFromSpecializations();
    }

  private:
    TransferFunction transfer;
};

} // namespace

OpSpecializationAttr getGateSpecialization(MLIRContext *ctx, llvm::StringRef name, size_t numWires,
                                           size_t numParams, bool adjoint) {
    // As `CustomOp::getDynamicShape` and `CustomOp::getWireLens`.
    quantum::DynamicShape params;
    for (size_t i = 0; i < numParams; i++) {
        params.emplace_back(std::to_string(i), llvm::SmallVector<Type>{Float64Type::get(ctx)});
    }
    quantum::OpModifiers modifiers;
    modifiers.adjoint = adjoint;
    return OpSpecializationAttr::get(ctx, name, params, {{"wires", numWires}}, {}, std::nullopt,
                                     modifiers);
}

OpSpecializationAttr getGlobalPhaseSpecialization(MLIRContext *ctx) {
    // As `GlobalPhaseOp::getDynamicShape`.
    return OpSpecializationAttr::get(ctx, "GlobalPhase", {{"phi", {Float64Type::get(ctx)}}}, {});
}

OpSpecializationAttr getPauliSpecialization(MLIRContext *ctx, llvm::StringRef name,
                                            llvm::StringRef pauliWord) {
    // As the default `getResourceSpecialization` of the PBC operations.
    Builder builder(ctx);
    return OpSpecializationAttr::get(ctx, name, {}, {{"wires", pauliWord.size()}},
                                     builder.getDictionaryAttr(builder.getNamedAttr(
                                         "pauli_word", builder.getStringAttr(pauliWord))));
}

std::unique_ptr<ResourceEffect> makeIdentityEffect() { return std::make_unique<IdentityEffect>(); }

std::unique_ptr<ResourceEffect> makeSubstitutionEffect(SubstitutionRule rule,
                                                       OptionsVerifier verifier) {
    return std::make_unique<SubstitutionEffect>(std::move(rule), std::move(verifier));
}

std::unique_ptr<ResourceEffect> makeTransferEffect(TransferFunction transfer,
                                                   OptionsVerifier verifier) {
    return std::make_unique<TransferEffect>(std::move(transfer), std::move(verifier));
}

static llvm::ManagedStatic<ResourceEffectRegistry> registry;

ResourceEffectRegistry &ResourceEffectRegistry::get() { return *registry; }

void ResourceEffectRegistry::add(llvm::StringRef passArgument,
                                 std::unique_ptr<ResourceEffect> effect) {
    if (!effects.try_emplace(passArgument, std::move(effect)).second) {
        llvm::WithColor::warning() << "A resource effect for the pass '" << passArgument
                                   << "' is already registered; ignoring duplicate\n";
    }
}

const ResourceEffect *ResourceEffectRegistry::lookup(llvm::StringRef passArgument) const {
    auto it = effects.find(passArgument);
    return it == effects.end() ? nullptr : it->second.get();
}

void registerUpstreamResourceEffects() {
    [[maybe_unused]] static const bool once = [] {
        ResourceEffectRegistry::get().add("symbol-dce", makeIdentityEffect());
        return true;
    }();
}

} // namespace catalyst
