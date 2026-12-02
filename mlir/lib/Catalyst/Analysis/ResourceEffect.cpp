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

#include <algorithm>
#include <map>
#include <tuple>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/WithColor.h"

using namespace mlir;

namespace catalyst {

namespace {

using OperationCounts = ResourceResult::OperationCounts;
using OpTuple = std::tuple<std::string, int, int>;

void addCount(OperationCounts &counts, const OpKey &op, double count) {
    counts[op.name][{op.numWires, op.numParams}] += count;
}

void addCounts(OperationCounts &dest, const OperationCounts &source) {
    for (const auto &opEntry : source) {
        for (const auto &[size, count] : opEntry.getValue()) {
            dest[opEntry.getKey()][size] += count;
        }
    }
}

double getCount(const OperationCounts &counts, const OpKey &op) {
    auto it = counts.find(op.name);
    if (it == counts.end()) {
        return 0;
    }
    auto sizeIt = it->second.find({op.numWires, op.numParams});
    return sizeIt == it->second.end() ? 0 : sizeIt->second;
}

/// The substitutions of a rule for one function, so that the rule is called once per distinct
/// operation, for both the operations and their graph op ids.
class Substitutions {
  public:
    Substitutions(const SubstitutionRule &rule, const Pass &pass) : rule(rule), pass(pass) {}

    /// What replaces `op`, or nullptr to keep it.
    const Substitution *get(const OpKey &op) {
        auto [it, inserted] = cache.try_emplace({op.name, op.numWires, op.numParams});
        if (inserted) {
            it->second = rule(op, pass);
        }
        return it->second ? &*it->second : nullptr;
    }

  private:
    const SubstitutionRule &rule;
    const Pass &pass;
    std::map<OpTuple, std::optional<Substitution>> cache;
};

/// Replace the operations of `counts` that `substitutions` replaces. The operations that replace
/// them are added to `added`, except an operation that its own replacement lists, which stays in
/// `counts`. `onReplace` is called with the substitution and the count of each replaced operation.
template <typename OnReplace>
void substitute(OperationCounts &counts, Substitutions &substitutions, OperationCounts &added,
                OnReplace onReplace) {
    OperationCounts kept;
    for (const auto &opEntry : counts) {
        for (const auto &[size, count] : opEntry.getValue()) {
            OpKey op{opEntry.getKey().str(), size.first, size.second};
            const Substitution *substitution = substitutions.get(op);
            if (!substitution) {
                kept[opEntry.getKey()][size] += count;
                continue;
            }
            for (const auto &[newOp, newCount] : substitution->ops) {
                addCount(newOp == op ? kept : added, newOp, newCount * count);
            }
            onReplace(*substitution, count);
        }
    }
    counts = std::move(kept);
}

/// Remove a graph op id from `function`.
void eraseGraphOpId(ResourceResult &function, llvm::StringRef opId) {
    function.detailedOperations.erase(opId);
    function.observedGraphOpIds.erase(opId);
    function.graphOpKeys.erase(opId);
}

/// Replace the graph op ids of `function` whose operations `substitutions` replaces. The
/// operations that replace them are added to `added`, except an operation that its own
/// replacement lists, which keeps its graph op id.
void substituteGraphOpIds(ResourceResult &function, Substitutions &substitutions,
                          OperationCounts &added) {
    llvm::SmallVector<std::pair<std::string, OpKey>> replaced;
    for (const auto &entry : function.graphOpKeys) {
        if (substitutions.get(entry.getValue())) {
            replaced.emplace_back(entry.getKey().str(), entry.getValue());
        }
    }
    for (const auto &[opId, op] : replaced) {
        double count = function.detailedOperations.lookup(opId);
        eraseGraphOpId(function, opId);
        for (const auto &[newOp, newCount] : substitutions.get(op)->ops) {
            if (newOp != op) {
                addCount(added, newOp, newCount * count);
                continue;
            }
            function.detailedOperations[opId] += newCount * count;
            function.observedGraphOpIds.insert(opId);
            function.graphOpKeys.try_emplace(opId, op);
        }
    }
}

/// Update the graph op ids of `function` after its operations changed from `before`: those of an
/// operation whose count drops are scaled down with it, and the operations whose count rises are
/// added to `unidentifiedOperations`.
void followOperationCounts(ResourceResult &function, const OperationCounts &before) {
    std::map<OpTuple, double> scales;
    for (const auto &opEntry : before) {
        for (const auto &[size, count] : opEntry.getValue()) {
            OpKey op{opEntry.getKey().str(), size.first, size.second};
            double after = getCount(function.operations, op);
            if (after < count) {
                scales[{op.name, op.numWires, op.numParams}] = after / count;
            }
        }
    }
    OperationCounts added;
    for (const auto &opEntry : function.operations) {
        for (const auto &[size, count] : opEntry.getValue()) {
            OpKey op{opEntry.getKey().str(), size.first, size.second};
            double previous = getCount(before, op);
            if (count > previous) {
                addCount(added, op, count - previous);
            }
        }
    }

    auto getScale = [&](const OpKey &op) -> std::optional<double> {
        auto it = scales.find({op.name, op.numWires, op.numParams});
        return it == scales.end() ? std::nullopt : std::optional<double>(it->second);
    };
    llvm::SmallVector<std::string> removed;
    for (const auto &entry : function.graphOpKeys) {
        std::optional<double> scale = getScale(entry.getValue());
        if (!scale) {
            continue;
        }
        if (*scale == 0) {
            removed.push_back(entry.getKey().str());
        } else if (auto it = function.detailedOperations.find(entry.getKey());
                   it != function.detailedOperations.end()) {
            it->second *= *scale;
        }
    }
    for (const std::string &opId : removed) {
        eraseGraphOpId(function, opId);
    }
    for (OperationCounts *counts :
         {&function.nonDecomposableOperations, &function.unidentifiedOperations}) {
        OperationCounts scaled;
        for (const auto &opEntry : *counts) {
            for (const auto &[size, count] : opEntry.getValue()) {
                std::optional<double> scale =
                    getScale({opEntry.getKey().str(), size.first, size.second});
                if (!scale || *scale != 0) {
                    scaled[opEntry.getKey()][size] = count * scale.value_or(1);
                }
            }
        }
        *counts = std::move(scaled);
    }
    addCounts(function.unidentifiedOperations, added);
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
        Substitutions substitutions(rule, pass);

        OperationCounts added;
        double extraPeak = 0;
        substitute(function.operations, substitutions, added,
                   [&](const Substitution &substitution, double count) {
                       function.numAllocQubits += substitution.wires.alloc * count;
                       if (count != 0) {
                           extraPeak = std::max(extraPeak, substitution.wires.peak);
                       }
                   });
        addCounts(function.operations, added);
        function.peakQubits += extraPeak;

        // The graph op ids follow the operations
        OperationCounts unidentified;
        auto ignore = [](const Substitution &, double) {};
        substitute(function.nonDecomposableOperations, substitutions, unidentified, ignore);
        substitute(function.unidentifiedOperations, substitutions, unidentified, ignore);
        substituteGraphOpIds(function, substitutions, unidentified);
        addCounts(function.unidentifiedOperations, unidentified);
    }

  private:
    SubstitutionRule rule;
};

class TransferEffect : public EffectWithVerifier {
  public:
    TransferEffect(TransferFunction transfer, OptionsVerifier verifier)
        : EffectWithVerifier(std::move(verifier)), transfer(std::move(transfer)) {}

    void apply(ResourceResult &function, const Pass &pass) const override {
        OperationCounts before = function.operations;
        transfer(function, pass);
        followOperationCounts(function, before);
    }

  private:
    TransferFunction transfer;
};

} // namespace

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
