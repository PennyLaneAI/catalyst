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

#include "ResourceProjection.hpp"

#include <memory>
#include <set>
#include <string>
#include <vector>

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"

#include "DGSolver.hpp"
#include "DGTypes.hpp"
#include "DGUtils.hpp"

using namespace mlir;
using namespace DecompGraph::Core;
using namespace DecompGraph::Solver;

namespace catalyst {
namespace quantum {

namespace {

class DecompositionProjection {
  public:
    DecompositionProjection(const GraphResult &solution, ModuleOp module, ModuleOp ruleLibrary)
        : solution(solution), module(module), ruleLibrary(ruleLibrary) {}

    ResourceResult projectFunction(const ResourceResult &result) {
        ResourceResult projected;
        projected.measurements = result.measurements;
        projected.classicalInstructions = result.classicalInstructions;
        projected.functionCalls = result.functionCalls;
        projected.varFunctionCalls = result.varFunctionCalls;
        projected.numAllocQubits = result.numAllocQubits;
        projected.numArgQubits = result.numArgQubits;
        projected.unexpandedFunctionCalls = result.unexpandedFunctionCalls;
        projected.deviceName = result.deviceName;
        projected.isQnode = result.isQnode;
        projected.hasBranches = result.hasBranches;
        projected.hasDynLoop = result.hasDynLoop;
        projected.autoQubitManagement = result.autoQubitManagement;

        for (const auto &[specialization, count] : result.detailedOperations) {
            if (result.observedSpecializations.contains(specialization)) {
                addOperator(projected, specialization, count);
            } else {
                // Not a decomposable op: kept as it is.
                projected.detailedOperations[specialization] += count;
            }
        }
        projected.setOperationsFromSpecializations();
        return projected;
    }

    llvm::StringMap<ResourceResult> takeRuleFunctions() { return std::move(ruleFunctions); }

    /// The chosen rules whose function or resources cannot be found.
    const std::set<std::string> &getMissingRules() const { return missingRules; }

  private:
    void addOperator(ResourceResult &resources, OpSpecializationAttr specialization, double count) {
        auto chosen = solution.find(GraphPrep::getOperatorNode(specialization));
        if (chosen == solution.end() || chosen->second.isBasis) {
            resources.detailedOperations[specialization] += count;
            resources.observedSpecializations.insert(specialization);
            return;
        }
        addRuleCall(resources, chosen->second, count);
    }

    void addRuleCall(ResourceResult &resources, const ChosenDecompRule &rule, double count) {
        std::string name = rule.ruleName + "(" + rule.op.id + ")";
        resources.functionCalls[name] += count;

        if (!ruleFunctions.try_emplace(name).second) {
            return;
        }
        ResourceResult ruleResources;
        FailureOr<GraphPrep::RuleOperations> operations = getRuleOperations(rule.ruleName);
        if (failed(operations)) {
            missingRules.insert(rule.ruleName);
        } else {
            for (const auto &[specialization, multiplicity] : *operations) {
                addOperator(ruleResources, specialization, multiplicity);
            }
        }
        ruleResources.setOperationsFromSpecializations();
        ruleFunctions[name] = std::move(ruleResources);
    }

    /// The operations that the rule named `ruleName` produces, from its resources.
    FailureOr<GraphPrep::RuleOperations> getRuleOperations(llvm::StringRef ruleName) {
        auto rule = dyn_cast_or_null<func::FuncOp>(SymbolTable::lookupSymbolIn(module, ruleName));
        if (!rule && ruleLibrary) {
            rule =
                dyn_cast_or_null<func::FuncOp>(SymbolTable::lookupSymbolIn(ruleLibrary, ruleName));
        }
        auto resources = rule ? rule->getAttrOfType<DictionaryAttr>("resources") : nullptr;
        if (!resources) {
            return failure();
        }
        return GraphPrep::getRuleOperations(resources);
    }

    const GraphResult &solution;
    ModuleOp module;
    ModuleOp ruleLibrary;
    llvm::StringMap<ResourceResult> ruleFunctions;
    std::set<std::string> missingRules;
};

/// Collect the specializations of the decomposable ops of `funcName` and of the functions and loop
/// bodies it calls.
void collectSpecializations(const llvm::StringMap<ResourceResult> &resources,
                            llvm::StringRef funcName, llvm::StringSet<> &visited,
                            llvm::SetVector<OpSpecializationAttr> &specializations) {
    auto it = resources.find(funcName);
    if (it == resources.end() || !visited.insert(funcName).second) {
        return;
    }
    const ResourceResult &result = it->second;
    specializations.insert_range(result.observedSpecializations);
    for (const auto &call : result.functionCalls) {
        if (!result.unexpandedFunctionCalls.contains(call.getKey())) {
            collectSpecializations(resources, call.getKey(), visited, specializations);
        }
    }
    for (const auto &call : result.varFunctionCalls) {
        collectSpecializations(resources, call.getKey(), visited, specializations);
    }
}

} // namespace

FailureOr<llvm::StringMap<ResourceResult>>
projectDecomposition(ModuleOp module, const llvm::StringMap<ResourceResult> &resources,
                     llvm::StringRef entryFunc, const GraphPrep::PrepOptions &options, Location loc,
                     bool verbose) {
    llvm::StringSet<> visited;
    llvm::SetVector<OpSpecializationAttr> specializations;
    collectSpecializations(resources, entryFunc, visited, specializations);

    OwningOpRef<ModuleOp> ruleLibrary;
    std::unique_ptr<DecompositionGraph> graph =
        GraphPrep::prepareGraph(module, specializations.getArrayRef(), options, ruleLibrary);
    if (!graph) {
        return failure();
    }

    DecompositionSolver solver(*graph);
    GraphResult solution = solver.solve();
    if (verbose) {
        showSolution(solution);
    }

    DecompositionProjection projection(solution, module, ruleLibrary.get());
    llvm::StringMap<ResourceResult> projected;
    for (const auto &entry : resources) {
        projected[entry.getKey()] = projection.projectFunction(entry.getValue());
    }
    if (const std::set<std::string> &rules = projection.getMissingRules(); !rules.empty()) {
        InFlightDiagnostic diagnostic = emitError(loc)
                                        << "resource estimation cannot find the resources of the "
                                           "decomposition rules ";
        llvm::interleaveComma(rules, diagnostic,
                              [&](const std::string &rule) { diagnostic << "'" << rule << "'"; });
        return diagnostic;
    }
    for (auto &entry : projection.takeRuleFunctions()) {
        projected[entry.getKey()] = std::move(entry.getValue());
    }
    return projected;
}

} // namespace quantum
} // namespace catalyst
