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

#include <algorithm>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "llvm/ADT/StringSet.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OwningOpRef.h"

#include "Quantum/IR/QuantumInterfaces.h"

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
    DecompositionProjection(const DecompositionGraph &graph, const GraphResult &solution)
        : graph(graph), solution(solution) {}

    ResourceResult projectFunction(const ResourceResult &result) {
        ResourceResult projected;
        projected.measurements = result.measurements;
        projected.classicalInstructions = result.classicalInstructions;
        projected.functionCalls = result.functionCalls;
        projected.varFunctionCalls = result.varFunctionCalls;
        projected.numAllocQubits = result.numAllocQubits;
        projected.numArgQubits = result.numArgQubits;
        projected.liveQubits = result.liveQubits;
        projected.peakQubits = result.peakQubits;
        projected.liveQubitsAtCall = result.liveQubitsAtCall;
        projected.unexpandedFunctionCalls = result.unexpandedFunctionCalls;
        projected.deviceName = result.deviceName;
        projected.isQnode = result.isQnode;
        projected.hasBranches = result.hasBranches;
        projected.hasDynLoop = result.hasDynLoop;
        projected.autoQubitManagement = result.autoQubitManagement;

        projected.operations = result.nonDecomposableOperations;
        projected.nonDecomposableOperations = result.nonDecomposableOperations;
        for (const auto &entry : result.detailedOperations) {
            if (result.observedGraphOpIds.contains(entry.getKey())) {
                addOperator(projected, entry.getKey(), entry.getValue());
            }
        }
        // Without a graph op id, the rules of an operation are not known, so it is kept only if it
        // is in the gate set.
        for (const auto &opEntry : result.unidentifiedOperations) {
            for (const auto &[size, count] : opEntry.getValue()) {
                if (count == 0) {
                    continue;
                }
                if (!graph.isTargetGate(GraphPrep::parseOperator(opEntry.getKey()))) {
                    undecomposable.insert(opEntry.getKey().str());
                    continue;
                }
                projected.operations[opEntry.getKey()][size] += count;
                projected.unidentifiedOperations[opEntry.getKey()][size] += count;
            }
        }
        return projected;
    }

    llvm::StringMap<ResourceResult> takeRuleFunctions() { return std::move(ruleFunctions); }

    /// The operations without a graph op id that are not in the gate set.
    const std::set<std::string> &getUndecomposable() const { return undecomposable; }

  private:
    void addOperator(ResourceResult &resources, llvm::StringRef graphOpId, double count) {
        OperatorNode node;
        node.id = graphOpId.str();
        auto chosen = solution.find(node);
        if (chosen == solution.end() || chosen->second.isBasis) {
            int numQubits = static_cast<int>(getGraphOpNumQubits(graphOpId).value_or(-1));
            // The number of parameters is not in the graph op id.
            OpKey op{GraphPrep::getGraphOpName(graphOpId).str(), numQubits, -1};
            resources.operations[op.name][{op.numWires, op.numParams}] += count;
            // Keep the graph op id, so that a later decomposition can be projected too.
            resources.detailedOperations[graphOpId] += count;
            resources.observedGraphOpIds.insert(graphOpId);
            resources.graphOpKeys.try_emplace(graphOpId, std::move(op));
            return;
        }
        addRuleCall(resources, chosen->second, count);
    }

    void addRuleCall(ResourceResult &resources, const ChosenDecompRule &rule, double count) {
        std::string name = rule.ruleName + "(" + rule.op.id + ")";
        resources.functionCalls[name] += count;
        // Where the gate is in the function is not known, so all its qubits may be live.
        double &live = resources.liveQubitsAtCall[name];
        live = std::max(live, resources.peakQubits);

        if (ruleFunctions.contains(name)) {
            return;
        }
        ruleFunctions[name] = ResourceResult();
        ResourceResult ruleResources;
        for (const RuleTerm &input : rule.inputs) {
            addOperator(ruleResources, input.op.id, input.multiplicity);
        }
        ruleFunctions[name] = std::move(ruleResources);
    }

    const DecompositionGraph &graph;
    const GraphResult &solution;
    llvm::StringMap<ResourceResult> ruleFunctions;
    std::set<std::string> undecomposable;
};

/// Collect the graph op ids of `funcName` and of the functions and loop bodies it calls.
void collectGraphOpIds(const llvm::StringMap<ResourceResult> &resources, llvm::StringRef funcName,
                       llvm::StringSet<> &visited, llvm::StringSet<> &opIDs) {
    auto it = resources.find(funcName);
    if (it == resources.end() || !visited.insert(funcName).second) {
        return;
    }
    const ResourceResult &result = it->second;
    for (const auto &opID : result.observedGraphOpIds) {
        opIDs.insert(opID.getKey());
    }
    for (const auto &call : result.functionCalls) {
        if (!result.unexpandedFunctionCalls.contains(call.getKey())) {
            collectGraphOpIds(resources, call.getKey(), visited, opIDs);
        }
    }
    for (const auto &call : result.varFunctionCalls) {
        collectGraphOpIds(resources, call.getKey(), visited, opIDs);
    }
}

} // namespace

FailureOr<llvm::StringMap<ResourceResult>>
projectDecomposition(ModuleOp module, const llvm::StringMap<ResourceResult> &resources,
                     llvm::StringRef entryFunc, const GraphPrep::PrepOptions &options, Location loc,
                     bool verbose) {
    llvm::StringSet<> visited;
    llvm::StringSet<> observed;
    collectGraphOpIds(resources, entryFunc, visited, observed);
    std::vector<std::string> opIDs;
    for (const auto &opID : observed) {
        opIDs.push_back(opID.getKey().str());
    }

    OwningOpRef<ModuleOp> ruleLibrary;
    std::unique_ptr<DecompositionGraph> graph =
        GraphPrep::prepareGraph(module, opIDs, options, ruleLibrary);
    if (!graph) {
        return failure();
    }

    DecompositionSolver solver(*graph);
    GraphResult solution = solver.solve();
    if (verbose) {
        showSolution(solution);
    }

    DecompositionProjection projection(*graph, solution);
    llvm::StringMap<ResourceResult> projected;
    for (const auto &entry : resources) {
        projected[entry.getKey()] = projection.projectFunction(entry.getValue());
    }
    if (const std::set<std::string> &ops = projection.getUndecomposable(); !ops.empty()) {
        InFlightDiagnostic diagnostic = emitError(loc) << "resource estimation cannot decompose ";
        llvm::interleaveComma(ops, diagnostic,
                              [&](const std::string &op) { diagnostic << "'" << op << "'"; });
        diagnostic << ", which the resource effects of earlier passes add: their decomposition "
                      "rules are not known, so they must be in the gate set";
        return diagnostic;
    }
    for (auto &entry : projection.takeRuleFunctions()) {
        projected[entry.getKey()] = std::move(entry.getValue());
    }
    return projected;
}

} // namespace quantum
} // namespace catalyst
