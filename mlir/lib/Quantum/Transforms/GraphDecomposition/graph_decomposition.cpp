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

#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "Catalyst/Analysis/ResourceAnalysis.h"
#include "Catalyst/Analysis/ResourceResult.h"
#include "Driver/Timer.h"
#include "QRef/Transforms/Passes.h"
#include "Quantum/IR/QuantumOps.h"
#include "Quantum/Transforms/Passes.h"

#include "DGBuilder.hpp"
#include "DGSolver.hpp"
#include "DGTypes.hpp"
#include "DGUtils.hpp"
#include "GraphPrep.hpp"

#define DEBUG_TYPE "graph-decomposition"

using namespace mlir;
using namespace catalyst::quantum;
using namespace DecompGraph::Core;
using namespace DecompGraph::Solver;

namespace {

/**
 * @brief RAII wrapper around `catalyst::utils::Timer` that times the enclosing scope and dumps
 * the result when the scope exits (including on the early returns taken by pass failures).
 *
 * Timing is only collected when the driver is run with `ENABLE_DIAGNOSTICS=ON`; otherwise
 * `start()`/`dump()` are no-ops and the only cost is the `getenv` done by the Timer constructor.
 */
class ScopedDiagnosticTimer {
  public:
    explicit ScopedDiagnosticTimer(std::string name) : name(std::move(name)) { timer.start(); }
    ~ScopedDiagnosticTimer() { timer.dump(name); }

    ScopedDiagnosticTimer(const ScopedDiagnosticTimer &) = delete;
    ScopedDiagnosticTimer &operator=(const ScopedDiagnosticTimer &) = delete;

  private:
    catalyst::utils::Timer<> timer;
    std::string name;
};

llvm::json::Object operatorToJson(const OperatorNode &op) {
    llvm::json::Object obj;
    obj["id"] = op.id;
    obj["name"] = op.name;
    if (op.numWires >= 0) {
        obj["num_wires"] = op.numWires;
    }
    if (op.numParams >= 0) {
        obj["num_params"] = op.numParams;
    }
    if (!op.staticNamedArgs.empty()) {
        llvm::json::Object staticArgs;
        for (const auto &[key, value] : op.staticNamedArgs) {
            staticArgs[key] = value;
        }
        obj["static_named_args"] = std::move(staticArgs);
    }
    return obj;
}

llvm::json::Array ruleTermsToJson(const std::vector<RuleTerm> &terms) {
    llvm::json::Array arr;
    for (const auto &term : terms) {
        llvm::json::Object obj;
        obj["op"] = term.op.id;
        obj["multiplicity"] = static_cast<int64_t>(term.multiplicity);
        arr.push_back(std::move(obj));
    }
    return arr;
}

std::optional<std::string> lookupFrontendName(ModuleOp module, ModuleOp ruleLibrary,
                                              llvm::StringRef ruleId) {
    auto lookupIn = [&](ModuleOp m) -> std::optional<std::string> {
        if (!m) {
            return std::nullopt;
        }
        if (auto func = SymbolTable::lookupSymbolIn(m, ruleId)) {
            if (auto nameAttr = func->getAttrOfType<StringAttr>("frontend_name")) {
                return nameAttr.getValue().str();
            }
        }
        return std::nullopt;
    };
    if (auto name = lookupIn(module)) {
        return name;
    }
    return lookupIn(ruleLibrary);
}

void writeDecompositionGraphJson(const DecompositionGraph &graph, const GraphResult &solution,
                                 ModuleOp module, ModuleOp ruleLibrary, llvm::StringRef path) {
    llvm::json::Object root;
    root["version"] = 1;
    root["status"] = "solved";

    llvm::json::Object gateset;
    for (const auto &[name, cost] : graph.getGateset().ops) {
        gateset[name] = cost;
    }
    root["gateset"] = std::move(gateset);

    llvm::json::Array roots;
    for (const auto &op : graph.getRootOps()) {
        roots.push_back(op.id);
    }
    root["roots"] = std::move(roots);

    std::unordered_map<std::string, OperatorNode> operatorsById;
    auto addOp = [&](const OperatorNode &op) { operatorsById.emplace(op.id, op); };
    for (const auto &op : graph.getRootOps()) {
        addOp(op);
    }
    for (const auto &rule : graph.getRules()) {
        addOp(rule.output);
        for (const auto &input : rule.inputs) {
            addOp(input.op);
        }
    }
    for (const auto &[op, _] : solution) {
        addOp(op);
    }

    llvm::json::Array operators;
    for (const auto &[_, op] : operatorsById) {
        operators.push_back(operatorToJson(op));
    }
    root["operators"] = std::move(operators);

    llvm::json::Array rules;
    for (const auto &rule : graph.getRules()) {
        llvm::json::Object obj;
        obj["rule_id"] = rule.name;
        obj["output"] = rule.output.id;
        obj["inputs"] = ruleTermsToJson(rule.inputs);
        if (auto frontendName = lookupFrontendName(module, ruleLibrary, rule.name)) {
            obj["frontend_name"] = *frontendName;
        }
        rules.push_back(std::move(obj));
    }
    root["rules"] = std::move(rules);

    llvm::json::Object solutionObj;
    for (const auto &[op, chosen] : solution) {
        llvm::json::Object entry;
        if (chosen.isBasis) {
            entry["chosen_rule_id"] = nullptr;
        } else {
            entry["chosen_rule_id"] = chosen.ruleName;
        }
        entry["total_cost"] = chosen.totalCost;
        llvm::json::Object basisCounts;
        for (const auto &[basisOp, count] : chosen.basisCounts) {
            basisCounts[basisOp.id] = static_cast<int64_t>(count);
        }
        entry["basis_counts"] = std::move(basisCounts);
        solutionObj[op.id] = std::move(entry);
    }
    root["solution"] = std::move(solutionObj);
    root["unsolved"] = llvm::json::Array();

    std::string jsonStr = llvm::formatv("{0:2}", llvm::json::Value(std::move(root))).str() + "\n";
    std::ofstream ofile(path.str());
    if (!ofile.is_open()) {
        llvm::errs() << "Error: could not open decomposition graph output file: " << path << "\n";
        return;
    }
    ofile << jsonStr;
}

} // namespace

namespace catalyst {
namespace quantum {

#define GEN_PASS_DEF_GRAPHDECOMPOSITIONPASS
#include "Quantum/Transforms/Passes.h.inc"

struct GraphDecompositionPass : public impl::GraphDecompositionPassBase<GraphDecompositionPass> {
    using GraphDecompositionPassBase::GraphDecompositionPassBase;

    void runOnOperation() final {
        ScopedDiagnosticTimer totalTimer("decomp:total");

        ModuleOp module = getOperation();

        ///////////////////////////
        // Step 1–2: Prepare and solve the decomposition graph
        std::unique_ptr<DecompositionGraph> graph;
        OwningOpRef<ModuleOp> ruleLibrary;
        {
            ScopedDiagnosticTimer prepareTimer("decomp:prepare");

            // Collect op IDs via ResourceAnalysis from the quantum.node entry (flattened).
            catalyst::ResourceAnalysis analysis(module, {}, /*collectDetailedOperations=*/true);
            llvm::StringRef entryFuncName = analysis.getEntryFunc();

            std::vector<std::string> opIDs;
            if (const catalyst::ResourceResult *flat =
                    analysis.getFlattenedResource(entryFuncName)) {
                for (const auto &opID : flat->observedGraphOpIds) {
                    opIDs.push_back(opID.getKey().str());
                }
            }

            graph = GraphPrep::prepareGraph(module, opIDs,
                                            {
                                                .targetGateSetOption = targetGateSetOption,
                                                .fixedDecompsOption = fixedDecompsOption,
                                                .excludeDecompsOption = excludeDecompsOption,
                                                .bytecodeRulesFile = bytecodeRulesFile,
                                                .libQPDPath = libQPDPath,
                                                .libpythonPath = libpythonPath,
                                            },
                                            ruleLibrary);
        }
        if (!graph) {
            return signalPassFailure();
        }

        GraphResult solution;
        {
            ScopedDiagnosticTimer t("decomp:solver");
            DecompositionSolver solver(*graph);
            solution = solver.solve();
        }
        // Dump the solver's choices when asked for (`graph_decomposition(..., verbose=True)`), or
        // whenever the pass runs under `-debug-only=graph-decomposition` on a debug build. The
        // debug build routes the dump through `llvm::dbgs()` like the rest of this pass's debug
        // output, so it honours `-debug-output=...` rather than going straight to stderr.
        if (verboseOption) {
            showSolution(solution);
        } else {
            LLVM_DEBUG({
                std::ostringstream dump;
                showSolution(solution, dump);
                llvm::dbgs() << dump.str();
            });
        }

        if (outputJson) {
            if (outputFname.empty()) {
                llvm::errs() << "Error: output-json requires output-fname\n";
                return signalPassFailure();
            }
            writeDecompositionGraphJson(*graph, solution, module, ruleLibrary.get(), outputFname);
        }

        ///////////////////////////
        // Step 3: use decompose-lowering to apply the chosen decomposition rules.
        // Note that on-demand rules may have introduced mixed semantics at this point, but
        // decompose-lowering runs conversion and will ensure consistency
        {
            ScopedDiagnosticTimer fixpointTimer("decomp:decompose-lowering");

            ///////////////////////////
            // CQRs:
            //  - Adjoint: A chosen rule for an adjoint operator may re-emit its base decomposition
            //             wrapped in a `quantum.adjoint` region. Such a region is only reduced to
            //             op-level modified gates by `adjoint-lowering`. We therefore iterate
            //             `(decompose-lowering -> adjoint-lowering)` to a fixpoint.
            // The solver has already chosen every rule up front; this loop only applies them.

            // Collect only the rules on the chosen decomp tree, reachable from the circuit
            // root operators by following each op's chosen rule inputs.
            //
            // Note `solution` is the solver's map to target gateset, so it also holds ops explored
            // while costing rejected candidate rules (their inputs are solved to compute costs).
            // Feeding every one of those rules to the greedy decompose-lowering rewriter would
            // let stray rules fire on ops the chosen plan never routes through,
            // emitting gates beyond the planned resource counts.
            //
            // Basis rule names are collected too. `decompose-lowering` treats an empty
            // target-rules list as "apply every rule", so a circuit already in the target gateset
            // must still produce a non-empty list, or its terminals would be
            // decomposed by whatever rules happen to be loaded.
            qref::DecomposeLoweringPassOptions dlOptions;
            dlOptions.inlineRuleBody = inlineRuleBody;
            std::unordered_set<OperatorNode, OperatorNodeHash> visited;
            llvm::StringSet<> seenRules;
            std::vector<OperatorNode> worklist = graph->getRootOps();
            while (!worklist.empty()) {
                OperatorNode op = worklist.back();
                worklist.pop_back();
                if (!visited.insert(op).second) {
                    continue;
                }
                auto it = solution.find(op);
                if (it == solution.end()) {
                    continue;
                }
                const ChosenDecompRule &chosenRule = it->second;
                if (seenRules.insert(chosenRule.ruleName).second) {
                    dlOptions.targetRulesOption.push_back(chosenRule.ruleName);
                }
                for (const RuleTerm &input : chosenRule.inputs) {
                    worklist.push_back(input.op);
                }
            }
            // An empty target-rules option means "apply all" to decompose-lowering. An empty
            // rule set instead means that no decomposition is needed.
            if (seenRules.empty()) {
                return;
            }
            if (failed(GraphPrep::materializeSelectedLibraryRules(module, ruleLibrary.get(),
                                                                  seenRules))) {
                return signalPassFailure();
            }
            OpPassManager decomposePm("builtin.module");
            decomposePm.addPass(createDecomposeLoweringPass(dlOptions));
            if (failed(runPipeline(decomposePm, module))) {
                return signalPassFailure();
            }
        }
    }
};

} // namespace quantum
} // namespace catalyst
