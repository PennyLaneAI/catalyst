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

#include <map>
#include <tuple>

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/AnalysisManager.h"

#include "Catalyst/Analysis/ResourceResult.h"
#include "Catalyst/Analysis/ResourceResultExtension.h"
#include "PBC/IR/PBCOps.h"

using namespace mlir;

namespace catalyst {

class ResourceAnalysis {
  public:
    // Callable that constructs a ResourceAnalysisExtension collector for this run.
    using ExtensionProvider = std::function<std::unique_ptr<ResourceAnalysisExtension>()>;

    // DFS to obtain resource counts for module from entry func.
    explicit ResourceAnalysis(ModuleOp moduleOp,
                              ArrayRef<ExtensionProvider> extensionProviders = {},
                              bool collectDetailedOperations = false);

    // DFS from a funcOp to obtain resource counts for the funcOp.
    // Note: Does not detect mutual recursion.
    explicit ResourceAnalysis(func::FuncOp funcOp,
                              ArrayRef<ExtensionProvider> extensionProviders = {},
                              bool collectDetailedOperations = false);

    const llvm::StringMap<ResourceResult> &getResults() const { return funcResults; }

    const ResourceResult *getResult(llvm::StringRef funcName) const {
        auto it = funcResults.find(funcName);
        if (it == funcResults.end()) {
            return nullptr;
        }
        return &it->second;
    }

    // get the JIT entry function name (`llvm.emit_c_interface`), or first function
    llvm::StringRef getEntryFunc() const { return entryFuncName; }

    const ResourceResult *getFlattenedResource(llvm::StringRef funcName) const;

  private:
    bool collectDetailedOperations;

    // per-function resource counts
    llvm::StringMap<ResourceResult> funcResults;

    // Functions in the same recursive call-graph component share a group ID.
    llvm::StringMap<unsigned> recursiveFunctionGroups;

    // Flattened totals per function; filled on first `getFlattenedResource` call.
    mutable llvm::StringMap<ResourceResult> flattenedCache;

    // name of the entry function
    std::string entryFuncName;

    // Shared analysis manager.
    mlir::ModuleAnalysisManager analysisManager;

    // IR FuncOp names. Used so lifts/modifiers do not steal symbol
    // names even when those funcs were never analyzed (and thus are absent from funcResults/JSON).
    llvm::StringSet<> reservedNames;

    // (bareFuncName, isAdjoint, numControlQubits, numWorkWires, isBorrowed) → slot name
    // after uniquify. Needed so memoization still works when a synthetic name collides
    // with an existing symbol.

    // The slotname in turn corresponds to a ResourceResult in funcResults.
    std::map<std::tuple<std::string, bool, unsigned, unsigned, bool>, std::string>
        modifierAnalysisNames;

    // Collect the extension analyses logic
    llvm::SmallVector<std::unique_ptr<ResourceAnalysisExtension>> extensionAnalyses;

    // Blank ResourceResult with empty data objects from each collector.
    ResourceResult makeEmptyResult() const;

    // `prefix` + N until free vs reservedNames / funcResults; records the chosen name.
    std::string makeUniqueSyntheticName(llvm::StringRef prefix);

    // Deterministic name for analyzing `funcName` under a modifier context, e.g.
    // `foo`, `A_foo`, `2C_foo`, `1C_2Wz_foo`, `1C_2Wb_A_foo`.
    std::string modifierContextFuncName(llvm::StringRef funcName, bool isAdjoint,
                                        unsigned numControlQubits, unsigned numWorkWires = 0,
                                        bool isBorrowed = false);

    // Analyze `funcOp` under the given modifiers into a memoized funcResults slot.
    // Returns the slot name (or a uniquified variant on collision).
    std::string analyzeFunc(func::FuncOp funcOp, bool isAdjoint, unsigned numControlQubits,
                            unsigned numWorkWires = 0, bool isBorrowed = false);

    // analyze a region and accumulate results
    void analyzeRegion(Region &region, ResourceResult &result, bool isAdjoint,
                       unsigned numControlQubits, unsigned numWorkWires = 0,
                       bool isBorrowed = false);

    void recordLoopBody(Operation *loopOp, ResourceResult bodyResult,
                        std::optional<double> tripCount, StringRef prefix, ResourceResult &result);

    void analyzeForLoop(scf::ForOp forOp, ResourceResult &result, bool isAdjoint,
                        unsigned numControlQubits, unsigned numWorkWires = 0,
                        bool isBorrowed = false);
    void analyzeWhileLoop(scf::WhileOp whileOp, ResourceResult &result, bool isAdjoint,
                          unsigned numControlQubits, unsigned numWorkWires = 0,
                          bool isBorrowed = false);
    void analyzeIfOp(scf::IfOp ifOp, ResourceResult &result, bool isAdjoint,
                     unsigned numControlQubits, unsigned numWorkWires = 0, bool isBorrowed = false);
    void analyzeIndexSwitchOp(scf::IndexSwitchOp switchOp, ResourceResult &result, bool isAdjoint,
                              unsigned numControlQubits, unsigned numWorkWires = 0,
                              bool isBorrowed = false);
    void analyzePBCLayer(pbc::LayerOp layerOp, ResourceResult &result, bool isAdjoint,
                         unsigned numControlQubits, unsigned numWorkWires = 0,
                         bool isBorrowed = false);

    // categorize and count a single operation
    void collectOperation(Operation *op, ResourceResult &result, bool isAdjoint,
                          unsigned numControlQubits, unsigned numWorkWires = 0,
                          bool isBorrowed = false);
    void collectDetailedOperation(Operation *op, ResourceResult &result, bool isAdjoint,
                                  unsigned numControlQubits, unsigned numWorkWires = 0,
                                  bool isBorrowed = false) const;
};

} // namespace catalyst
