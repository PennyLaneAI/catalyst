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

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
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

    // walk all func::FuncOps within the operation.
    explicit ResourceAnalysis(ModuleOp moduleOp,
                              ArrayRef<ExtensionProvider> extensionProviders = {},
                              bool collectDetailedOperations = false);
    explicit ResourceAnalysis(func::FuncOp funcOp,
                              ArrayRef<ExtensionProvider> extensionProviders = {},
                              bool collectDetailedOperations = false);

    const llvm::StringMap<ResourceResult> &getResults() const { return funcResults; }

    // Move out the per-function resource counts, leaving the analysis without results.
    llvm::StringMap<ResourceResult> takeResults() { return std::move(funcResults); }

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

    // Counters for lifted-loop names (`for_loop_<N>` / `dyn_for_loop_<N>` / `while_loop_<N>` /
    // `dyn_while_loop_<N>`), so each prefix gets its own numbering sequence.
    int64_t forLoopCounter = 0;
    int64_t dynForLoopCounter = 0;
    int64_t whileLoopCounter = 0;
    int64_t dynWhileLoopCounter = 0;

    // Shared analysis manager.
    mlir::ModuleAnalysisManager analysisManager;

    // Counters for modifier context names
    // TODO: the counter will ensure uniqueness, but may not be sequential for a specific function,
    // if multiple modifier functions have name conflicts with module functions. Fix if possible.
    int64_t modifierContextCounter = 0;

    // Collect the extension analyses logic
    llvm::SmallVector<std::unique_ptr<ResourceAnalysisExtension>> extensionAnalyses;

    // Blank ResourceResult with empty data objects from each collector.
    ResourceResult makeEmptyResult() const;

    // `prefix` + counter; advance counter until the name is free in `funcResults`
    std::string makeUniqueSyntheticName(llvm::StringRef prefix, int64_t &counter);

    // Deterministic name for analyzing `funcName` under a modifier context:
    // `foo`, `A_foo`, `2C_foo`, `2C_A_foo`.
    std::string modifierContextFuncName(llvm::StringRef funcName, bool isAdjoint,
                                        unsigned numControlQubits);

    // analyze a region and accumulate results
    void analyzeRegion(Region &region, ResourceResult &result, bool isAdjoint,
                       unsigned numControlQubits, unsigned numWorkWires = 0,
                       bool isBorrowed = false);

    void recordLoopBody(Operation *loopOp, ResourceResult bodyResult,
                        std::optional<double> tripCount, StringRef prefix, int64_t &counter,
                        int64_t &dynCounter, ResourceResult &result);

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

    // categorize and count a single operation, and return the key it is counted under, if any
    std::optional<OpKey> collectOperation(Operation *op, ResourceResult &result, bool isAdjoint,
                                          unsigned numControlQubits, unsigned numWorkWires = 0);
    // collect the graph op id of a single operation, counted under `key` in `operations`
    void collectDetailedOperation(Operation *op, ResourceResult &result,
                                  const std::optional<OpKey> &key, bool isAdjoint,
                                  unsigned numControlQubits, unsigned numWorkWires = 0,
                                  bool isBorrowed = false) const;
};

} // namespace catalyst
