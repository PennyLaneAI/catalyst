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

#include <llvm/Support/raw_ostream.h>
#include <llvm/TableGen/Record.h>
#include <mlir/IR/MLIRContext.h>
#define DEBUG_TYPE "resource-analysis"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"

#include "Catalyst/Analysis/ResourceAnalysis.h"
#include "Catalyst/Analysis/ResourceResult.h"
#include "Catalyst/IR/CatalystDialect.h"
#include "Catalyst/Utils/SCFUtils.h"
#include "MBQC/IR/MBQCOps.h"
#include "PBC/IR/PBCOps.h"
#include "QRef/IR/QRefDialect.h"
#include "QRef/IR/QRefInterfaces.h"
#include "QRef/IR/QRefOps.h"
#include "Quantum/IR/QuantumInterfaces.h"
#include "Quantum/IR/QuantumOps.h"

#include "StringConstants.h"

using namespace mlir;
using namespace llvm;

namespace catalyst {

//===----------------------------------------------------------------------===//
// Skipped operations set (mirrors Python _SKIPPED_OPS)
//===----------------------------------------------------------------------===//

static bool isSkippedOp(Operation *op) {
    return isa<quantum::ComputationalBasisOp, qref::ComputationalBasisOp, quantum::DeallocOp,
               qref::DeallocOp, quantum::DeallocQubitOp, qref::DeallocQubitOp,
               quantum::DeviceReleaseOp, quantum::ExtractOp, quantum::FinalizeOp, qref::GetOp,
               quantum::HamiltonianOp, quantum::HermitianOp, qref::HermitianOp,
               quantum::InitializeOp, quantum::InsertOp, quantum::NamedObsOp, qref::NamedObsOp,
               quantum::NumQubitsOp, quantum::TensorOp, quantum::YieldOp, pbc::YieldOp,
               ResourceSkipOpInterface>(op);
}

/// The op that allocated a register, traced back through `quantum.insert` ops and `scf.for`
/// results, or nullptr if it cannot be found.
static Operation *getRegisterAllocation(Value reg) {
    while (Operation *def = reg.getDefiningOp()) {
        if (auto insert = dyn_cast<quantum::InsertOp>(def)) {
            reg = insert.getInQreg();
        } else if (auto forOp = dyn_cast<scf::ForOp>(def)) {
            reg = forOp.getTiedLoopInit(cast<OpResult>(reg))->get();
        } else {
            return def;
        }
    }
    return nullptr;
}

/// Number of qubits released by a deallocation op, or 0 for any other op. A register whose
/// allocation cannot be found counts as not released, so the liveness stays an upper bound.
static double getReleasedQubits(Operation *op) {
    if (isa<quantum::DeallocQubitOp, qref::DeallocQubitOp>(op)) {
        return 1;
    }
    Value reg;
    if (auto dealloc = dyn_cast<quantum::DeallocOp>(op)) {
        reg = dealloc.getQreg();
    } else if (auto dealloc = dyn_cast<qref::DeallocOp>(op)) {
        reg = dealloc.getQreg();
    } else {
        return 0;
    }
    if (auto alloc = dyn_cast_or_null<ResourceAllocQubitOpInterface>(getRegisterAllocation(reg))) {
        return alloc.getResourceNumAllocQubits();
    }
    return 0;
}

static void addLiveQubits(ResourceResult &result, double numQubits) {
    result.liveQubits += numQubits;
    result.peakQubits = std::max(result.peakQubits, result.liveQubits);
}

static void recordLiveQubitsAtCall(ResourceResult &result, StringRef callee, double liveQubits) {
    double &live = result.liveQubitsAtCall[callee];
    live = std::max(live, liveQubits);
}

/// Fold the qubit liveness of alternative branches, each analyzed from an empty result, into
/// `result` at its current point, and clear it from the branches so that merging them into
/// `result` afterwards does not count it again.
static void foldBranchLiveness(ResourceResult &result, ArrayRef<ResourceResult *> branches) {
    double base = result.liveQubits;
    std::optional<double> net;
    for (ResourceResult *branch : branches) {
        result.peakQubits = std::max(result.peakQubits, base + branch->peakQubits);
        for (const auto &entry : branch->liveQubitsAtCall) {
            double &live = result.liveQubitsAtCall[entry.getKey()];
            live = std::max(live, base + entry.getValue());
        }
        net = std::max(net.value_or(branch->liveQubits), branch->liveQubits);
        branch->liveQubits = 0;
        branch->peakQubits = 0;
        branch->liveQubitsAtCall.clear();
    }
    result.liveQubits = base + net.value_or(0);
}

/// Check if the operation belongs to one of the tracked quantum dialects.
static bool isCustomDialectOp(Operation *op) {
    mlir::Dialect *dialect = op->getDialect();
    if (!dialect) {
        return false;
    }
    return isa<quantum::QuantumDialect, pbc::PBCDialect, mbqc::MBQCDialect, qref::QRefDialect>(
        dialect);
}

/// Compose nested adjoint/ctrl contexts: outer XOR inner adjoint, add ctrl counts.
static std::pair<bool, unsigned> composeModifiers(std::pair<bool, unsigned> outer,
                                                  std::pair<bool, unsigned> inner) {
    return {outer.first ^ inner.first, outer.second + inner.second};
}

/// Accumulate enclosing ctrl work-wire context. Borrowed takes precedence over zeroed.
static std::pair<unsigned, bool> composeWorkWires(unsigned numWorkWires, bool isBorrowed,
                                                  unsigned addWorkWires, StringRef workWireType) {
    if (addWorkWires == 0) {
        return {numWorkWires, isBorrowed};
    }

    return {numWorkWires + addWorkWires,
            isBorrowed || workWireType == CTRL_WORK_WIRE_TYPE_BORROWED};
}

/// Op-level `ctrl_work_wires` count and type from a decomposable gate.
static std::pair<unsigned, StringRef> getOpCtrlWorkWires(quantum::DecomposableOp gate) {
    unsigned numWorkWires = 0;
    for (const auto &[name, len] : gate.getWireLens()) {
        if (name == CTRL_WORK_WIRES) {
            numWorkWires = len;
            break;
        }
    }
    if (numWorkWires == 0) {
        return {0, CTRL_WORK_WIRE_TYPE_ZEROED};
    }
    if (auto typeAttr =
            dyn_cast_or_null<StringAttr>(gate.getStaticData().get(CTRL_WORK_WIRE_TYPE))) {
        return {numWorkWires, typeAttr.getValue()};
    }
    return {numWorkWires, CTRL_WORK_WIRE_TYPE_BORROWED};
}

/// Returns the function in a caller-before callee order so that
/// when callees are analyzed, information on the modifiers on their callsites
/// is available.
static SmallVector<func::FuncOp>
orderFuncsByCallGraph(ModuleOp moduleOp, llvm::StringMap<unsigned> &recursiveFunctionGroups) {
    const CallGraph callGraph(moduleOp);
    unsigned recursiveGroup = 0;

    // Flatten SCCs bottom-up (callee SCCs first), then reverse for caller-before-callee.
    // Order within a cyclic SCC is arbitrary either way.
    SmallVector<func::FuncOp> ordered;
    for (auto sccIt = llvm::scc_begin(&callGraph); !sccIt.isAtEnd(); ++sccIt) {
        SmallVector<func::FuncOp> sccFuncs;
        bool hasSelfRecursiveCall = false;

        for (CallGraphNode *node : *sccIt) {
            if (node->isExternal()) {
                continue;
            }

            auto funcOp = dyn_cast<func::FuncOp>(node->getCallableRegion()->getParentOp());
            if (!funcOp || funcOp.isDeclaration()) {
                continue;
            }
            sccFuncs.push_back(funcOp);

            for (const CallGraphNode::Edge &edge : *node) {
                if (edge.isCall() && edge.getTarget() == node) {
                    hasSelfRecursiveCall = true;
                    break;
                }
            }
        }

        if (sccFuncs.empty()) {
            continue;
        }

        // Size > 1 ⇒ mutual recursion; size 1 with a self-call ⇒ direct recursion.
        if (sccFuncs.size() > 1 || hasSelfRecursiveCall) {
            for (auto funcOp : sccFuncs) {
                recursiveFunctionGroups[funcOp.getName()] = recursiveGroup;
            }
            ++recursiveGroup;
            sccFuncs.front().emitWarning()
                << "ResourceAnalysis encountered recursive call to '" << sccFuncs.front().getName()
                << "'. Recursive calls are not flattened, so resource counts may be incomplete.";
        }
        ordered.append(sccFuncs.begin(), sccFuncs.end());
    }

    std::reverse(ordered.begin(), ordered.end());
    return ordered;
}

//===----------------------------------------------------------------------===//
// ResourceAnalysis implementation
//===----------------------------------------------------------------------===//

ResourceResult ResourceAnalysis::makeEmptyResult() const {
    ResourceResult result;
    result.extensions.reserve(extensionAnalyses.size());
    for (const auto &analysis : extensionAnalyses) {
        result.extensions.push_back(analysis->makeEmpty());
    }
    return result;
}

ResourceAnalysis::ResourceAnalysis(ModuleOp moduleOp,
                                   ArrayRef<ExtensionProvider> extensionProviders,
                                   bool collectDetailedOperations)
    : collectDetailedOperations(collectDetailedOperations),
      analysisManager(moduleOp, /*passInstrumentor=*/nullptr) {
    extensionAnalyses.reserve(extensionProviders.size());
    for (const auto &provider : extensionProviders) {
        auto extension = provider();
        extension->initialize(analysisManager);
        extensionAnalyses.push_back(std::move(extension));
    }

    LLVM_DEBUG(dbgs() << "ResourceAnalysis: analyzing operation " << moduleOp->getName() << "\n");

    // Declaration-only functions (e.g. runtime library functions) have no resources of
    // their own, but get an empty entry so that calls to them can be resolved.
    moduleOp.walk([&](func::FuncOp funcOp) {
        if (funcOp.isDeclaration()) {
            funcResults.try_emplace(funcOp.getName(), makeEmptyResult());
        }
    });

    SmallVector<func::FuncOp> definedFuncOps =
        orderFuncsByCallGraph(moduleOp, recursiveFunctionGroups);

    // Reserve every user function with an empty result
    // Add the original context so resource counts are always done for original function
    for (auto funcOp : definedFuncOps) {
        ResourceResult &result = funcResults[funcOp.getName()];
        result = makeEmptyResult();
        result.modifierContexts[{false, 0}] = funcOp.getName().str();
    }

    // An entry function is tagged with `llvm.emit_c_interface`.
    StringRef entryFunc;
    for (auto funcOp : definedFuncOps) {
        if (funcOp->hasAttr("llvm.emit_c_interface")) {
            entryFunc = funcOp.getName();
            break;
        }
    }

    // Inside a quantum kernel (nested module), the entry function is tagged with
    // `quantum.kernel_entry_point`.
    if (entryFunc.empty()) {
        for (auto funcOp : definedFuncOps) {
            if (funcOp->hasAttr("quantum.kernel_entry_point")) {
                entryFunc = funcOp.getName();
                break;
            }
        }
    }

    // Fallback: use the first public definition as entry function, since passes may insert
    // private helpers (e.g. gridsynth decomposition functions) at the start of the module.
    if (entryFunc.empty()) {
        for (auto funcOp : definedFuncOps) {
            if (!funcOp.isPrivate()) {
                entryFunc = funcOp.getName();
                break;
            }
        }
    }

    entryFuncName = entryFunc.str();

    for (auto funcOp : definedFuncOps) {
        ResourceResult &result = funcResults[funcOp.getName()];
        result.isQnode = funcOp->hasAttrOfType<UnitAttr>("quantum.node");

        // Modifier contexts for this function were registered by earlier callers.
        for (const auto &[ctx, modCtxName] : result.modifierContexts) {
            for (auto &region : funcOp->getRegions()) {
                analyzeRegion(region, funcResults[modCtxName], ctx.first, ctx.second);
            }
        }

        if (funcOp.getName() == entryFunc) {
            for (auto argType : funcOp.getArgumentTypes()) {
                if (isa<quantum::QubitType, qref::QubitType>(argType)) {
                    result.numArgQubits += 1;
                }
                if (auto qregType = dyn_cast<qref::QuregType>(argType)) {
                    if (qregType.isStatic()) {
                        result.numArgQubits += qregType.getSize().getInt();
                    }
                }
            }
        }
    }
}

ResourceAnalysis::ResourceAnalysis(func::FuncOp funcOp,
                                   ArrayRef<ExtensionProvider> extensionProviders,
                                   bool collectDetailedOperations)
    : collectDetailedOperations(collectDetailedOperations),
      analysisManager(funcOp, /*passInstrumentor=*/nullptr) {
    extensionAnalyses.reserve(extensionProviders.size());
    for (const auto &provider : extensionProviders) {
        auto extension = provider();
        extension->initialize(analysisManager);
        extensionAnalyses.push_back(std::move(extension));
    }

    ResourceResult &result = funcResults[funcOp.getName()];
    result = makeEmptyResult();
    result.modifierContexts[{false, 0}] = funcOp.getName().str();
    result.isQnode = funcOp->hasAttrOfType<UnitAttr>("quantum.node");

    // Single-function analysis has no module call graph, but must still stop
    // self-recursive modifier contexts from growing without bound.
    funcOp.walk([&](func::CallOp callOp) {
        if (callOp.getCallee() == funcOp.getName()) {
            recursiveFunctionGroups.try_emplace(funcOp.getName(), 0);
        }
    });
    if (!recursiveFunctionGroups.empty()) {
        funcOp.emitWarning()
            << "ResourceAnalysis encountered recursive call to '" << funcOp.getName()
            << "'. Recursive calls are not flattened, so resource counts may be incomplete.";
    }

    // TODO: Additional handling for entrypoint functions

    for (const auto &[ctx, modCtxName] : result.modifierContexts) {
        for (auto &region : funcOp->getRegions()) {
            analyzeRegion(region, funcResults[modCtxName], ctx.first, ctx.second);
        }
    }
}

std::string ResourceAnalysis::makeUniqueSyntheticName(StringRef prefix, int64_t &counter) {
    // Bump `counter` until the resulting name does not collide with an
    // existing entry. This protects against user functions named e.g.
    // `for_loop_3` shadowing or being shadowed by a lifted body.
    std::string candidate;
    do {
        candidate = prefix.str() + std::to_string(++counter);
    } while (funcResults.contains(candidate));

    return candidate;
}

std::string ResourceAnalysis::modifierContextFuncName(StringRef funcName, bool isAdjoint,
                                                      unsigned numControlQubits) {
    if (!isAdjoint && numControlQubits == 0) {
        return funcName.str();
    }

    std::string name;
    if (numControlQubits > 0) {
        name += std::to_string(numControlQubits);
        name += "C_";
    }
    if (isAdjoint) {
        name += "A_";
    }
    name += funcName;
    return name;
}

void ResourceAnalysis::recordLoopBody(Operation *loopOp, ResourceResult bodyResult,
                                      std::optional<double> tripCount, StringRef prefix,
                                      int64_t &counter, int64_t &dynCounter,
                                      ResourceResult &result) {
    if (tripCount) {
        std::string name = makeUniqueSyntheticName(prefix, counter);
        // Qubits a body leaves allocated stay live in the later iterations and after the loop.
        double leaked = bodyResult.liveQubits;
        recordLiveQubitsAtCall(result, name,
                               result.liveQubits +
                                   std::max(leaked, 0.0) * std::max(*tripCount - 1, 0.0));
        addLiveQubits(result, leaked * *tripCount);
        funcResults[name] = std::move(bodyResult);
        result.functionCalls[name] = *tripCount;
        return;
    }
    std::string name = makeUniqueSyntheticName(("dyn_" + prefix).str(), dynCounter);
    recordLiveQubitsAtCall(result, name, result.liveQubits);
    funcResults[name] = std::move(bodyResult);
    result.varFunctionCalls[name] = static_cast<uint64_t>(llvm::hash_value(loopOp));
    result.hasDynLoop = true;
}

void ResourceAnalysis::analyzeForLoop(scf::ForOp forOp, ResourceResult &result, bool isAdjoint,
                                      unsigned numControlQubits, unsigned numWorkWires,
                                      bool isBorrowed) {
    ResourceResult bodyResult = makeEmptyResult();
    analyzeRegion(forOp.getBodyRegion(), bodyResult, isAdjoint, numControlQubits, numWorkWires,
                  isBorrowed);

    // Try to resolve a static trip count.
    auto tripCount = resolveForLoopTripCount(forOp);
    if (!tripCount) {
        tripCount = resolveDirectNestedForLoopAverageTripCount(forOp);
    }

    recordLoopBody(forOp.getOperation(), std::move(bodyResult), tripCount, "for_loop_",
                   forLoopCounter, dynForLoopCounter, result);
}

void ResourceAnalysis::analyzeWhileLoop(scf::WhileOp whileOp, ResourceResult &result,
                                        bool isAdjoint, unsigned numControlQubits,
                                        unsigned numWorkWires, bool isBorrowed) {
    ResourceResult bodyResult = makeEmptyResult();
    analyzeRegion(whileOp.getAfter(), bodyResult, isAdjoint, numControlQubits, numWorkWires,
                  isBorrowed);

    auto tripCount = getEstimatedIterationsHint(whileOp);
    recordLoopBody(whileOp.getOperation(), std::move(bodyResult), tripCount, "while_loop_",
                   whileLoopCounter, dynWhileLoopCounter, result);
}

void ResourceAnalysis::analyzeIfOp(scf::IfOp ifOp, ResourceResult &result, bool isAdjoint,
                                   unsigned numControlQubits, unsigned numWorkWires,
                                   bool isBorrowed) {

    ResourceResult thenResult = makeEmptyResult();
    analyzeRegion(ifOp.getThenRegion(), thenResult, isAdjoint, numControlQubits, numWorkWires,
                  isBorrowed);
    ResourceResult elseResult = makeEmptyResult();
    if (!ifOp.getElseRegion().empty()) {
        analyzeRegion(ifOp.getElseRegion(), elseResult, isAdjoint, numControlQubits, numWorkWires,
                      isBorrowed);
    }
    foldBranchLiveness(result, {&thenResult, &elseResult});

    // If a branch probability hint is present, compute the expected (average) resource counts
    // weighted by the probability, rather than the worst case.
    // `catalyst.estimated_probability` is the probability that the condition is true.
    if (auto probAttr = ifOp->getAttrOfType<FloatAttr>(EstimatedProbabilityAttrName)) {
        double pThen = probAttr.getValueAsDouble();
        double pElse = 1.0 - pThen;

        thenResult.multiplyBy(pThen);
        elseResult.multiplyBy(pElse);
        thenResult.mergeWith(elseResult, ResourceResult::MergeMethod::Sum);

        result.mergeWith(thenResult);
        return;
    }

    // No hint: fall back to worst-case (max across branches).
    result.hasBranches = true;

    if (!ifOp.getElseRegion().empty()) {
        thenResult.mergeWith(elseResult, ResourceResult::MergeMethod::Max);
    }
    result.mergeWith(thenResult);
}

void ResourceAnalysis::analyzeIndexSwitchOp(scf::IndexSwitchOp switchOp, ResourceResult &result,
                                            bool isAdjoint, unsigned numControlQubits,
                                            unsigned numWorkWires, bool isBorrowed) {

    // If branch probabilities are provided, compute the expected (average) resource counts.
    // `catalyst.estimated_probabilities` is an array of floats with one entry per case
    // (excluding the default which is computed automatically).
    auto caseRegions = switchOp.getCaseRegions();
    std::vector<ResourceResult> caseResults;
    for (auto &caseRegion : caseRegions) {
        caseResults.push_back(makeEmptyResult());
        analyzeRegion(caseRegion, caseResults.back(), isAdjoint, numControlQubits, numWorkWires,
                      isBorrowed);
    }
    ResourceResult defaultResult = makeEmptyResult();
    analyzeRegion(switchOp.getDefaultRegion(), defaultResult, isAdjoint, numControlQubits,
                  numWorkWires, isBorrowed);

    SmallVector<ResourceResult *> branches;
    for (auto &caseResult : caseResults) {
        branches.push_back(&caseResult);
    }
    branches.push_back(&defaultResult);
    foldBranchLiveness(result, branches);

    if (auto probsAttr = switchOp->getAttrOfType<ArrayAttr>(EstimatedProbabilitiesAttrName)) {
        ResourceResult expected = makeEmptyResult();
        double sumProb = 0.0;

        for (auto &&[idx, caseResult] : llvm::enumerate(caseResults)) {
            double p = cast<FloatAttr>(probsAttr[idx]).getValueAsDouble();
            sumProb += p;

            caseResult.multiplyBy(p);
            expected.mergeWith(caseResult, ResourceResult::MergeMethod::Sum);
        }

        // The verifier guarantees the entries sum to at most 1, but a clamp is safer in case
        // of floating-point error.
        double pDefault = std::min(std::max(0.0, 1.0 - sumProb), 1.0);

        defaultResult.multiplyBy(pDefault);
        expected.mergeWith(defaultResult, ResourceResult::MergeMethod::Sum);

        result.mergeWith(expected);
        return;
    }

    // No hint: fall back to worst-case (max across all cases).
    result.hasBranches = true;

    ResourceResult maxResult = makeEmptyResult();
    bool first = true;

    for (auto &caseResult : caseResults) {
        if (first) {
            maxResult = std::move(caseResult);
            first = false;
        } else {
            maxResult.mergeWith(caseResult, ResourceResult::MergeMethod::Max);
        }
    }

    // default region
    maxResult.mergeWith(defaultResult, ResourceResult::MergeMethod::Max);

    result.mergeWith(maxResult);
}

void ResourceAnalysis::analyzePBCLayer(pbc::LayerOp layerOp, ResourceResult &result, bool isAdjoint,
                                       unsigned numControlQubits, unsigned numWorkWires,
                                       bool isBorrowed) {
    for (auto &layerRegion : layerOp->getRegions()) {
        analyzeRegion(layerRegion, result, isAdjoint, numControlQubits, numWorkWires, isBorrowed);
    }
}

/**
 * @brief Analyze a region and accumulate resource counts into the given ResourceResult.
 *
 * This implementation is based on the Python implementation in `specs_collector.py`.
 *
 * @param region The MLIR region to analyze.
 * @param result The ResourceResult to accumulate counts into.
 * @param isAdjoint Whether the current region is under an adjoint (quantum.adjoint) operation.
 * @param numControlQubits The number of control qubits added by the current region.
 * @param numWorkWires The number of work wires from enclosing quantum.ctrl / qref.ctrl ops.
 * @param isBorrowed Whether any enclosing ctrl work-wire type is borrowed
 */
void ResourceAnalysis::analyzeRegion(Region &region, ResourceResult &result, bool isAdjoint,
                                     unsigned numControlQubits, unsigned numWorkWires,
                                     bool isBorrowed) {
    for (Block &block : region) {
        for (Operation &op : block) {
            bool needsCollection = true;

            llvm::TypeSwitch<Operation &, void>(op)
                .Case<quantum::AdjointOp, qref::AdjointOp>([&](auto adjOp) {
                    analyzeRegion(adjOp.getRegion(), result, !isAdjoint, numControlQubits,
                                  numWorkWires, isBorrowed);
                    needsCollection = false;
                })
                .Case<quantum::CtrlOp>([&](auto ctrlOp) {
                    auto [nextWorkWires, nextBorrowed] =
                        composeWorkWires(numWorkWires, isBorrowed, ctrlOp.getInWorkQubits().size(),
                                         ctrlOp.getWorkWireType());
                    analyzeRegion(ctrlOp.getRegion(), result, isAdjoint,
                                  numControlQubits + ctrlOp.getInCtrlQubits().size(), nextWorkWires,
                                  nextBorrowed);
                    needsCollection = false;
                })
                .Case<qref::CtrlOp>([&](auto ctrlOp) {
                    auto [nextWorkWires, nextBorrowed] =
                        composeWorkWires(numWorkWires, isBorrowed, ctrlOp.getWorkQubits().size(),
                                         ctrlOp.getWorkWireType());
                    analyzeRegion(ctrlOp.getRegion(), result, isAdjoint,
                                  numControlQubits + ctrlOp.getCtrlQubits().size(), nextWorkWires,
                                  nextBorrowed);
                    needsCollection = false;
                })
                .Case([&](mlir::scf::ForOp forLoopOp) {
                    analyzeForLoop(forLoopOp, result, isAdjoint, numControlQubits, numWorkWires,
                                   isBorrowed);
                })
                .Case([&](mlir::scf::WhileOp whileOp) {
                    analyzeWhileLoop(whileOp, result, isAdjoint, numControlQubits, numWorkWires,
                                     isBorrowed);
                })
                .Case([&](mlir::scf::IfOp ifConditionalOp) {
                    analyzeIfOp(ifConditionalOp, result, isAdjoint, numControlQubits, numWorkWires,
                                isBorrowed);
                })
                .Case([&](mlir::scf::IndexSwitchOp switchOp) {
                    analyzeIndexSwitchOp(switchOp, result, isAdjoint, numControlQubits,
                                         numWorkWires, isBorrowed);
                })
                .Case([&](pbc::LayerOp regionLayerOp) {
                    analyzePBCLayer(regionLayerOp, result, isAdjoint, numControlQubits,
                                    numWorkWires, isBorrowed);
                })
                .Default([&](Operation &op) {
                    // other operations - do nothing
                });

            if (needsCollection) {
                std::optional<OpKey> key =
                    collectOperation(&op, result, isAdjoint, numControlQubits);
                if (collectDetailedOperations) {
                    result.collectDetailedOperations = true;
                    collectDetailedOperation(&op, result, key, isAdjoint, numControlQubits,
                                             numWorkWires, isBorrowed);
                }
            }
        }
    }

    assert(result.extensions.size() == extensionAnalyses.size() &&
           "extension data/collector size mismatch");
    for (size_t i = 0, e = extensionAnalyses.size(); i < e; ++i) {
        extensionAnalyses[i]->analyze(region, *result.extensions[i], isAdjoint);
    }
}

/**
 * @brief Collect a single operation into the ResourceResult.
 *
 * This categorizes the operation into gates, measurements, classical instructions,
 * or function calls, and updates the corresponding counts in the ResourceResult.
 *
 * @param op The operation to collect.
 * @param result The ResourceResult to update with the operation's resource usage.
 * @param isAdjoint Whether the current region is under an adjoint (quantum.adjoint) operation.
 * @param numControlQubits The number of control qubits added by the current region.
 * @param numWorkWires The number of work wires from enclosing ctrl regions.
 * @return The key under which the operation is counted in `operations`, if it is.
 */
std::optional<OpKey> ResourceAnalysis::collectOperation(Operation *op, ResourceResult &result,
                                                        bool isAdjoint, unsigned numControlQubits,
                                                        unsigned numWorkWires) {
    // Collect extensions for the operation
    assert(result.extensions.size() == extensionAnalyses.size() &&
           "extension data/collector size mismatch");
    for (size_t i = 0, e = extensionAnalyses.size(); i < e; ++i) {
        extensionAnalyses[i]->collect(op, *result.extensions[i], isAdjoint);
    }

    result.liveQubits -= getReleasedQubits(op);

    // Skipped ops
    if (isSkippedOp(op)) {
        return std::nullopt;
    }

    // Metadata: device init
    if (auto deviceOp = dyn_cast<quantum::DeviceInitOp>(op)) {
        result.deviceName = deviceOp.getDeviceName().str();
        result.autoQubitManagement = deviceOp.getAutoQubitManagement();
        return std::nullopt;
    }

    // Quantum operations
    if (auto inst = dyn_cast<ResourceQuantumOpInterface>(op)) {
        std::string name = inst.getResourceName().str();
        if (isAdjoint ^ inst.getResourceAdjointFlag()) {
            name = "Adjoint(" + name + ")";
        }
        uint64_t nCtrlQubits = inst.getResourceNumCtrlQubits() + numControlQubits;

        if (nCtrlQubits > 0) {
            name = std::to_string(nCtrlQubits) + "C(" + name + ")";
        }

        uint64_t nParams = inst.getResourceNumParams();
        uint64_t nQubits = inst.getResourceNumQubits() + nCtrlQubits + numWorkWires;
        result.operations[name][{nQubits, nParams}] += 1;
        if (collectDetailedOperations && !isa<quantum::DecomposableOp>(op)) {
            result.nonDecomposableOperations[name][{nQubits, nParams}] += 1;
        }

        // Ops may also allocate (e.g. mbqc.graph_state_prep, pbc.prepare, pbc.fabricate).
        if (auto alloc = dyn_cast<ResourceAllocQubitOpInterface>(op)) {
            result.numAllocQubits += alloc.getResourceNumAllocQubits();
            addLiveQubits(result, alloc.getResourceNumAllocQubits());
        }
        return OpKey{name, static_cast<int>(nQubits), static_cast<int>(nParams)};
    }

    // Measurements
    if (auto inst = dyn_cast<ResourceMeasurementOpInterface>(op)) {
        result.measurements[inst.getResourceMeasurementName()] += 1;
        return std::nullopt;
    }

    // Qubit allocations
    if (auto inst = dyn_cast<ResourceAllocQubitOpInterface>(op)) {
        result.numAllocQubits += inst.getResourceNumAllocQubits();
        addLiveQubits(result, inst.getResourceNumAllocQubits());
        return std::nullopt;
    }

    // Function calls
    if (auto callOp = dyn_cast<func::CallOp>(op)) {
        std::string modCtxName = callOp.getCallee().str();

        // Calls within a recursive component remain visible in the counts, but
        // neither propagate modifiers nor expand callee resources. In particular,
        // a controlled self-call must not create 1C_foo, 2C_foo, ... indefinitely.
        if (auto caller = callOp->getParentOfType<func::FuncOp>()) {
            auto callerGroup = recursiveFunctionGroups.find(caller.getName());
            auto calleeGroup = recursiveFunctionGroups.find(callOp.getCallee());
            if (callerGroup != recursiveFunctionGroups.end() &&
                calleeGroup != recursiveFunctionGroups.end() &&
                callerGroup->second == calleeGroup->second) {
                recordLiveQubitsAtCall(result, modCtxName, result.liveQubits);
                result.functionCalls[modCtxName] += 1;
                result.unexpandedFunctionCalls.insert(modCtxName);
                return std::nullopt;
            }
        }

        // No modifiers: just count the function call
        if (!isAdjoint && numControlQubits == 0) {
            recordLiveQubitsAtCall(result, modCtxName, result.liveQubits);
            result.functionCalls[modCtxName] += 1;
            return std::nullopt;
        }

        // With modifiers: count the function call under the modifier context name, and register the
        // modifier context
        if (auto calleeIt = funcResults.find(callOp.getCallee()); calleeIt != funcResults.end()) {
            ResourceResult &calleeResult = calleeIt->second;
            auto ctx = std::pair{isAdjoint, numControlQubits};

            if (auto it = calleeResult.modifierContexts.find(ctx);
                it != calleeResult.modifierContexts.end()) { // modifier context already exists
                modCtxName = it->second;
            } else { // modifier context does not exist, create a new one
                std::string baseName =
                    modifierContextFuncName(callOp.getCallee(), isAdjoint, numControlQubits);
                if (!funcResults.contains(baseName)) { // No need to uniquify the name
                    modCtxName = baseName;
                } else { // Need to uniquify the name
                    modCtxName = makeUniqueSyntheticName(baseName, modifierContextCounter);
                }

                calleeResult.modifierContexts.try_emplace(ctx, modCtxName);
                funcResults.try_emplace(modCtxName, makeEmptyResult());
            }

            recordLiveQubitsAtCall(result, modCtxName, result.liveQubits);
            result.functionCalls[modCtxName] += 1;
        }

        return std::nullopt;
    }

    // Other ops from custom dialects: emit a warning so users are aware
    if (isCustomDialectOp(op)) {
        op->emitWarning() << "ResourceAnalysis encountered an unknown operation '" << op->getName()
                          << "' from a tracked dialect. Some resource data may be missing.";
        return std::nullopt;
    }

    result.classicalInstructions[op->getName().getStringRef()] += 1;
    return std::nullopt;
}

void ResourceAnalysis::collectDetailedOperation(Operation *op, ResourceResult &result,
                                                const std::optional<OpKey> &key, bool isAdjoint,
                                                unsigned numControlQubits, unsigned numWorkWires,
                                                bool isBorrowed) const {
    if (auto inst = dyn_cast<quantum::DecomposableOp>(op)) {
        unsigned opCtrl = 0;
        if (auto gate = dyn_cast<quantum::QuantumGate>(op)) {
            opCtrl = gate.getCtrlQubitOperands().size();
        }

        // Combine region modifier context with the operation's own modifiers.
        auto [adj, nCtrl] =
            composeModifiers({isAdjoint, numControlQubits}, {op->hasAttr("adjoint"), opCtrl});

        // Get the operation's own work wires and type (If any).
        auto [opWorkWires, opWorkType] = getOpCtrlWorkWires(inst);

        // Combine the operation's own work wires and type with the enclosing region's work wires
        // and type.
        auto [finalWorkWires, finalBorrowed] =
            composeWorkWires(numWorkWires, isBorrowed, opWorkWires, opWorkType);

        // getGraphOpIdExplicitModifiers applies Adjoint/Ctrl/WorkWire modifiers to the operation's
        // base GOID.
        std::string opID =
            inst.getGraphOpIdExplicitModifiers(adj, nCtrl, finalWorkWires, finalBorrowed);
        result.detailedOperations[opID] += 1;
        result.observedGraphOpIds.insert(opID);
        if (key) {
            result.graphOpKeys.try_emplace(opID, *key);
        }
        return;
    }

    if (auto inst = dyn_cast<ResourceQuantumOpInterface>(op)) {
        std::string opID = inst.getResourceDetailedName().str();
        result.detailedOperations[opID] += 1;
        return;
    }
}

static void accumulateScaled(ResourceResult::OperationCounts &dest,
                             const ResourceResult::OperationCounts &source, double count) {
    for (const auto &opEntry : source) {
        auto &innerDst = dest[opEntry.getKey()];
        for (const auto &sizeEntry : opEntry.getValue()) {
            innerDst[sizeEntry.first] += sizeEntry.second * count;
        }
    }
}

/**
 * @brief Merge `source`'s quantum content, classical content, and transitive
 * call counts into `dest`, scaled by `count`. Used to fold callee/loop-body
 * contributions into a flattened view.
 *
 * @param dest The ResourceResult to accumulate counts into (modified).
 * @param source The ResourceResult to merge into `dest` (unmodified).
 * @param count A scalar to multiply the `source`'s counts by (defaults to 1).
 */
static void accumulateScaled(ResourceResult &dest, const ResourceResult &source,
                             double count = 1.0) {
    accumulateScaled(dest.operations, source.operations, count);
    accumulateScaled(dest.nonDecomposableOperations, source.nonDecomposableOperations, count);
    for (const auto &opEntry : source.detailedOperations) {
        dest.detailedOperations[opEntry.getKey()] += opEntry.getValue() * count;
    }
    for (const auto &opId : source.observedGraphOpIds) {
        dest.observedGraphOpIds.insert(opId.getKey());
    }
    for (const auto &entry : source.graphOpKeys) {
        dest.graphOpKeys.try_emplace(entry.getKey(), entry.getValue());
    }
    for (const auto &m : source.measurements) {
        dest.measurements[m.getKey()] += m.getValue() * count;
    }
    for (const auto &ci : source.classicalInstructions) {
        dest.classicalInstructions[ci.getKey()] += ci.getValue() * count;
    }
    for (const auto &fc : source.functionCalls) {
        dest.functionCalls[fc.getKey()] += fc.getValue() * count;
    }
    for (const auto &fc : source.varFunctionCalls) {
        dest.varFunctionCalls[fc.getKey()] = fc.getValue();
    }
    dest.numAllocQubits += source.numAllocQubits * count;
    dest.hasBranches = dest.hasBranches || source.hasBranches;
    dest.hasDynLoop = dest.hasDynLoop || source.hasDynLoop;
    dest.collectDetailedOperations =
        dest.collectDetailedOperations || source.collectDetailedOperations;
}

/**
 * @brief Recursively flatten `funcName`'s resources through the call graph.
 *
 * Per one invocation of `funcName`, quantum content (operations,
 * measurements, qubit counts) is accumulated from this function and each
 * callee (including `for_loop_<N>` bodies), scaled by its call count.
 * `functionCalls` is also flattened: each entry holds the total number of
 * times that function is invoked during one run of `funcName`, including
 * indirect calls. Summing the values gives the total dynamic invocation
 * count.
 *
 * @param funcName Function whose flattened view to compute.
 * @return Pointer to the cached flattened result, or nullptr if `funcName`
 *         is external or unknown.
 */
const ResourceResult *ResourceAnalysis::getFlattenedResource(StringRef funcName) const {
    if (auto it = flattenedCache.find(funcName); it != flattenedCache.end()) {
        return &it->second;
    }

    auto srcIt = funcResults.find(funcName);
    if (srcIt == funcResults.end()) {
        return nullptr; // external / unknown function
    }
    const ResourceResult &r = srcIt->second;

    // Cache this name early so circular calls see one shared partial result
    // and don't recurse forever.
    ResourceResult &flat = flattenedCache[funcName];

    // Self-contributions (no scaling).
    accumulateScaled(flat, r);
    flat.numArgQubits = r.numArgQubits; // own arg qubits only
    flat.deviceName = r.deviceName;
    flat.isQnode = r.isQnode;

    // Pull in each direct callee's flattened counts, × how often we call it.
    for (const auto &fc : r.functionCalls) {
        if (r.unexpandedFunctionCalls.contains(fc.getKey())) {
            continue;
        }
        const ResourceResult *child = getFlattenedResource(fc.getKey());
        if (!child || child == &flat) {
            continue;
        }
        accumulateScaled(flat, *child, fc.getValue());
    }
    // Dynamic-trip loops are only linked via `varFunctionCalls` (id, not count).
    // They should be counted as observed GraphOpIds.
    for (const auto &fc : r.varFunctionCalls) {
        const ResourceResult *child = getFlattenedResource(fc.getKey());
        if (!child || child == &flat) {
            continue;
        }
        for (const auto &opId : child->observedGraphOpIds) {
            flat.observedGraphOpIds.insert(opId.getKey());
        }
        for (const auto &entry : child->graphOpKeys) {
            flat.graphOpKeys.try_emplace(entry.getKey(), entry.getValue());
        }
    }
    return &flat;
}

} // namespace catalyst
