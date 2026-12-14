// Copyright 2025 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "PBC/Utils/PBCLayer.h"

#include <algorithm>
#include <bit>
#include <cstdint>

#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "Catalyst/Utils/SCFUtils.h"
#include "PBC/IR/PBCOpInterfaces.h"
#include "PBC/IR/PBCOps.h"
#include "PBC/Utils/PauliStringWrapper.h"
#include "Quantum/IR/QuantumOps.h" // for quantum.extract op

using namespace mlir;

namespace catalyst {
namespace pbc {

FailureOr<int64_t> PBCLayerContext::ifWorstCaseDepth(scf::IfOp ifOp) {
    FailureOr<int64_t> thenDepth =
        worstCaseDepthOfBlock(&ifOp.getThenRegion().front(), /*liftForLoops=*/false);
    if (failed(thenDepth)) {
        return failure();
    }

    int64_t elseDepth = 0;
    if (!ifOp.getElseRegion().empty()) {
        FailureOr<int64_t> elseD =
            worstCaseDepthOfBlock(&ifOp.getElseRegion().front(), /*liftForLoops=*/false);
        if (failed(elseD)) {
            return failure();
        }
        elseDepth = *elseD;
    }
    return std::max(*thenDepth, elseDepth);
}

FailureOr<int64_t> PBCLayerContext::switchWorstCaseDepth(scf::IndexSwitchOp switchOp) {
    FailureOr<int64_t> defaultDepth =
        worstCaseDepthOfBlock(&switchOp.getDefaultBlock(), /*liftForLoops=*/false);
    if (failed(defaultDepth)) {
        return failure();
    }

    int64_t maxDepth = *defaultDepth;

    for (unsigned i = 0, n = switchOp.getNumCases(); i < n; ++i) {
        FailureOr<int64_t> caseDepth =
            worstCaseDepthOfBlock(&switchOp.getCaseBlock(i), /*liftForLoops=*/false);
        if (failed(caseDepth)) {
            return failure();
        }
        maxDepth = std::max(maxDepth, *caseDepth);
    }
    return maxDepth;
}

FailureOr<int64_t> PBCLayerContext::forWorstCaseDepth(scf::ForOp forOp) {
    // Same trip-count rules as resource counting (`catalyst.estimated_iterations`, static bounds…).
    std::optional<double> tripCount = resolveForLoopTripCount(forOp);

    if (!tripCount) {
        if (skipDynamic_) {
            return 0;
        }
        return forOp.emitOpError(
            "worst-case depth is not available when there are dynamically sized for loops");
    }

    FailureOr<int64_t> bodyDepth = worstCaseDepthOfBlock(forOp.getBody(), /*liftForLoops=*/false);
    if (failed(bodyDepth)) {
        return failure();
    }
    return *bodyDepth;
}

FailureOr<int64_t> PBCLayerContext::computeBlockWorstCaseDepth(Block *block,
                                                               bool onlyOnDisjointQubit,
                                                               bool skipDynamic,
                                                               bool liftForLoops) {
    // These flags are invariant across the whole traversal, so stash them once instead of
    // threading them through every recursion level; the worker reads them from member state.
    onlyOnDisjointQubit_ = onlyOnDisjointQubit;
    skipDynamic_ = skipDynamic;
    return worstCaseDepthOfBlock(block, liftForLoops);
}

FailureOr<int64_t> PBCLayerContext::worstCaseDepthOfBlock(Block *block, bool liftForLoops) {
    int64_t depth = 0;
    PBCLayer layer(this);

    auto flushLayer = [&]() {
        if (!layer.empty()) {
            depth += 1;
            layer = PBCLayer(this);
        }
    };

    for (Operation &op : *block) {
        if (isa<scf::WhileOp>(&op)) {
            flushLayer();
            continue;
        }
        if (auto ifOp = dyn_cast<scf::IfOp>(&op)) {
            flushLayer();
            FailureOr<int64_t> branchDepth = ifWorstCaseDepth(ifOp);
            if (failed(branchDepth)) {
                return failure();
            }
            depth += *branchDepth;
            continue;
        }

        if (auto switchOp = dyn_cast<scf::IndexSwitchOp>(&op)) {
            flushLayer();
            FailureOr<int64_t> branchDepth = switchWorstCaseDepth(switchOp);
            if (failed(branchDepth)) {
                return failure();
            }
            depth += *branchDepth;
            continue;
        }

        if (auto forOp = dyn_cast<scf::ForOp>(&op)) {
            flushLayer();
            if (liftForLoops) {
                continue;
            }
            FailureOr<int64_t> loopDepth = forWorstCaseDepth(forOp);
            if (failed(loopDepth)) {
                return failure();
            }
            depth += *loopDepth;
            continue;
        }

        if (auto pbcOp = dyn_cast<PBCOpInterface>(&op)) {
            if (!layer.insert(pbcOp, onlyOnDisjointQubit_)) {
                flushLayer();
                bool inserted = layer.insert(pbcOp, onlyOnDisjointQubit_);
                assert(inserted && "PBCLayer::insert must accept any op into an empty layer");
            }
            continue;
        }

        // PPM variants without PBCOpInterface still contribute one layer each.
        if (isa<SelectPPMeasurementOp>(&op)) {
            flushLayer();
            depth += 1;
            continue;
        }

        // plain ops
        if (op.getNumRegions() == 0) {
            continue;
        }

        // multi-region ops
        if (op.getNumRegions() != 1) {
            return op.emitOpError(
                "worst-case depth cannot analyze operations with multiple regions");
        }

        // Recurse into the op's single-block region body (e.g. quantum.adjoint)
        Region &region = op.getRegion(0);
        if (region.empty()) {
            continue;
        }
        if (!region.hasOneBlock()) {
            return op.emitOpError("worst-case depth cannot analyze regions with multiple blocks");
        }

        flushLayer();
        FailureOr<int64_t> innerDepth =
            worstCaseDepthOfBlock(&region.front(), /*liftForLoops=*/false);
        if (failed(innerDepth)) {
            return failure();
        }

        depth += *innerDepth;
    }

    flushLayer();
    return depth;
}

PBCDepths PBCLayerContext::computePBCDepth(Block *block) {
    // Try to calculate the depth with static first, then fallback to skip-dynamic.
    auto d0 = computeBlockWorstCaseDepth(block, /*onlyOnDisjointQubit=*/false,
                                         /*skipDynamic=*/false, /*liftForLoops=*/true);
    if (failed(d0)) {
        auto p0 = computeBlockWorstCaseDepth(block, /*onlyOnDisjointQubit=*/false,
                                             /*skipDynamic=*/true, /*liftForLoops=*/true);
        if (failed(p0) || *p0 == 0) {
            return std::nullopt;
        }
        auto p1 = computeBlockWorstCaseDepth(block, /*onlyOnDisjointQubit=*/true,
                                             /*skipDynamic=*/true, /*liftForLoops=*/true);
        if (failed(p1) || *p1 == 0) {
            return std::nullopt;
        }
        return {{*p0, *p1}};
    }
    if (*d0 == 0) {
        return std::nullopt;
    }
    auto d1 = computeBlockWorstCaseDepth(block, /*onlyOnDisjointQubit=*/true,
                                         /*skipDynamic=*/false, /*liftForLoops=*/true);
    if (failed(d1) || *d1 == 0) {
        return std::nullopt;
    }
    return {{*d0, *d1}};
}

// Partition PBC ops into layer groups using commutation/disjoint-qubit rules.
// Only op membership is recorded; operand/result bookkeeping is deferred until
// construction so that SSA values reflect any layers already materialized in IR.
llvm::SmallVector<std::vector<PBCOpInterface>>
PBCLayerContext::groupLayers(mlir::Operation *root, bool onlyOnDisjointQubit) {
    bool hasExistingLayers = false;
    root->walk([&](LayerOp) {
        hasExistingLayers = true;
        return WalkResult::interrupt();
    });
    assert(!hasExistingLayers &&
           "groupLayers expects flat PBC ops; pbc.layer must not exist in IR yet");

    llvm::SmallVector<std::vector<PBCOpInterface>> groups;
    PBCLayer layer(this);
    root->walk([&](Operation *operation) {
        // A relabel may consume results from the current layer. Moving that layer past the
        // relabel would violate dominance, even if the next PBC op acts on unrelated qubits.
        if (auto swap = dyn_cast<quantum::CustomOp>(operation); swap && swap.isWirePermutation()) {
            if (!layer.empty()) {
                groups.emplace_back(layer.getOps());
                layer = PBCLayer(this);
            }
            return WalkResult::skip();
        }
        auto op = dyn_cast<PBCOpInterface>(operation);
        if (!op) {
            return WalkResult::advance();
        }
        if (layer.insert(op, onlyOnDisjointQubit)) {
            return WalkResult::skip();
        }

        groups.emplace_back(layer.getOps());
        layer = PBCLayer(this);
        layer.insert(op, onlyOnDisjointQubit);

        return WalkResult::advance();
    });

    if (!layer.empty()) {
        groups.emplace_back(layer.getOps());
    }
    return groups;
}

PBCLayer::PackedPauli PBCLayer::packPauli(PBCOpInterface op,
                                          llvm::ArrayRef<Value> entryQubits) const {
    assert(entryQubits.size() == op.getPauliProduct().size() &&
           "Pauli product must have one entry per qubit");

    const size_t numWords = (commutationQubits.size() + 63) / 64;
    PackedPauli packed{std::vector<uint64_t>(numWords), std::vector<uint64_t>(numWords)};

    for (auto [qubit, pauliAttr] : llvm::zip(entryQubits, op.getPauliProduct())) {
        auto qubitIt = commutationQubitIndices.find(qubit);
        if (qubitIt == commutationQubitIndices.end()) {
            // Existing basis rows act as identity on qubits not in the layer yet.
            continue;
        }

        const size_t qubitIndex = qubitIt->second;
        const uint64_t mask = uint64_t{1} << (qubitIndex % 64);
        StringRef pauli = cast<StringAttr>(pauliAttr).getValue();
        if (pauli == "X" || pauli == "Y") {
            packed.x[qubitIndex / 64] |= mask;
        }
        if (pauli == "Z" || pauli == "Y") {
            packed.z[qubitIndex / 64] |= mask;
        }
    }
    return packed;
}

bool PBCLayer::commutesWithBasis(const PackedPauli &candidate) const {
    return llvm::all_of(commutationBasis, [&](const PackedPauli &basisRow) {
        unsigned parity = 0;
        for (size_t word = 0; word < candidate.x.size(); ++word) {
            uint64_t localAnticommutations =
                (candidate.x[word] & basisRow.z[word]) ^ (candidate.z[word] & basisRow.x[word]);
            parity ^= std::popcount(localAnticommutations) & 1U;
        }
        return parity == 0;
    });
}

void PBCLayer::insertIntoCommutationBasis(PackedPauli candidate) {
    auto xorWithRow = [&](size_t rowIndex) {
        const PackedPauli &basisRow = commutationBasis[rowIndex];
        for (size_t word = 0; word < candidate.x.size(); ++word) {
            candidate.x[word] ^= basisRow.x[word];
            candidate.z[word] ^= basisRow.z[word];
        }
    };

    for (size_t qubit = 0; qubit < commutationQubits.size(); ++qubit) {
        if (((candidate.x[qubit / 64] >> (qubit % 64)) & 1U) == 0) {
            continue;
        }
        if (xPivotRows[qubit] >= 0) {
            xorWithRow(static_cast<size_t>(xPivotRows[qubit]));
            continue;
        }
        xPivotRows[qubit] = static_cast<int64_t>(commutationBasis.size());
        commutationBasis.push_back(std::move(candidate));
        return;
    }

    for (size_t qubit = 0; qubit < commutationQubits.size(); ++qubit) {
        if (((candidate.z[qubit / 64] >> (qubit % 64)) & 1U) == 0) {
            continue;
        }
        if (zPivotRows[qubit] >= 0) {
            xorWithRow(static_cast<size_t>(zPivotRows[qubit]));
            continue;
        }
        zPivotRows[qubit] = static_cast<int64_t>(commutationBasis.size());
        commutationBasis.push_back(std::move(candidate));
        return;
    }
}

void PBCLayer::addToCommutationBasis(PBCOpInterface op, llvm::ArrayRef<Value> entryQubits) {
    const size_t oldNumWords = (commutationQubits.size() + 63) / 64;
    for (Value qubit : entryQubits) {
        if (commutationQubitIndices.contains(qubit)) {
            continue;
        }
        commutationQubitIndices[qubit] = commutationQubits.size();
        commutationQubits.push_back(qubit);
        xPivotRows.push_back(-1);
        zPivotRows.push_back(-1);
    }

    const size_t newNumWords = (commutationQubits.size() + 63) / 64;
    if (newNumWords != oldNumWords) {
        for (PackedPauli &basisRow : commutationBasis) {
            basisRow.x.resize(newNumWords);
            basisRow.z.resize(newNumWords);
        }
    }
    insertIntoCommutationBasis(packPauli(op, entryQubits));
}

void PBCLayer::buildCommutationBasis() {
    assert(!commutationBasisValid && "commutation basis is already available");
    commutationQubits.clear();
    commutationQubitIndices.clear();
    commutationBasis.clear();
    xPivotRows.clear();
    zPivotRows.clear();
    for (PBCOpInterface op : ops) {
        addToCommutationBasis(op, getEntryQubitsFrom(op));
    }
    commutationBasisValid = true;
}

void PBCLayer::insertToLayer(PBCOpInterface op) {
    ops.emplace_back(op);
    updateResultAndOperand(op);

    // Update the cached entry qubit set when inserting
    auto entryQubits = getEntryQubitsFrom(op);
    layerEntryQubits.insert(entryQubits.begin(), entryQubits.end());
    if (commutationBasisValid) {
        addToCommutationBasis(op, entryQubits);
    }

    // Track the op's results for dependency lookups
    for (Value r : op->getResults()) {
        layerOpResults.insert(r);
    }
}

void PBCLayer::eraseOp(PBCOpInterface op) {
    llvm::erase(ops, op);
    for (Value r : op->getResults()) {
        layerOpResults.erase(r);
    }

    // Removing a generator can change the span. Defer reconstruction until
    // another overlapping candidate actually needs a commutation query.
    if (commutationBasisValid) {
        commutationBasisValid = false;
        commutationQubits.clear();
        commutationQubitIndices.clear();
        commutationBasis.clear();
        xPivotRows.clear();
        zPivotRows.clear();
    }
}

void PBCLayer::updateResultAndOperand(PBCOpInterface op) {
    // Ensure layer operand set contains canonical origins for any input qubits
    ValueRange inQubits = op.getInQubits();
    ValueRange outQubits = op.getOutQubits();

    // Map each input qubit to its canonical origin (entry) for this layer
    llvm::SmallVector<Value> inputOrigins;
    inputOrigins.reserve(inQubits.size());

    for (Value in : inQubits) {
        // If the operand was a previously exposed result, remove it from layer results
        if (results.contains(in)) {
            results.remove(in);
        }

        if (resultToOperand.contains(in)) {
            in = resultToOperand[in];
        }
        inputOrigins.push_back(in);
        operands.insert(in);
    }

    // Insert non-qubit results first (e.g., classical measurements)
    for (Value r : op->getResults()) {
        if (!llvm::isa<catalyst::quantum::QubitType>(r.getType())) {
            results.insert(r);
        }
    }

    // Pair qubit outputs with corresponding input origins and update mappings
    for (auto [origin, out] : llvm::zip(inputOrigins, outQubits)) {
        resultToOperand[out] = origin;
        results.insert(out);
    }
}

std::vector<Value> PBCLayer::getEntryQubitsFrom(PBCOpInterface op) {
    std::vector<Value> entryQubits;
    entryQubits.reserve(op.getInQubits().size());

    for (auto [inQubit, outQubit] : llvm::zip(op.getInQubits(), op.getOutQubits())) {
        // Resolve entry for inQubit within this layer
        // If inQubit is a region argument of this layer, it is the entry;
        // otherwise, if it is produced by a previous op in this layer,
        // we should have mapped its defining value to an entry already.
        // Fallback: use inQubit itself.
        Value entry = localQubitToEntry.contains(inQubit) ? localQubitToEntry[inQubit] : inQubit;

        entryQubits.push_back(entry);
        // Propagate the entry to the result value inside this layer
        localQubitToEntry[outQubit] = entry;
    }

    return entryQubits;
}

std::vector<Value> PBCLayer::getEntryQubitsFrom(YieldOp yieldOp) {
    std::vector<Value> entries;
    entries.reserve(yieldOp->getNumOperands());
    for (Value yOperand : yieldOp->getOperands()) {
        if (!llvm::isa<catalyst::quantum::QubitType>(yOperand.getType())) {
            continue;
        }
        Value entry = yOperand;
        if (localQubitToEntry.contains(yOperand)) {
            entry = localQubitToEntry[yOperand];
        } else if (resultToOperand.contains(yOperand)) {
            entry = resultToOperand[yOperand];
        }
        entries.push_back(entry);
    }
    return entries;
}

bool PBCLayer::actOnDisjointQubits(PBCOpInterface op) {
    // Check for overlap with cached index set
    return llvm::none_of(getEntryQubitsFrom(op),
                         [&](const auto &q) { return layerEntryQubits.contains(q); });
}

// Commute two ops if they act on the same qubits based on qubit indexes on that layer
bool PBCLayer::commute(PBCOpInterface src, PBCOpInterface dst) {
    auto srcEntryQubits = getEntryQubitsFrom(src);
    auto dstEntryQubits = getEntryQubitsFrom(dst);

    auto normalizedOps = normalizePPROps(src, dst, srcEntryQubits, dstEntryQubits);

    return normalizedOps.first.commutes(normalizedOps.second);
}

// Commute an op to all the ops in the layer
bool PBCLayer::commuteToLayer(PBCOpInterface op) {
    // Pairwise checks avoid basis construction overhead for the short layers
    // that dominate small programs. Larger layers use packed basis rows.
    if (ops.size() < context->getMinOpsForCommutationBasis()) {
        return llvm::all_of(ops,
                            [&](PBCOpInterface existingOp) { return commute(op, existingOp); });
    }

    if (!commutationBasisValid) {
        buildCommutationBasis();
    }
    auto entryQubits = getEntryQubitsFrom(op);
    return commutesWithBasis(packPauli(op, entryQubits));
}

bool PBCLayer::isSameBlock(PBCOpInterface op) const {
    if (ops.empty()) {
        return true;
    }
    return op->getBlock() == ops.back()->getBlock();
}

bool PBCLayer::dependsOnLayerOps(mlir::Value value) const {
    if (layerOpResults.empty()) {
        return false;
    }

    llvm::SmallVector<Value> worklist = {value};
    llvm::DenseSet<Value> visited;

    while (!worklist.empty()) {
        Value current = worklist.pop_back_val();
        if (!visited.insert(current).second) {
            continue;
        }
        if (layerOpResults.contains(current)) {
            return true;
        }
        Operation *defOp = current.getDefiningOp();
        if (!defOp) {
            continue; // block argument
        }
        for (Value operand : defOp->getOperands()) {
            worklist.push_back(operand);
        }
    }
    return false;
}

bool PBCLayer::extractOperandsDependOnLayerOps(PBCOpInterface op) const {
    for (mlir::Value operand : op->getOperands()) {
        mlir::Operation *defOp = operand.getDefiningOp();
        if (llvm::isa_and_nonnull<quantum::ExtractOp>(defOp)) {
            for (mlir::Value extractOperand : defOp->getOperands()) {
                if (dependsOnLayerOps(extractOperand)) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool PBCLayer::insert(PBCOpInterface op, bool onlyDisjointQubit) {
    if (empty()) {
        insertToLayer(op);
        return true;
    }

    // 1. It is in the same block
    // 2. No operand depends on a layer op result through an insert→extract chain
    if (!isSameBlock(op) || extractOperandsDependOnLayerOps(op)) {
        return false;
    }

    // 3. It acts on disjoint qubits
    // 4. Or it commutes with all the ops in the layer
    if (actOnDisjointQubits(op)) {
        insertToLayer(op);
        return true;
    }

    // If onlyOnDisjointQubit is true, we only check the disjoint qubit condition
    if (!onlyDisjointQubit && commuteToLayer(op)) {
        insertToLayer(op);
        return true;
    }

    return false;
}

llvm::SmallVector<mlir::Value> PBCLayer::getResultsOrderedByTypeThenOperand() const {
    llvm::SmallVector<mlir::Value> ordered;

    // 1. Collect classical first in program order
    for (const auto &v : results) {
        if (!llvm::isa<catalyst::quantum::QubitType>(v.getType())) {
            ordered.push_back(v);
        }
    }

    // 2. Group qubit results by their originating operand (entry qubit) order
    // Build buckets: origin -> list of results (preserve result order)
    llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value>> originToQubitResults;
    originToQubitResults.reserve(results.size());
    for (const auto &v : results) {
        if (!llvm::isa<catalyst::quantum::QubitType>(v.getType())) {
            continue;
        }
        if (auto it = resultToOperand.find(v); it != resultToOperand.end()) {
            originToQubitResults[it->second].push_back(v);
        }
    }

    for (const auto &origin : operands) {
        if (auto it = originToQubitResults.find(origin); it != originToQubitResults.end()) {
            ordered.append(it->second.begin(), it->second.end());
        }
    }

    return ordered;
}

} // namespace pbc
} // namespace catalyst
