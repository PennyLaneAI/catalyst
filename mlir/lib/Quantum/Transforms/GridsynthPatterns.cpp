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

#define DEBUG_TYPE "gridsynth-patterns"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <string>
#include <tuple>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"

#include "Catalyst/IR/CatalystDialect.h"
#include "Catalyst/Utils/EnsureFunctionDeclaration.h"
#include "PBC/IR/PBCOps.h"
#include "QRef/IR/QRefOps.h"
#include "Quantum/IR/QuantumOps.h"
#include "Quantum/Transforms/Patterns.h"

using namespace mlir;
using namespace catalyst::quantum;
namespace pbc = catalyst::pbc;
namespace qref = catalyst::qref;

namespace {

const StringRef xPauli[] = {"X"};
const StringRef yPauli[] = {"Y"};
const StringRef zPauli[] = {"Z"};
const StringRef zyPauli[] = {"Z", "Y"};

// --- Helper Functions to build switch cases ---

/**
 * @brief Helper to create a chain of parameter-less single qubit quantum custom gates.
 */
Value createGateChain(PatternRewriter &rewriter, Location loc, Value qbitIn,
                      ArrayRef<StringRef> gateNames, bool isAdjoint = false) {
    auto qbitType = QubitType::get(rewriter.getContext());
    Value currentQbit = qbitIn;

    for (StringRef gateName : gateNames) {
        NamedAttrList newAttrs;
        newAttrs.append(rewriter.getNamedAttr("gate_name", rewriter.getStringAttr(gateName)));
        newAttrs.append(rewriter.getNamedAttr("operandSegmentSizes",
                                              rewriter.getDenseI32ArrayAttr({0, 1, 0, 0})));
        if (isAdjoint) {
            newAttrs.append(rewriter.getNamedAttr("adjoint", rewriter.getUnitAttr()));
        }
        newAttrs.append(
            rewriter.getNamedAttr("resultSegmentSizes", rewriter.getDenseI32ArrayAttr({1, 0})));

        auto newOp =
            CustomOp::create(rewriter, loc, qbitType, ValueRange{currentQbit}, newAttrs.getAttrs());
        currentQbit = newOp.getResult(0);
    }

    return currentQbit;
}

/**
 * @brief Populates the scf.index_switch op for the Clifford+T basis.
 */
void populateCliffordTSwitchCases(PatternRewriter &rewriter, Location loc,
                                  scf::IndexSwitchOp switchOp, Value qbitIn) {
    static StringRef gates0[] = {"T"};
    static StringRef gates1[] = {"Hadamard", "T"};
    static StringRef gates2[] = {"S", "Hadamard", "T"};
    static StringRef gates3[] = {"Identity"};
    static StringRef gates4[] = {"PauliX"};
    static StringRef gates5[] = {"PauliY"};
    static StringRef gates6[] = {"PauliZ"};
    static StringRef gates7[] = {"Hadamard"};
    static StringRef gates8[] = {"S"}; // Used for both Case 8 and 9

    SmallVector<std::pair<llvm::ArrayRef<StringRef>, bool>, 10> caseConfigs = {
        {gates0, /*isAdjoint=*/false}, // Case 0
        {gates1, /*isAdjoint=*/false}, // Case 1
        {gates2, /*isAdjoint=*/false}, // Case 2
        {gates3, /*isAdjoint=*/false}, // Case 3
        {gates4, /*isAdjoint=*/false}, // Case 4
        {gates5, /*isAdjoint=*/false}, // Case 5
        {gates6, /*isAdjoint=*/false}, // Case 6
        {gates7, /*isAdjoint=*/false}, // Case 7
        {gates8, /*isAdjoint=*/false}, // Case 8
        {gates8, /*isAdjoint=*/true},  // Case 9
    };

    // Populate Switch Cases
    assert(caseConfigs.size() == switchOp.getCases().size() &&
           "Mismatch in case config and case values");
    for (size_t i = 0; i < caseConfigs.size(); i++) {
        const auto &config = caseConfigs[i];
        Region &caseRegion = switchOp.getCaseRegions()[i];
        caseRegion.push_back(new Block());
        rewriter.setInsertionPointToStart(&caseRegion.front());

        // Pass the qubit through the chain
        Value qbitOut = createGateChain(rewriter, loc, qbitIn, config.first, config.second);
        scf::YieldOp::create(rewriter, loc, qbitOut);
    }

    // Populate Default Case
    Region &defaultRegion = switchOp.getDefaultRegion();
    defaultRegion.push_back(new Block());
    rewriter.setInsertionPointToStart(&defaultRegion.front());
    static StringRef gatesDefault[] = {"Identity"};
    Value qbitDefault = createGateChain(rewriter, loc, qbitIn, gatesDefault, /*isAdjoint=*/false);
    scf::YieldOp::create(rewriter, loc, qbitDefault);
}

/**
 * @brief Populates the scf.index_switch op for the PPR-Basis.
 * Maps the new enum (I, X2...adjZ8) to PPRotationOps.
 *
 * If `conjugateByY`, every case applies C† P C instead of P, for the Clifford C = (Y)−π/4. This
 * maps X(k) to Z(−k), Z(k) to X(k), and leaves Y(k) unchanged.
 */
void populatePPRBasisSwitchCases(PatternRewriter &rewriter, Location loc,
                                 scf::IndexSwitchOp switchOp, Value qbitIn, bool conjugateByY) {
    // Helper to create a single PPRotationOp directly on the qubit.
    auto createPPROp = [&](OpBuilder &builder, ArrayRef<StringRef> pauliWord, int8_t rotationKind,
                           bool isAdjoint, Value currentQbit) -> Value {
        // negate if adjoint
        if (isAdjoint) {
            rotationKind = -rotationKind;
        }
        auto pprOp = catalyst::pbc::PPRotationOp::create(builder, loc, pauliWord, rotationKind,
                                                         ValueRange{currentQbit});
        return pprOp->getResult(0);
    };

    struct PPRConfig {
        bool isIdentity;
        ArrayRef<StringRef> pauli;
        int8_t n;       // The denominator (2, 4, 8)
        bool isAdjoint; // True if adjX, adjY, etc.
    };

    SmallVector<PPRConfig> caseConfigs;

    // Case 0: I
    caseConfigs.push_back({true, {}, 0, false});

    // Helper to push X, Y, Z series
    auto pushSeries = [&](ArrayRef<StringRef> pauli, bool negate = false) {
        caseConfigs.push_back({false, pauli, 2, negate});
        caseConfigs.push_back({false, pauli, 4, negate});
        caseConfigs.push_back({false, pauli, 8, negate});
        caseConfigs.push_back({false, pauli, 2, !negate});
        caseConfigs.push_back({false, pauli, 4, !negate});
        caseConfigs.push_back({false, pauli, 8, !negate});
    };

    if (conjugateByY) {
        pushSeries(zPauli, /*negate=*/true);
        pushSeries(yPauli);
        pushSeries(xPauli);
    } else {
        pushSeries(xPauli);
        pushSeries(yPauli);
        pushSeries(zPauli);
    }

    for (size_t i = 0; i < caseConfigs.size(); i++) {
        const auto &config = caseConfigs[i];
        Region &caseRegion = switchOp.getCaseRegions()[i];
        caseRegion.push_back(new Block());
        rewriter.setInsertionPointToStart(&caseRegion.front());

        Value qbitOut = config.isIdentity ? qbitIn
                                          : createPPROp(rewriter, config.pauli, config.n,
                                                        config.isAdjoint, qbitIn);

        scf::YieldOp::create(rewriter, loc, qbitOut);
    }

    // Default Case
    Region &defaultRegion = switchOp.getDefaultRegion();
    defaultRegion.push_back(new Block());
    rewriter.setInsertionPointToStart(&defaultRegion.front());
    scf::YieldOp::create(rewriter, loc, qbitIn);
}

/**
 * @brief Average statistics of the gate sequences returned by the runtime.
 *
 * The statistics are used as resource-analysis hints, since the actual sequences are only known at
 * execution time. The sequence entries are split into a T group (the cases containing a T gate or a
 * pi/8 PPR) and all other cases, and the expected number of entries of each group per sequence is
 * fitted linearly in log2(1/epsilon). A PPR-basis sequence has one pi/8 PPR per T gate of the
 * Clifford+T sequence, so both bases share the fit of the T group. The pi/8 PPRs are followed by at
 * most two Clifford PPRs, which only remain for short sequences with few T gates, so the other
 * group of the PPR basis is fitted by its mean size, with zero slope. `caseFrequencies` holds the
 * relative frequency of each case within its group, and is zero for a group without entries.
 */
struct SequenceStatistics {
    double tSlope;
    double tOffset;
    double otherSlope;
    double otherOffset;
    ArrayRef<double> caseFrequencies;
};

// The switch cases are the runtime's gate enums (`GateType` and `PPRGateType` in
// runtime/lib/RSDecompRuntime/CliffordData.hpp), in enum order. The switch population above and
// the arrays below must follow the same order. The arrays are indexed by the runtime enum, not by
// the emitted rotation, which differs from the enum name for the conjugated projective sequence.
constexpr int64_t numCliffordTCases = 10;
constexpr int64_t numPPRCases = 19;

// The T cases and the remaining cases are fitted separately, since their counts scale differently
// with epsilon (see `SequenceStatistics`).
// Cases containing a T gate: T, HT, SHT.
constexpr int64_t cliffordTTCases[] = {0, 1, 2};
// Cases containing a pi/8 rotation: X8, adjX8, Y8, adjY8, Z8, adjZ8.
constexpr int64_t pprTCases[] = {3, 6, 9, 12, 15, 18};

// Fitted over 200 uniformly random angles per epsilon, for operator-norm epsilon in [1e-6, 1e-3].
// Clifford+T cases: T, HT, SHT, I, X, ...
constexpr double cliffordTCaseFrequencies[] = {0.0111, 0.4982, 0.4907, 0.0408, 0.0652,
                                               0.0694, 0.1654, 0.2603, 0.2344, 0.1646};
// PPR cases: I, X2, X4, X8, adjX2, ...
constexpr double pprCaseFrequencies[] = {0.0000, 0.0000, 0.0000, 0.1678, 0.0000, 0.0000, 0.1646,
                                         0.0000, 0.0000, 0.1673, 0.0000, 0.0000, 0.1630, 0.0000,
                                         0.0000, 0.1716, 0.0000, 0.0000, 0.1657};
static_assert(std::size(cliffordTCaseFrequencies) == numCliffordTCases);
static_assert(std::size(pprCaseFrequencies) == numPPRCases);
constexpr SequenceStatistics cliffordTStatistics{3.0590, 1.1278, -0.0074, 1.9849,
                                                 cliffordTCaseFrequencies};
constexpr SequenceStatistics pprStatistics{3.0590, 1.1278, 0.0, 0.0, pprCaseFrequencies};

// Mixed synthesis: fitted over 1000 uniformly random angles and 8 samples per angle and epsilon,
// for epsilon in [1e-15, 5e-4]. The samples include the (merged) twirling Cliffords.
// Clifford+T cases: T, HT, SHT, I, X, ...
constexpr double mixedCliffordTCaseFrequencies[] = {0.0096, 0.4944, 0.4960, 0.0058, 0.0410,
                                                    0.0429, 0.2347, 0.2045, 0.2590, 0.2121};
// PPR cases: I, X2, X4, X8, adjX2, ...
constexpr double mixedPPRCaseFrequencies[] = {
    0.0000, 0.0000, 0.0000, 0.1658, 0.0000, 0.0000, 0.1661, 0.0000, 0.0000, 0.1654,
    0.0000, 0.0000, 0.1661, 0.4483, 0.3190, 0.1682, 0.0000, 0.2328, 0.1685};
static_assert(std::size(mixedCliffordTCaseFrequencies) == numCliffordTCases);
static_assert(std::size(mixedPPRCaseFrequencies) == numPPRCases);
constexpr SequenceStatistics mixedCliffordTStatistics{1.5346, 0.3606, 0.0024, 2.5843,
                                                      mixedCliffordTCaseFrequencies};
constexpr SequenceStatistics mixedPPRStatistics{1.5346, 0.3606, 0.0, 0.0021,
                                                mixedPPRCaseFrequencies};

// Mixed fallback synthesis: the projective rotations on the ancilla, and the fallbacks applied on
// failure, with probability `fallbackFailureProbability`. Fitted over 200 uniformly random angles,
// 4 projective and 4 fallback samples per angle and epsilon, for epsilon in [1e-15, 5e-4]. The
// fallback statistics count one execution of the fallback sequence; the failure probability is
// attached to the `scf.if` instead. `fallbackFailureProbability` depends on
// FALLBACK_SUCCESS_PROBABILITY in runtime/lib/RSDecompRuntime/RSDecomp.cpp.
// Clifford+T cases: T, HT, SHT, I, X, ...
constexpr double fallbackProjectiveCliffordTCaseFrequencies[] = {
    0.0215, 0.4883, 0.4901, 0.0251, 0.0583, 0.0589, 0.1787, 0.2849, 0.2334, 0.1606};
constexpr double fallbackRecoveryCliffordTCaseFrequencies[] = {
    0.0116, 0.4943, 0.4942, 0.0080, 0.0416, 0.0413, 0.2358, 0.2027, 0.2586, 0.2119};
// PPR cases: I, X2, X4, X8, adjX2, ...
constexpr double fallbackProjectivePPRCaseFrequencies[] = {
    0.0000, 0.0000, 0.0000, 0.1601, 0.0000, 0.0000, 0.1706, 0.0000, 0.0000, 0.1594,
    0.0000, 0.0000, 0.1689, 0.0000, 0.7692, 0.1695, 0.0000, 0.2308, 0.1715};
constexpr double fallbackRecoveryPPRCaseFrequencies[] = {
    0.0000, 0.0000, 0.0000, 0.1661, 0.0000, 0.0000, 0.1660, 0.0000, 0.0000, 0.1640,
    0.0000, 0.0000, 0.1668, 0.3579, 0.3158, 0.1703, 0.0000, 0.3263, 0.1668};
static_assert(std::size(fallbackProjectiveCliffordTCaseFrequencies) == numCliffordTCases);
static_assert(std::size(fallbackRecoveryCliffordTCaseFrequencies) == numCliffordTCases);
static_assert(std::size(fallbackProjectivePPRCaseFrequencies) == numPPRCases);
static_assert(std::size(fallbackRecoveryPPRCaseFrequencies) == numPPRCases);
constexpr SequenceStatistics fallbackProjectiveCliffordTStatistics{
    0.5428, 3.8695, -0.0010, 1.9591, fallbackProjectiveCliffordTCaseFrequencies};
constexpr SequenceStatistics fallbackProjectivePPRStatistics{0.5428, 3.8695, 0.0, 0.0023,
                                                             fallbackProjectivePPRCaseFrequencies};
constexpr SequenceStatistics fallbackRecoveryCliffordTStatistics{
    1.5602, -8.6637, 0.0066, 2.4081, fallbackRecoveryCliffordTCaseFrequencies};
constexpr SequenceStatistics fallbackRecoveryPPRStatistics{1.5602, -8.6637, 0.0, 0.0339,
                                                           fallbackRecoveryPPRCaseFrequencies};
constexpr double fallbackFailureProbability = 0.0244;

const SequenceStatistics &getSequenceStatistics(bool pprBasis, GridsynthMethod method) {
    assert(method != GridsynthMethod::MixedFallback &&
           "the mixed fallback loops use the fallback statistics");
    if (method == GridsynthMethod::Mixed) {
        return pprBasis ? mixedPPRStatistics : mixedCliffordTStatistics;
    }
    return pprBasis ? pprStatistics : cliffordTStatistics;
}

/**
 * @brief Attach the expected trip count and case probabilities to the decomposition loop.
 */
void setResourceHints(PatternRewriter &rewriter, scf::ForOp forOp, scf::IndexSwitchOp switchOp,
                      const SequenceStatistics &stats, ArrayRef<int64_t> tCases, double epsilon) {
    assert(stats.caseFrequencies.size() == switchOp.getCases().size() &&
           "Mismatch in case frequencies and case values");

    double logInverseEpsilon = std::log2(1 / epsilon);
    double numT = std::max(stats.tSlope * logInverseEpsilon + stats.tOffset, 0.0);
    double numOther = std::max(stats.otherSlope * logInverseEpsilon + stats.otherOffset, 0.0);
    double total = std::max(numT + numOther, 1.0);
    forOp->setAttr(catalyst::EstimatedIterationsAttrName, rewriter.getF64FloatAttr(total));

    double tFrequencySum = 0.0;
    double otherFrequencySum = 0.0;
    for (auto [caseIndex, frequency] : llvm::enumerate(stats.caseFrequencies)) {
        (llvm::is_contained(tCases, caseIndex) ? tFrequencySum : otherFrequencySum) += frequency;
    }
    auto groupShare = [](double count, double frequencySum) {
        return frequencySum > 0.0 ? count / frequencySum : 0.0;
    };
    SmallVector<Attribute> probabilities;
    for (auto [caseIndex, frequency] : llvm::enumerate(stats.caseFrequencies)) {
        double share = llvm::is_contained(tCases, caseIndex)
                           ? groupShare(numT, tFrequencySum)
                           : groupShare(numOther, otherFrequencySum);
        probabilities.push_back(rewriter.getF64FloatAttr(share * frequency / total));
    }
    switchOp->setAttr(catalyst::EstimatedProbabilitiesAttrName,
                      rewriter.getArrayAttr(probabilities));
}

struct DecompositionExternalFuncs {
    func::FuncOp getSize;
    func::FuncOp getGates;
    func::FuncOp getPhase;
};

/**
 * @brief Declare the runtime functions `<prefix>get_size`, `<prefix>get_gates` and
 * `<prefix>get_phase` returning a gate sequence.
 */
DecompositionExternalFuncs getOrDeclareExternalFuncs(PatternRewriter &rewriter, func::FuncOp func,
                                                     StringRef prefix, unsigned numSamples) {
    auto f64Type = rewriter.getF64Type();
    auto i1Type = rewriter.getI1Type();
    auto indexType = rewriter.getIndexType();
    auto rankedMemRefType = MemRefType::get({ShapedType::kDynamic}, indexType);

    SmallVector<Type> scalarArgs = {f64Type, f64Type, i1Type};
    // Uniform samples selecting the sequence.
    scalarArgs.append(numSamples, f64Type);
    SmallVector<Type> gatesArgs = {rankedMemRefType};
    gatesArgs.append(scalarArgs.begin(), scalarArgs.end());

    // Ensure or declare Get Size: (f64, f64, i1, f64...) -> index
    auto getSizeType = rewriter.getFunctionType(scalarArgs, {indexType});
    auto getSizeFunc = catalyst::ensureFunctionDeclaration<func::FuncOp>(
        rewriter, func, (prefix + "get_size").str(), getSizeType);

    // Ensure or declare Get Gates: (memref, f64, f64, i1, f64...) -> void
    auto getGatesType = rewriter.getFunctionType(gatesArgs, {});
    auto getGatesFunc = catalyst::ensureFunctionDeclaration<func::FuncOp>(
        rewriter, func, (prefix + "get_gates").str(), getGatesType);

    // Ensure or declare Get Phase: (f64, f64, i1, f64...) -> f64
    auto getPhaseType = rewriter.getFunctionType(scalarArgs, {f64Type});
    auto getPhaseFunc = catalyst::ensureFunctionDeclaration<func::FuncOp>(
        rewriter, func, (prefix + "get_phase").str(), getPhaseType);

    return {getSizeFunc, getGatesFunc, getPhaseFunc};
}

/**
 * @brief Builds the main loop that iterates over the gate sequence and applies the quantum gates.
 */
Value buildDecompositionLoop(PatternRewriter &rewriter, Location loc, Value qbitIn,
                             Value gatesMemref, Value numGates, double epsilon, bool pprBasis,
                             const SequenceStatistics &stats, bool conjugateByY) {
    auto qbitType = QubitType::get(rewriter.getContext());
    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);

    // Create the scf.for loop over gate sequence indices
    // The loop carries the Qubit as an argument
    auto forOp = scf::ForOp::create(rewriter, loc, c0, numGates, c1, ValueRange{qbitIn});

    {
        OpBuilder::InsertionGuard loopGuard(rewriter);
        rewriter.setInsertionPointToStart(forOp.getBody());
        Value iv = forOp.getInductionVar();
        Value currentQbit = forOp.getRegionIterArg(0);

        Value currentGateIndex = memref::LoadOp::create(rewriter, loc, gatesMemref, ValueRange{iv});

        // 19 cases for PPR basis: Identity + (X, Y, Z) x (2, 4, 8) x (normal, adjoint)
        // 10 cases for Clifford+T basis: {T, H T, S H T, I, X, Y, Z, H, S, adjS}
        const int64_t numCases = pprBasis ? numPPRCases : numCliffordTCases;
        SmallVector<int64_t> caseValues;
        caseValues.reserve(numCases);
        for (int64_t i = 0; i < numCases; i++) {
            caseValues.push_back(i);
        }

        // Create the switch operation inside the loop
        DenseI64ArrayAttr caseValuesAttr = rewriter.getDenseI64ArrayAttr(caseValues);
        auto switchOp =
            scf::IndexSwitchOp::create(rewriter, loc, TypeRange{qbitType}, currentGateIndex,
                                       caseValuesAttr, caseValues.size());

        // Populate Switch Cases
        if (pprBasis) {
            populatePPRBasisSwitchCases(rewriter, loc, switchOp, currentQbit, conjugateByY);
        } else {
            populateCliffordTSwitchCases(rewriter, loc, switchOp, currentQbit);
        }
        setResourceHints(
            rewriter, forOp, switchOp, stats,
            pprBasis ? ArrayRef<int64_t>(pprTCases) : ArrayRef<int64_t>(cliffordTTCases), epsilon);

        // Yield the result of the switch op from the for loop
        rewriter.setInsertionPointAfter(switchOp);
        scf::YieldOp::create(rewriter, loc, switchOp->getResults());
    }

    // Return the result of the loop (the final qubit state)
    return forOp.getResult(0);
}

/**
 * @brief Query a gate sequence from the runtime and apply it to `qbitIn`, conjugated by (Y)−π/4
 * if `conjugateByY` (PPR basis only, see `populatePPRBasisSwitchCases`).
 * @return The output qubit and the global phase of the sequence.
 */
std::pair<Value, Value> applyRuntimeSequence(PatternRewriter &rewriter, Location loc, Value qbitIn,
                                             const DecompositionExternalFuncs &extFuncs,
                                             ValueRange scalarArgs, double epsilon, bool pprBasis,
                                             const SequenceStatistics &stats,
                                             bool conjugateByY = false) {
    assert((pprBasis || !conjugateByY) && "only the PPR basis supports a conjugated sequence");
    // Call GetSize
    Value numGates =
        func::CallOp::create(rewriter, loc, extFuncs.getSize, scalarArgs)->getResult(0);

    // Call GetGates
    // Use memref.alloc (Heap) instead of alloca (Stack) because numGates is dynamic.
    auto gatesMemRefType = MemRefType::get({ShapedType::kDynamic}, rewriter.getIndexType());
    Value gatesMemref = memref::AllocOp::create(rewriter, loc, gatesMemRefType, numGates);

    SmallVector<Value> gatesArgs = {gatesMemref};
    gatesArgs.append(scalarArgs.begin(), scalarArgs.end());
    func::CallOp::create(rewriter, loc, extFuncs.getGates, gatesArgs);

    // Call GetPhase
    Value phase = func::CallOp::create(rewriter, loc, extFuncs.getPhase, scalarArgs)->getResult(0);

    // Build the Loop logic
    Value qbitOut = buildDecompositionLoop(rewriter, loc, qbitIn, gatesMemref, numGates, epsilon,
                                           pprBasis, stats, conjugateByY);

    // Clean up heap memory
    memref::DeallocOp::create(rewriter, loc, gatesMemref);
    return {qbitOut, phase};
}

/**
 * @brief Draw a uniform sample in [0, 1) from the runtime random number generator.
 */
Value drawUniformSample(PatternRewriter &rewriter, Location loc, func::FuncOp func) {
    auto rngType = rewriter.getFunctionType({}, {rewriter.getF64Type()});
    auto rngFunc = catalyst::ensureFunctionDeclaration<func::FuncOp>(
        rewriter, func, "__catalyst__rt__random_double", rngType);
    return func::CallOp::create(rewriter, loc, rngFunc, ValueRange{})->getResult(0);
}

/**
 * @brief Apply CY with control `control` and target `target`.
 * @return The output control and target qubits.
 */
std::pair<Value, Value> applyCY(PatternRewriter &rewriter, Location loc, Value control,
                                Value target) {
    auto qbitType = QubitType::get(rewriter.getContext());
    auto cy = CustomOp::create(rewriter, loc,
                               /*out_qubits=*/TypeRange{qbitType, qbitType},
                               /*out_ctrl_qubits=*/TypeRange{},
                               /*params=*/ValueRange{},
                               /*in_qubits=*/ValueRange{control, target},
                               /*gate_name=*/"CY",
                               /*adjoint=*/false,
                               /*in_ctrl_qubits=*/ValueRange{},
                               /*in_ctrl_values=*/ValueRange{});
    return {cy.getOutQubits()[0], cy.getOutQubits()[1]};
}

/**
 * @brief Apply (Z ⊗ Y)π/k to `control` and `target`.
 * @return The output control and target qubits.
 */
std::pair<Value, Value> applyZY(PatternRewriter &rewriter, Location loc, Value control,
                                Value target, int8_t rotationKind) {
    auto ppr = catalyst::pbc::PPRotationOp::create(rewriter, loc, zyPauli, rotationKind,
                                                   ValueRange{control, target});
    return {ppr.getOutQubits()[0], ppr.getOutQubits()[1]};
}

/**
 * @brief Build the mixed fallback protocol of arXiv:2203.10064, Section 3.5, on `qbitIn`.
 *
 * The projective rotation V = [[u, -v*], [v, u*]] acts on an ancilla between two CY gates
 * controlled by the target. Measuring the ancilla in |0> applies diag(u, u*) to the target, and
 * measuring it in |1> applies diag(v, v*), in which case the mixed diagonal fallback sequence is
 * applied to the target.
 *
 * In the PPR basis, CY = (Z ⊗ Y)π/4 · (Z ⊗ 1)−π/4 · (1 ⊗ Y)−π/4 up to a global phase, as in the
 * `to_ppr` pass. Since CY is self-inverse, the second CY is applied as its inverse, so that the
 * (Z ⊗ 1) rotations on the target cancel. The (1 ⊗ Y) rotations commute with (Z ⊗ Y), so the
 * first one is moved past V, conjugating it to C† V C with C = (Y)−π/4, and then cancels the
 * second one. This leaves
 *   (Z ⊗ Y)−π/4 · (1 ⊗ C† V C) · (Z ⊗ Y)π/4,
 * which equals the two CY gates including their global phases.
 * @return The output qubit and the global phase.
 */
std::pair<Value, Value> buildMixedFallback(PatternRewriter &rewriter, Location loc,
                                           func::FuncOp func, Value qbitIn, ValueRange baseArgs,
                                           double epsilon, bool pprBasis) {
    auto qbitType = QubitType::get(rewriter.getContext());
    auto f64Type = rewriter.getF64Type();

    // One sample selects the projective rotation, and a second one, drawn on failure, the
    // fallback sequence.
    Value sample = drawUniformSample(rewriter, loc, func);
    SmallVector<Value> projectiveArgs(baseArgs);
    projectiveArgs.push_back(sample);
    DecompositionExternalFuncs projectiveFuncs =
        getOrDeclareExternalFuncs(rewriter, func, "rs_fallback_projective_", 1);

    Value ancilla = AllocQubitOp::create(rewriter, loc).getResult();
    auto [target, rotatedAncilla] = pprBasis ? applyZY(rewriter, loc, qbitIn, ancilla, 4)
                                             : applyCY(rewriter, loc, qbitIn, ancilla);
    auto [projectedAncilla, projectivePhase] = applyRuntimeSequence(
        rewriter, loc, rotatedAncilla, projectiveFuncs, projectiveArgs, epsilon, pprBasis,
        pprBasis ? fallbackProjectivePPRStatistics : fallbackProjectiveCliffordTStatistics,
        /*conjugateByY=*/pprBasis);
    auto [projectedTarget, finalAncilla] =
        pprBasis ? applyZY(rewriter, loc, target, projectedAncilla, -4)
                 : applyCY(rewriter, loc, target, projectedAncilla);

    Value failed;
    Value measuredAncilla;
    if (pprBasis) {
        auto ppm =
            catalyst::pbc::PPMeasurementOp::create(rewriter, loc, zPauli, ValueRange{finalAncilla});
        failed = ppm.getMres();
        measuredAncilla = ppm.getOutQubits()[0];
    } else {
        auto measure = MeasureOp::create(rewriter, loc, rewriter.getI1Type(), qbitType,
                                         finalAncilla, /*postselect=*/nullptr);
        failed = measure.getMres();
        measuredAncilla = measure.getOutQubit();
    }
    // The measured ancilla is disentangled, so it is released without a reset.
    DeallocQubitOp::create(rewriter, loc, measuredAncilla);

    auto ifOp = scf::IfOp::create(rewriter, loc, TypeRange{qbitType, f64Type}, failed,
                                  /*addThenBlock=*/true, /*addElseBlock=*/true);
    ifOp->setAttr(catalyst::EstimatedProbabilityAttrName,
                  rewriter.getF64FloatAttr(fallbackFailureProbability));
    {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(ifOp.thenBlock());
        // The fallback is the mixed decomposition of an angle and epsilon given by the runtime.
        auto recoveryParamType = rewriter.getFunctionType({f64Type, f64Type, f64Type}, {f64Type});
        SmallVector<Value> recoveryParamArgs = {baseArgs[0], baseArgs[1], sample};
        Value recoveryAngle =
            func::CallOp::create(
                rewriter, loc,
                catalyst::ensureFunctionDeclaration<func::FuncOp>(
                    rewriter, func, "rs_fallback_recovery_angle", recoveryParamType),
                recoveryParamArgs)
                ->getResult(0);
        Value recoveryEpsilon =
            func::CallOp::create(
                rewriter, loc,
                catalyst::ensureFunctionDeclaration<func::FuncOp>(
                    rewriter, func, "rs_fallback_recovery_epsilon", recoveryParamType),
                recoveryParamArgs)
                ->getResult(0);
        SmallVector<Value> recoveryArgs = {recoveryAngle, recoveryEpsilon, baseArgs[2],
                                           drawUniformSample(rewriter, loc, func)};
        DecompositionExternalFuncs recoveryFuncs =
            getOrDeclareExternalFuncs(rewriter, func, "rs_mixed_decomposition_", 1);
        auto [recoveredTarget, recoveryPhase] = applyRuntimeSequence(
            rewriter, loc, projectedTarget, recoveryFuncs, recoveryArgs, epsilon, pprBasis,
            pprBasis ? fallbackRecoveryPPRStatistics : fallbackRecoveryCliffordTStatistics);
        scf::YieldOp::create(rewriter, loc, ValueRange{recoveredTarget, recoveryPhase});

        rewriter.setInsertionPointToStart(ifOp.elseBlock());
        Value noPhase = arith::ConstantOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
        scf::YieldOp::create(rewriter, loc, ValueRange{projectedTarget, noPhase});
    }

    Value phase = arith::AddFOp::create(rewriter, loc, projectivePhase, ifOp.getResult(1));
    return {ifOp.getResult(0), phase};
}

/**
 * @brief Gets or creates the RZ/PhaseShift decomposition function.
 * This function contains the loop and switch logic acting on a Qubit.
 */
func::FuncOp getOrCreateDecompositionFunc(ModuleOp module, PatternRewriter &rewriter,
                                          double epsilon, bool pprBasis, GridsynthMethod method) {
    std::string funcName = "__catalyst_decompose_RZ";
    if (method == GridsynthMethod::Mixed) {
        funcName += "_mixed";
    } else if (method == GridsynthMethod::MixedFallback) {
        funcName += "_mixed_fallback";
    }
    if (pprBasis) {
        funcName += "_ppr_basis";
    }

    // Check if it exists
    auto func = module.lookupSymbol<func::FuncOp>(funcName);
    if (func) {
        return func;
    }

    // Define function type: (qubit, f64) -> qubit
    // inputs:
    // qubit: input qubit wire
    // f64: rotation angle
    // returns:
    // qubit: output qubit wire
    // The function applies the global phase of the gate sequence itself, so that it only has
    // quantum results and can be inverted by the adjoint lowering.
    auto qbitType = QubitType::get(rewriter.getContext());
    auto f64Type = rewriter.getF64Type();
    auto funcType = rewriter.getFunctionType({qbitType, f64Type}, {qbitType});

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    func = func::FuncOp::create(rewriter, module.getLoc(), funcName, funcType);
    func.setPrivate();

    // Build function body
    Block *entryBlock = func.addEntryBlock();
    OpBuilder::InsertionGuard bodyGuard(rewriter);
    rewriter.setInsertionPointToStart(entryBlock);

    Location loc = func.getLoc();
    Value qbitIn = entryBlock->getArgument(0);
    Value angle = entryBlock->getArgument(1);

    // Parameters for compilation
    Value epsilonVal = arith::ConstantOp::create(rewriter, loc, rewriter.getF64FloatAttr(epsilon));
    Value pprBasisVal = arith::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(pprBasis));

    SmallVector<Value> scalarArgs = {angle, epsilonVal, pprBasisVal};

    Value finalQbit;
    Value runtimePhase;
    if (method == GridsynthMethod::MixedFallback) {
        std::tie(finalQbit, runtimePhase) =
            buildMixedFallback(rewriter, loc, func, qbitIn, scalarArgs, epsilon, pprBasis);
    } else {
        bool mixed = method == GridsynthMethod::Mixed;
        // A mixed decomposition draws one uniform sample per application, shared by the three
        // calls so they describe the same sampled sequence.
        if (mixed) {
            scalarArgs.push_back(drawUniformSample(rewriter, loc, func));
        }
        DecompositionExternalFuncs extFuncs = getOrDeclareExternalFuncs(
            rewriter, func, mixed ? "rs_mixed_decomposition_" : "rs_decomposition_", mixed ? 1 : 0);
        std::tie(finalQbit, runtimePhase) =
            applyRuntimeSequence(rewriter, loc, qbitIn, extFuncs, scalarArgs, epsilon, pprBasis,
                                 getSequenceStatistics(pprBasis, method));
    }

    GlobalPhaseOp::create(rewriter, loc, runtimePhase);

    func::ReturnOp::create(rewriter, loc, ValueRange{finalQbit});

    return func;
}

// --- Rewrite Pattern for CustomOp (RZ/PhaseShift) ---

struct DecomposeCustomOpPattern : public OpRewritePattern<CustomOp> {
    using OpRewritePattern<CustomOp>::OpRewritePattern;

    const double epsilon;
    const bool pprBasis;
    const GridsynthMethod method;

    DecomposeCustomOpPattern(MLIRContext *context, double epsilon, bool pprBasis,
                             GridsynthMethod method)
        : OpRewritePattern<CustomOp>(context), epsilon(epsilon), pprBasis(pprBasis),
          method(method) {}

    LogicalResult matchAndRewrite(CustomOp op, PatternRewriter &rewriter) const override {
        StringRef gateName = op.getGateName();
        bool isRZ = gateName == "RZ";
        bool isPhaseShift = gateName == "PhaseShift";
        if (!isRZ && !isPhaseShift) {
            return failure();
        }

        // Controlled rotations are not single-qubit rotations and cannot be discretized here.
        if (op.getInQubits().size() != 1 || !op.getInCtrlQubits().empty() ||
            op.getParams().size() != 1) {
            return failure();
        }

        // Directly grab the SSA value of the qubit. No need to look up ExtractOps.
        Value qbitOperand = op.getInQubits()[0];
        Value angle = op.getParams()[0];

        ModuleOp mod = op->getParentOfType<ModuleOp>();
        Location loc = op.getLoc();

        // RZ(theta)^dagger = RZ(-theta) and PhaseShift(phi)^dagger = PhaseShift(-phi).
        if (op.getAdjoint()) {
            angle = arith::NegFOp::create(rewriter, loc, angle);
        }

        func::FuncOp decompFunc =
            getOrCreateDecompositionFunc(mod, rewriter, epsilon, pprBasis, method);

        // Call the function using the qubit directly
        auto callDecompOp =
            func::CallOp::create(rewriter, loc, decompFunc, ValueRange{qbitOperand, angle});

        Value finalQbitResult = callDecompOp->getResult(0);

        if (isPhaseShift) {
            // PhaseShift(phi) = RZ(phi) * GlobalPhase(-phi/2)
            Value c2 = arith::ConstantOp::create(rewriter, loc, rewriter.getF64FloatAttr(2.0));
            Value halfAngle = arith::DivFOp::create(rewriter, loc, angle, c2);
            Value negHalfAngle = arith::NegFOp::create(rewriter, loc, halfAngle);
            GlobalPhaseOp::create(rewriter, loc, negHalfAngle);
        }

        // Replace the RZ/PhaseShift op with the resulting qubit
        rewriter.replaceOp(op, finalQbitResult);
        return success();
    }
};

// --- Rewrite Pattern for PPRotationArbitraryOp ---

struct DecomposePPRArbitraryOpPattern
    : public OpRewritePattern<catalyst::pbc::PPRotationArbitraryOp> {
    using OpRewritePattern<catalyst::pbc::PPRotationArbitraryOp>::OpRewritePattern;

    const double epsilon;
    const bool pprBasis;
    const GridsynthMethod method;

    DecomposePPRArbitraryOpPattern(MLIRContext *context, double epsilon, bool pprBasis,
                                   GridsynthMethod method)
        : OpRewritePattern<catalyst::pbc::PPRotationArbitraryOp>(context), epsilon(epsilon),
          pprBasis(pprBasis), method(method) {}

    LogicalResult matchAndRewrite(catalyst::pbc::PPRotationArbitraryOp op,
                                  PatternRewriter &rewriter) const override {
        if (op.getPauliProduct() != rewriter.getStrArrayAttr({"Z"})) {
            return failure();
        }

        if (op.getCondition()) {
            return failure();
        }

        Value qbitOperand = op.getInQubits()[0];
        Value angle = op.getArbitraryAngle();

        ModuleOp mod = op->getParentOfType<ModuleOp>();
        Location loc = op.getLoc();

        // PPR(theta, Z) = exp(-i * theta * Z)
        // RZ(phi)       = exp(-i * phi/2 * Z)
        // phi = 2 * theta
        Value cMinus2 = arith::ConstantOp::create(rewriter, loc, rewriter.getF64FloatAttr(2.0));
        Value rzAngle = arith::MulFOp::create(rewriter, loc, angle, cMinus2);

        func::FuncOp decompFunc =
            getOrCreateDecompositionFunc(mod, rewriter, epsilon, pprBasis, method);

        auto callDecompOp =
            func::CallOp::create(rewriter, loc, decompFunc, ValueRange{qbitOperand, rzAngle});

        rewriter.replaceOp(op, callDecompOp->getResult(0));
        return success();
    }
};

// --- Catalytic synthesis
// --------------------------------------------------------------------------

// Gates of catalytic protocols, the runtime's `GATES` in
// runtime/lib/RSDecompRuntime/CatalyticLibrary.hpp, in order. Qubit indices: 0 the target, 1 the
// scratch qubit, 2 to 4 the catalysts Gamma_3, B+ and B-. Protocols with Gamma_3 only use the
// first 18 gates.
struct CatalyticGate {
    StringRef name;
    bool adjoint;
    int q0;
    int q1; // target of a CY, -1 otherwise
};
constexpr CatalyticGate catalyticGates[] = {
    {"T", false, 0, -1},        {"T", true, 0, -1},         {"S", false, 0, -1},
    {"S", true, 0, -1},         {"PauliZ", false, 0, -1},   {"Hadamard", false, 1, -1},
    {"S", false, 1, -1},        {"S", true, 1, -1},         {"T", false, 1, -1},
    {"T", true, 1, -1},         {"PauliX", false, 1, -1},   {"PauliZ", false, 1, -1},
    {"CY", false, 0, 1},        {"CY", false, 0, 2},        {"CY", false, 1, 2},
    {"Hadamard", false, 2, -1}, {"T", false, 2, -1},        {"T", true, 2, -1},
    {"CY", false, 0, 3},        {"CY", false, 0, 4},        {"CY", false, 1, 3},
    {"CY", false, 1, 4},        {"Hadamard", false, 3, -1}, {"S", false, 3, -1},
    {"S", true, 3, -1},         {"T", false, 3, -1},        {"T", true, 3, -1},
    {"Hadamard", false, 4, -1}, {"S", false, 4, -1},        {"S", true, 4, -1},
    {"T", false, 4, -1},        {"T", true, 4, -1},
};
constexpr int64_t catalyticTCases[] = {0, 1, 8, 9, 16, 17, 25, 26, 30, 31};

/**
 * @brief Statistics of the protocols returned by the runtime, used as resource-analysis hints.
 *
 * Fitted over 40 uniformly random angles at each of 15 epsilons, log-spaced in [1e-10, 1e-3].
 * `stepCost` holds the gates per protocol step: the linear fits of the T and other gates per
 * rotation, divided by the expected number of steps per rotation, `numSteps`. `measuredShare` is
 * the share of the steps that measure the scratch qubit.
 */
struct CatalyticStatistics {
    SequenceStatistics stepCost;
    double numSteps;
    double measuredShare;
};
constexpr double singleCatalystCaseFrequencies[] = {0.0292, 0.0038, 0.0093, 0.0000, 0.0097, 0.3106,
                                                    0.1980, 0.0655, 0.4224, 0.0206, 0.0043, 0.0741,
                                                    0.0889, 0.0194, 0.1403, 0.0799, 0.2464, 0.2776};
constexpr double catalystsCaseFrequencies[] = {
    0.0306, 0.0037, 0.0162, 0.0000, 0.0129, 0.2595, 0.1683, 0.0529, 0.3194, 0.0123, 0.0030,
    0.0714, 0.0917, 0.0186, 0.0824, 0.0505, 0.1603, 0.1549, 0.0042, 0.0065, 0.0246, 0.0263,
    0.0401, 0.0144, 0.0113, 0.0860, 0.0662, 0.0411, 0.0022, 0.0020, 0.0721, 0.0944};
static_assert(std::size(singleCatalystCaseFrequencies) == 18);
static_assert(std::size(catalystsCaseFrequencies) == std::size(catalyticGates));
constexpr CatalyticStatistics singleCatalystStatistics{
    {0.2392, -0.2555, 0.6518, 2.0305, singleCatalystCaseFrequencies}, 1.4409, 0.7156};
constexpr CatalyticStatistics catalystsStatistics{
    {0.2298, -0.1443, 0.6778, 0.3983, catalystsCaseFrequencies}, 1.3462, 0.6892};

int numCatalysts(GridsynthMethod method) { return method == GridsynthMethod::Catalysts ? 3 : 1; }

/**
 * @brief Apply one catalytic gate to qubit references, as a custom gate or as PPRs.
 *
 * The PPR forms differ from the gates by global phases, which the runtime includes in the phase
 * it returns for the PPR basis.
 */
void applyCatalyticGate(OpBuilder &builder, Location loc, const CatalyticGate &gate,
                        ArrayRef<Value> qubits, bool pprBasis) {
    Value q0 = qubits[gate.q0];
    if (!pprBasis) {
        SmallVector<Value> targets = {q0};
        if (gate.q1 >= 0) {
            targets.push_back(qubits[gate.q1]);
        }
        qref::CustomOp::create(builder, loc, /*params=*/ValueRange{}, targets, gate.name,
                               gate.adjoint, /*ctrl_qubits=*/ValueRange{},
                               /*ctrl_values=*/ValueRange{});
        return;
    }
    auto ppr = [&](ArrayRef<StringRef> pauli, int8_t kind, ValueRange targets) {
        auto kindAttr = builder.getIntegerAttr(builder.getIntegerType(8, /*isSigned=*/true), kind);
        pbc::RefPPRotationOp::create(builder, loc, builder.getStrArrayAttr(pauli), kindAttr,
                                     targets, Value());
    };
    const int8_t sign = gate.adjoint ? -1 : 1;
    if (gate.name == "T") {
        ppr(zPauli, 8 * sign, q0);
    } else if (gate.name == "S") {
        ppr(zPauli, 4 * sign, q0);
    } else if (gate.name == "PauliZ") {
        ppr(zPauli, 2, q0);
    } else if (gate.name == "PauliX") {
        ppr(xPauli, 2, q0);
    } else if (gate.name == "Hadamard") {
        // H = i Yπ/4 · Zπ/2
        ppr(zPauli, 2, q0);
        ppr(yPauli, 4, q0);
    } else {
        // CY = (Z ⊗ Y)π/4 · (Z ⊗ 1)−π/4 · (1 ⊗ Y)−π/4, as in `applyCY`.
        Value q1 = qubits[gate.q1];
        ppr(zyPauli, 4, ValueRange{q0, q1});
        ppr(zPauli, -4, q0);
        ppr(yPauli, -4, q1);
    }
}

/**
 * @brief Measure a qubit reference in the Z basis, with a PPM in the PPR basis.
 */
Value measureZ(OpBuilder &builder, Location loc, Value qubit, bool pprBasis) {
    Type i1Type = builder.getI1Type();
    if (pprBasis) {
        return pbc::RefPPMeasurementOp::create(builder, loc, i1Type,
                                               builder.getStrArrayAttr(zPauli), UnitAttr(),
                                               ValueRange{qubit})
            .getMres();
    }
    return qref::MeasureOp::create(builder, loc, i1Type, qubit, IntegerAttr()).getMres();
}

/**
 * @brief Get or create the catalytic decomposition function in reference semantics,
 * (target, angle, catalysts...) -> ().
 *
 * It runs the protocol the runtime compiles for RZ(angle): starting at node 0, each iteration
 * draws a sample selecting one of the node's steps, applies its gates to the target, a fresh
 * scratch qubit and the catalysts, measures the scratch if the step does, and continues with the
 * node of the outcome until the runtime returns -1. The global phases of the steps are applied at
 * the end.
 */
func::FuncOp getOrCreateCatalyticFunc(ModuleOp module, PatternRewriter &builder, double epsilon,
                                      bool pprBasis, GridsynthMethod method) {
    std::string funcName = method == GridsynthMethod::Catalysts
                               ? "__catalyst_decompose_RZ_catalysts"
                               : "__catalyst_decompose_RZ_single_catalyst";
    if (pprBasis) {
        funcName += "_ppr_basis";
    }
    if (auto func = module.lookupSymbol<func::FuncOp>(funcName)) {
        return func;
    }
    Type bitType = qref::QubitType::get(builder.getContext());
    Type f64Type = builder.getF64Type();
    Type i64Type = builder.getI64Type();
    Type i1Type = builder.getI1Type();
    Type indexType = builder.getIndexType();
    const int cats = numCatalysts(method);

    SmallVector<Type> argTypes = {bitType, f64Type};
    argTypes.append(cats, bitType);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(module.getBody());
    Location loc = module.getLoc();
    auto func = func::FuncOp::create(builder, loc, funcName, builder.getFunctionType(argTypes, {}));
    func.setPrivate();
    Block *entry = func.addEntryBlock();
    builder.setInsertionPointToStart(entry);

    // The runtime functions of runtime/lib/RSDecompRuntime/CatalyticSynth.hpp.
    auto declare = [&](StringRef name, ArrayRef<Type> inputs, ArrayRef<Type> results) {
        return catalyst::ensureFunctionDeclaration<func::FuncOp>(
            builder, func, name, builder.getFunctionType(inputs, results));
    };
    auto memrefType = MemRefType::get({ShapedType::kDynamic}, indexType);
    SmallVector<Type> stepArgs = {f64Type, f64Type, i64Type, i64Type, f64Type};
    auto getSize = declare("rs_catalytic_get_size", stepArgs, {indexType});
    SmallVector<Type> gatesArgs = {memrefType};
    gatesArgs.append(stepArgs.begin(), stepArgs.end());
    auto getGates = declare("rs_catalytic_get_gates", gatesArgs, {});
    auto getPhase = declare("rs_catalytic_get_phase",
                            {f64Type, f64Type, i64Type, i1Type, i64Type, f64Type}, {f64Type});
    auto measures = declare("rs_catalytic_measures", stepArgs, {i64Type});
    SmallVector<Type> nextArgs(stepArgs);
    nextArgs.push_back(i1Type);
    auto next = declare("rs_catalytic_next", nextArgs, {i64Type});
    auto random = declare("__catalyst__rt__random_double", {}, {f64Type});

    Value target = entry->getArgument(0);
    Value angle = entry->getArgument(1);
    SmallVector<Value> catalysts(entry->getArguments().drop_front(2));
    Value epsVal = arith::ConstantOp::create(builder, loc, builder.getF64FloatAttr(epsilon));
    Value variant = arith::ConstantOp::create(builder, loc, builder.getI64IntegerAttr(cats));
    Value pprVal = arith::ConstantOp::create(builder, loc, builder.getBoolAttr(pprBasis));
    Value zeroI64 = arith::ConstantOp::create(builder, loc, builder.getI64IntegerAttr(0));
    Value zeroF64 = arith::ConstantOp::create(builder, loc, builder.getF64FloatAttr(0.0));

    const CatalyticStatistics &stats =
        method == GridsynthMethod::Catalysts ? catalystsStatistics : singleCatalystStatistics;
    auto whileOp = scf::WhileOp::create(builder, loc, TypeRange{i64Type, f64Type},
                                        ValueRange{zeroI64, zeroF64});
    whileOp->setAttr(catalyst::EstimatedIterationsAttrName,
                     builder.getF64FloatAttr(stats.numSteps));
    {
        Block *before =
            builder.createBlock(&whileOp.getBefore(), {}, {i64Type, f64Type}, {loc, loc});
        builder.setInsertionPointToStart(before);
        Value running = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sge,
                                              before->getArgument(0), zeroI64);
        scf::ConditionOp::create(builder, loc, running, before->getArguments());
    }
    {
        Block *after = builder.createBlock(&whileOp.getAfter(), {}, {i64Type, f64Type}, {loc, loc});
        builder.setInsertionPointToStart(after);
        Value node = after->getArgument(0);
        Value phase = after->getArgument(1);
        Value sample = func::CallOp::create(builder, loc, random, ValueRange{})->getResult(0);
        SmallVector<Value> args = {angle, epsVal, variant, node, sample};
        Value numGates = func::CallOp::create(builder, loc, getSize, args)->getResult(0);
        Value gates = memref::AllocOp::create(builder, loc, memrefType, numGates);
        SmallVector<Value> gatesCallArgs = {gates};
        gatesCallArgs.append(args.begin(), args.end());
        func::CallOp::create(builder, loc, getGates, gatesCallArgs);
        Value stepPhase =
            func::CallOp::create(builder, loc, getPhase,
                                 ValueRange{angle, epsVal, variant, pprVal, node, sample})
                ->getResult(0);

        Value scratch = qref::AllocQubitOp::create(builder, loc);
        SmallVector<Value> qubits = {target, scratch};
        qubits.append(catalysts.begin(), catalysts.end());

        Value c0 = arith::ConstantIndexOp::create(builder, loc, 0);
        Value c1 = arith::ConstantIndexOp::create(builder, loc, 1);
        auto forOp = scf::ForOp::create(builder, loc, c0, numGates, c1);
        {
            OpBuilder::InsertionGuard loopGuard(builder);
            builder.setInsertionPointToStart(forOp.getBody());
            Value gate =
                memref::LoadOp::create(builder, loc, gates, ValueRange{forOp.getInductionVar()});
            const auto numCases = static_cast<int64_t>(stats.stepCost.caseFrequencies.size());
            auto switchOp = scf::IndexSwitchOp::create(
                builder, loc, TypeRange{}, gate,
                builder.getDenseI64ArrayAttr(llvm::to_vector(llvm::seq<int64_t>(0, numCases))),
                numCases);
            for (int64_t i = 0; i < numCases; i++) {
                builder.createBlock(&switchOp.getCaseRegions()[i]);
                applyCatalyticGate(builder, loc, catalyticGates[i], qubits, pprBasis);
                scf::YieldOp::create(builder, loc);
            }
            builder.createBlock(&switchOp.getDefaultRegion());
            scf::YieldOp::create(builder, loc);
            setResourceHints(builder, forOp, switchOp, stats.stepCost, catalyticTCases, epsilon);
        }
        memref::DeallocOp::create(builder, loc, gates);

        Value measuresVal = func::CallOp::create(builder, loc, measures, args)->getResult(0);
        Value doMeasure =
            arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne, measuresVal, zeroI64);
        auto ifOp = scf::IfOp::create(builder, loc, TypeRange{i1Type}, doMeasure,
                                      /*addThenBlock=*/true, /*addElseBlock=*/true);
        ifOp->setAttr(catalyst::EstimatedProbabilityAttrName,
                      builder.getF64FloatAttr(stats.measuredShare));
        {
            OpBuilder::InsertionGuard ifGuard(builder);
            builder.setInsertionPointToStart(ifOp.thenBlock());
            scf::YieldOp::create(builder, loc, measureZ(builder, loc, scratch, pprBasis));
            builder.setInsertionPointToStart(ifOp.elseBlock());
            Value noOutcome = arith::ConstantOp::create(builder, loc, builder.getBoolAttr(false));
            scf::YieldOp::create(builder, loc, noOutcome);
        }
        // A measured scratch is disentangled, so it is released without a reset.
        qref::DeallocQubitOp::create(builder, loc, scratch);

        SmallVector<Value> nextCallArgs(args);
        nextCallArgs.push_back(ifOp.getResult(0));
        Value nextNode = func::CallOp::create(builder, loc, next, nextCallArgs)->getResult(0);
        Value newPhase = arith::AddFOp::create(builder, loc, phase, stepPhase);
        scf::YieldOp::create(builder, loc, ValueRange{nextNode, newPhase});
    }
    builder.setInsertionPointAfter(whileOp);
    qref::GlobalPhaseOp::create(builder, loc, whileOp.getResult(1), UnitAttr(), ValueRange{},
                                ValueRange{});
    func::ReturnOp::create(builder, loc);
    return func;
}

bool isRotation(qref::CustomOp op) {
    return op.getGateName() == "RZ" || op.getGateName() == "PhaseShift";
}

} // anonymous namespace

namespace catalyst {
namespace quantum {

void populateGridsynthPatterns(RewritePatternSet &patterns, double epsilon, bool pprBasis,
                               GridsynthMethod method) {
    patterns.add<DecomposeCustomOpPattern>(patterns.getContext(), epsilon, pprBasis, method);
    patterns.add<DecomposePPRArbitraryOpPattern>(patterns.getContext(), epsilon, pprBasis, method);
}

bool isCatalyticGridsynthMethod(GridsynthMethod method) {
    return method == GridsynthMethod::Catalysts || method == GridsynthMethod::SingleCatalyst;
}

LogicalResult applyCatalyticGridsynth(ModuleOp module, double epsilon, bool pprBasis,
                                      GridsynthMethod method) {
    MLIRContext *ctx = module.getContext();
    PatternRewriter builder(ctx);

    // Functions with rotations, directly or through the functions they call.
    SmallVector<qref::CustomOp> rotations;
    llvm::SetVector<func::FuncOp> withRotations;
    bool controlled = false;
    module.walk([&](qref::CustomOp op) {
        if (!isRotation(op)) {
            return;
        }
        if (!op.getCtrlQubits().empty()) {
            op.emitError("Unsupported controlled gate for gridsynth. Only single-qubit RZ and "
                         "PhaseShift gates can be discretized.");
            controlled = true;
            return;
        }
        rotations.push_back(op);
        withRotations.insert(op->getParentOfType<func::FuncOp>());
    });
    if (controlled) {
        return failure();
    }
    if (withRotations.empty()) {
        return success();
    }
    SymbolTableCollection symbolTables;
    for (bool changed = true; changed;) {
        changed = false;
        module.walk([&](func::CallOp call) {
            auto callee =
                symbolTables.lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
            auto caller = call->getParentOfType<func::FuncOp>();
            if (callee && caller && withRotations.contains(callee) &&
                !withRotations.contains(caller)) {
                withRotations.insert(caller);
                changed = true;
            }
        });
    }

    const int cats = numCatalysts(method);
    // The catalysts RY(beta)|0>: Gamma_3 with the Bloch vector (sqrt(2), 0, 1) / sqrt(3), and B+-,
    // the real eigenvectors of T H T^3 H T and T H T H T (`catalyst_state` in the runtime).
    constexpr double catalystAngles[3] = {0.9553166181245093, -1.8557204534169591,
                                          -2.611689863840867};
    Type bitType = qref::QubitType::get(ctx);

    // The catalysts of each function: prepared once in a qnode, arguments of a subroutine.
    llvm::DenseMap<func::FuncOp, SmallVector<Value>> catalystsOf;
    for (func::FuncOp func : withRotations) {
        if (func.isExternal()) {
            continue;
        }
        Block &entry = func.getBody().front();
        SmallVector<Value> catalysts;
        if (func->hasAttr("quantum.node")) {
            // After the device is initialized, and released before the device is.
            builder.setInsertionPointToStart(&entry);
            for (Operation &op : entry) {
                if (isa<DeviceInitOp>(op)) {
                    builder.setInsertionPointAfter(&op);
                }
            }
            for (int i = 0; i < cats; i++) {
                // RY(beta)|0> = S H RZ(beta) H |0>. The gridsynth pass discretizes this RZ with
                // mixed fallback synthesis, since the catalysts are not available yet.
                Location loc = func.getLoc();
                Value catalyst = qref::AllocQubitOp::create(builder, loc);
                Value beta = arith::ConstantOp::create(builder, loc,
                                                       builder.getF64FloatAttr(catalystAngles[i]));
                auto gate = [&](StringRef name, ValueRange params) {
                    qref::CustomOp::create(builder, loc, params, ValueRange{catalyst}, name,
                                           /*adjoint=*/false, /*ctrl_qubits=*/ValueRange{},
                                           /*ctrl_values=*/ValueRange{});
                };
                gate("Hadamard", {});
                gate("RZ", beta);
                gate("Hadamard", {});
                gate("S", {});
                catalysts.push_back(catalyst);
            }
            // Released before the terminal measurements, which act on the device's qubits.
            Operation *release = entry.getTerminator();
            for (Operation &op : entry) {
                if (isa<qref::ComputationalBasisOp, qref::NamedObsOp, qref::HermitianOp,
                        TerminalMeasurement, DeviceReleaseOp>(op)) {
                    release = &op;
                    break;
                }
            }
            // The catalysts are prepared approximately, so they end up slightly entangled with the
            // data. Measuring them before the release is the same as discarding them. B+- have a
            // negative |1> amplitude, which outcome 1 leaves as a global phase -1 on the data.
            builder.setInsertionPoint(release);
            Location loc = func.getLoc();
            for (auto [catalyst, angle] : llvm::zip(catalysts, catalystAngles)) {
                Value outcome = measureZ(builder, loc, catalyst, pprBasis);
                if (angle < 0) {
                    Value pi =
                        arith::ConstantOp::create(builder, loc, builder.getF64FloatAttr(M_PI));
                    Value zero =
                        arith::ConstantOp::create(builder, loc, builder.getF64FloatAttr(0));
                    Value phase = arith::SelectOp::create(builder, loc, outcome, pi, zero);
                    qref::GlobalPhaseOp::create(builder, loc, phase, UnitAttr(), ValueRange{},
                                                ValueRange{});
                }
                qref::DeallocQubitOp::create(builder, loc, catalyst);
            }
        } else {
            const unsigned first = func.getNumArguments();
            for (int i = 0; i < cats; i++) {
                if (failed(func.insertArgument(first + i, bitType, {}, func.getLoc()))) {
                    return failure();
                }
                catalysts.push_back(func.getArgument(first + i));
            }
        }
        catalystsOf[func] = std::move(catalysts);
    }

    // Pass the catalysts to the subroutines that need them.
    SmallVector<func::CallOp> calls;
    module.walk([&](func::CallOp call) { calls.push_back(call); });
    for (func::CallOp call : calls) {
        auto callee =
            symbolTables.lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
        if (!callee || !withRotations.contains(callee) || callee->hasAttr("quantum.node") ||
            callee.isExternal()) {
            continue;
        }
        auto caller = call->getParentOfType<func::FuncOp>();
        SmallVector<Value> operands(call.getOperands());
        llvm::append_range(operands, catalystsOf[caller]);
        builder.setInsertionPoint(call);
        auto newCall = func::CallOp::create(builder, call.getLoc(), callee, operands);
        call->replaceAllUsesWith(newCall.getResults());
        call->erase();
    }

    // Replace the rotations by calls to the decomposition function.
    func::FuncOp decomposition =
        getOrCreateCatalyticFunc(module, builder, epsilon, pprBasis, method);
    for (qref::CustomOp op : rotations) {
        auto func = op->getParentOfType<func::FuncOp>();
        Location loc = op.getLoc();
        builder.setInsertionPoint(op);
        Value angle = op.getParams()[0];
        // RZ(theta)^dagger = RZ(-theta) and PhaseShift(phi)^dagger = PhaseShift(-phi).
        if (op.getAdjoint()) {
            angle = arith::NegFOp::create(builder, loc, angle);
        }
        SmallVector<Value> operands = {op.getQubits()[0], angle};
        llvm::append_range(operands, catalystsOf[func]);
        func::CallOp::create(builder, loc, decomposition, operands);
        if (op.getGateName() == "PhaseShift") {
            // PhaseShift(phi) = RZ(phi) * GlobalPhase(-phi/2)
            Value half = arith::ConstantOp::create(builder, loc, builder.getF64FloatAttr(-0.5));
            Value phase = arith::MulFOp::create(builder, loc, angle, half);
            qref::GlobalPhaseOp::create(builder, loc, phase, UnitAttr(), ValueRange{},
                                        ValueRange{});
        }
        op.erase();
    }
    return success();
}

} // namespace quantum
} // namespace catalyst
