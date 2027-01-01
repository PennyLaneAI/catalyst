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
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"

#include "Catalyst/Analysis/ResourceEffect.h"
#include "Catalyst/IR/CatalystDialect.h"
#include "Catalyst/Utils/EnsureFunctionDeclaration.h"
#include "PBC/IR/PBCOps.h"
#include "Quantum/IR/QuantumOps.h"
#include "Quantum/Transforms/Patterns.h"

using namespace mlir;
using namespace catalyst::quantum;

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

const StringRef gates0[] = {"T"};
const StringRef gates1[] = {"Hadamard", "T"};
const StringRef gates2[] = {"S", "Hadamard", "T"};
const StringRef gates3[] = {"Identity"};
const StringRef gates4[] = {"PauliX"};
const StringRef gates5[] = {"PauliY"};
const StringRef gates6[] = {"PauliZ"};
const StringRef gates7[] = {"Hadamard"};
const StringRef gates8[] = {"S"}; // Used for both Case 8 and 9
const StringRef gatesDefault[] = {"Identity"};

const std::pair<ArrayRef<StringRef>, bool> cliffordTCaseConfigs[] = {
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

/**
 * @brief Populates the scf.index_switch op for the Clifford+T basis.
 */
void populateCliffordTSwitchCases(PatternRewriter &rewriter, Location loc,
                                  scf::IndexSwitchOp switchOp, Value qbitIn) {
    ArrayRef<std::pair<ArrayRef<StringRef>, bool>> caseConfigs = cliffordTCaseConfigs;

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
    Value qbitDefault = createGateChain(rewriter, loc, qbitIn, gatesDefault, /*isAdjoint=*/false);
    scf::YieldOp::create(rewriter, loc, qbitDefault);
}

struct PPRConfig {
    bool isIdentity;
    ArrayRef<StringRef> pauli;
    int8_t n;       // The denominator (2, 4, 8)
    bool isAdjoint; // True if adjX, adjY, etc.
};

/**
 * @brief The cases of the scf.index_switch op for the PPR-Basis, in the order of the enum (I,
 * X2...adjZ8).
 *
 * If `conjugateByY`, every case applies C† P C instead of P, for the Clifford C = (Y)−π/4. This
 * maps X(k) to Z(−k), Z(k) to X(k), and leaves Y(k) unchanged.
 */
SmallVector<PPRConfig> getPPRCaseConfigs(bool conjugateByY) {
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
    return caseConfigs;
}

/**
 * @brief Populates the scf.index_switch op for the PPR-Basis.
 * Maps the new enum (I, X2...adjZ8) to PPRotationOps, conjugated by (Y)−π/4 if `conjugateByY`
 * (see `getPPRCaseConfigs`).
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

    SmallVector<PPRConfig> caseConfigs = getPPRCaseConfigs(conjugateByY);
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
static_assert(std::size(cliffordTCaseConfigs) == numCliffordTCases);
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

struct SequenceHints {
    double iterations;
    SmallVector<double> probabilities;
};

/**
 * @brief The expected trip count of the decomposition loop and the probability of each case.
 */
SequenceHints getSequenceHints(const SequenceStatistics &stats, bool pprBasis, double epsilon) {
    ArrayRef<int64_t> tCases =
        pprBasis ? ArrayRef<int64_t>(pprTCases) : ArrayRef<int64_t>(cliffordTTCases);
    double logInverseEpsilon = std::log2(1 / epsilon);
    double numT = std::max(stats.tSlope * logInverseEpsilon + stats.tOffset, 0.0);
    double numOther = std::max(stats.otherSlope * logInverseEpsilon + stats.otherOffset, 0.0);
    double total = std::max(numT + numOther, 1.0);

    double tFrequencySum = 0.0;
    double otherFrequencySum = 0.0;
    for (auto [caseIndex, frequency] : llvm::enumerate(stats.caseFrequencies)) {
        (llvm::is_contained(tCases, caseIndex) ? tFrequencySum : otherFrequencySum) += frequency;
    }
    auto groupShare = [](double count, double frequencySum) {
        return frequencySum > 0.0 ? count / frequencySum : 0.0;
    };
    SequenceHints hints{total, {}};
    for (auto [caseIndex, frequency] : llvm::enumerate(stats.caseFrequencies)) {
        double share = llvm::is_contained(tCases, caseIndex)
                           ? groupShare(numT, tFrequencySum)
                           : groupShare(numOther, otherFrequencySum);
        hints.probabilities.push_back(share * frequency / total);
    }
    return hints;
}

/**
 * @brief Attach the expected trip count and case probabilities to the decomposition loop.
 */
void setResourceHints(PatternRewriter &rewriter, scf::ForOp forOp, scf::IndexSwitchOp switchOp,
                      const SequenceStatistics &stats, bool pprBasis, double epsilon) {
    assert(stats.caseFrequencies.size() == switchOp.getCases().size() &&
           "Mismatch in case frequencies and case values");
    SequenceHints hints = getSequenceHints(stats, pprBasis, epsilon);
    forOp->setAttr(catalyst::EstimatedIterationsAttrName,
                   rewriter.getF64FloatAttr(hints.iterations));
    SmallVector<Attribute> probabilities;
    for (double probability : hints.probabilities) {
        probabilities.push_back(rewriter.getF64FloatAttr(probability));
    }
    switchOp->setAttr(catalyst::EstimatedProbabilitiesAttrName,
                      rewriter.getArrayAttr(probabilities));
}

/**
 * @brief Add the expected gates of one gate sequence, scaled by `scale`, as the resource analysis
 * estimates them from the hints of the decomposition loop.
 */
void addExpectedSequence(catalyst::Substitution &substitution, MLIRContext *ctx,
                         const SequenceStatistics &stats, bool pprBasis, double epsilon,
                         double scale = 1.0, bool conjugateByY = false) {
    SequenceHints hints = getSequenceHints(stats, pprBasis, epsilon);
    if (pprBasis) {
        for (auto [config, probability] :
             llvm::zip(getPPRCaseConfigs(conjugateByY), hints.probabilities)) {
            if (config.isIdentity) {
                continue;
            }
            std::string pauliWord;
            for (StringRef pauli : config.pauli) {
                pauliWord += pauli;
            }
            substitution.ops.push_back(
                {catalyst::getPauliSpecialization(
                     ctx, ("PPR-pi/" + Twine(static_cast<int>(config.n))).str(), pauliWord),
                 scale * hints.iterations * probability, /*decomposable=*/false});
        }
        return;
    }
    auto addGate = [&](StringRef gate, bool adjoint, double probability) {
        substitution.ops.push_back(
            {catalyst::getGateSpecialization(ctx, gate, /*numWires=*/1, /*numParams=*/0, adjoint),
             scale * hints.iterations * probability, /*decomposable=*/true});
    };
    double sumProbability = 0.0;
    for (auto [config, probability] : llvm::zip(cliffordTCaseConfigs, hints.probabilities)) {
        for (StringRef gate : config.first) {
            addGate(gate, config.second, probability);
        }
        sumProbability += probability;
    }
    for (StringRef gate : gatesDefault) {
        addGate(gate, /*adjoint=*/false, std::clamp(1.0 - sumProbability, 0.0, 1.0));
    }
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
        setResourceHints(rewriter, forOp, switchOp, stats, pprBasis, epsilon);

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

} // anonymous namespace

namespace catalyst {
namespace quantum {

void populateGridsynthPatterns(RewritePatternSet &patterns, double epsilon, bool pprBasis,
                               GridsynthMethod method) {
    patterns.add<DecomposeCustomOpPattern>(patterns.getContext(), epsilon, pprBasis, method);
    patterns.add<DecomposePPRArbitraryOpPattern>(patterns.getContext(), epsilon, pprBasis, method);
}

std::optional<catalyst::Substitution> getGridsynthSubstitution(OpSpecializationAttr rotation,
                                                               double epsilon, bool pprBasis,
                                                               GridsynthMethod method) {
    // The rotations that the patterns decompose: uncontrolled single-qubit RZ and PhaseShift, and
    // Z rotations by an arbitrary angle. The pattern keeps conditional PPRs, which have the same
    // specialization, so they are counted as decomposed.
    StringRef name = rotation.getName().getValue();
    auto pauliWord = rotation.getStaticData().getAs<StringAttr>("pauli_word");
    bool isPhaseShift = name == "PhaseShift";
    bool isGate = (name == "RZ" || isPhaseShift) && rotation.getNumCtrls() == 0 &&
                  rotation.getNumBaseWires() == 1 && rotation.getDynamicShape().size() == 1;
    bool isPPR = name == "PPR-Phi" && pauliWord && pauliWord.getValue() == "Z";
    if (!isGate && !isPPR) {
        return std::nullopt;
    }

    // The decomposition function applies the global phase of the sequence, and the pattern of
    // PhaseShift another one.
    MLIRContext *ctx = rotation.getContext();
    catalyst::Substitution substitution{{{catalyst::getGlobalPhaseSpecialization(ctx),
                                          isPhaseShift ? 2.0 : 1.0, /*decomposable=*/true}}};
    if (method != GridsynthMethod::MixedFallback) {
        addExpectedSequence(substitution, ctx, getSequenceStatistics(pprBasis, method), pprBasis,
                            epsilon);
        return substitution;
    }

    // `buildMixedFallback`: an ancilla rotated between two CY gates, or (Z ⊗ Y) rotations in the
    // PPR basis, and measured, and the recovery sequence on failure.
    if (pprBasis) {
        substitution.ops.append(
            {{catalyst::getPauliSpecialization(ctx, "PPR-pi/4", "ZY"), 2, /*decomposable=*/false},
             {catalyst::getPauliSpecialization(ctx, "PPM", "Z"), 1, /*decomposable=*/false}});
    } else {
        substitution.ops.append(
            {{catalyst::getGateSpecialization(ctx, "CY", 2), 2, /*decomposable=*/true},
             {OpSpecializationAttr::get(ctx, "MidCircuitMeasure", {}, {{"wires", 1}}), 1,
              /*decomposable=*/false}});
    }
    addExpectedSequence(substitution, ctx,
                        pprBasis ? fallbackProjectivePPRStatistics
                                 : fallbackProjectiveCliffordTStatistics,
                        pprBasis, epsilon, /*scale=*/1.0, /*conjugateByY=*/pprBasis);
    addExpectedSequence(substitution, ctx,
                        pprBasis ? fallbackRecoveryPPRStatistics
                                 : fallbackRecoveryCliffordTStatistics,
                        pprBasis, epsilon, fallbackFailureProbability);
    substitution.numAllocQubits = 1;
    return substitution;
}

} // namespace quantum
} // namespace catalyst
