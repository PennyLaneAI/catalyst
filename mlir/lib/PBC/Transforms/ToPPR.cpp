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

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLForwardCompat.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/Twine.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

#include "Catalyst/Analysis/ResourceEffect.h"
#include "Catalyst/Utils/ConstantResolve.h"
#include "PBC/IR/PBCOps.h"
#include "PBC/Transforms/Patterns.h"
#include "Quantum/IR/QuantumInterfaces.h"
#include "Quantum/IR/QuantumOps.h"
#include "Quantum/IR/QuantumTypes.h"

using namespace mlir;
using namespace catalyst;
using namespace catalyst::quantum;
using namespace catalyst::pbc;

namespace {

//===----------------------------------------------------------------------===//
//                       Helper functions
//===----------------------------------------------------------------------===//

enum class GateEnum {
    H,
    S,
    T,
    CNOT,
    CY,
    CZ,
    X,
    Y,
    Z,
    I,
    RX,
    RY,
    RZ,
    IsingXX,
    IsingYY,
    IsingZZ,
    Unknown
};

// Hash gate name to GateEnum
GateEnum hashGate(StringRef gateName) {
    if (gateName == "H" || gateName == "Hadamard") {
        return GateEnum::H;
    } else if (gateName == "S") {
        return GateEnum::S;
    } else if (gateName == "T") {
        return GateEnum::T;
    } else if (gateName == "CNOT") {
        return GateEnum::CNOT;
    } else if (gateName == "CY") {
        return GateEnum::CY;
    } else if (gateName == "CZ") {
        return GateEnum::CZ;
    } else if (gateName == "PauliX" || gateName == "X") {
        return GateEnum::X;
    } else if (gateName == "PauliY" || gateName == "Y") {
        return GateEnum::Y;
    } else if (gateName == "PauliZ" || gateName == "Z") {
        return GateEnum::Z;
    } else if (gateName == "Identity" || gateName == "I") {
        return GateEnum::I;
    } else if (gateName == "RX") {
        return GateEnum::RX;
    } else if (gateName == "RY") {
        return GateEnum::RY;
    } else if (gateName == "RZ") {
        return GateEnum::RZ;
    } else if (gateName == "IsingXX") {
        return GateEnum::IsingXX;
    } else if (gateName == "IsingYY") {
        return GateEnum::IsingYY;
    } else if (gateName == "IsingZZ") {
        return GateEnum::IsingZZ;
    } else {
        return GateEnum::Unknown;
    }
}

// Structure to define gate conversion rules
struct GateConversion {
    SmallVector<StringRef> pauliOperators;
    int8_t rotationKind;
    GateConversion(SmallVector<StringRef> pauliOperators, int8_t rotationKind)
        : pauliOperators(pauliOperators), rotationKind(rotationKind) {}
    GateConversion() : pauliOperators(), rotationKind(0) {}
};

// Apply adjoint transformation to a gate conversion
// If adjoint attribute is true, invert the sign of rotationKind
void applyAdjointIfNeeded(GateConversion &gateConversion, CustomOp op) {
    if (op.getAdjoint()) {
        gateConversion.rotationKind = -gateConversion.rotationKind;
    }
}

void applyGlobalPhase(Location loc, double phase, ConversionPatternRewriter &rewriter) {
    Value phaseValue = arith::ConstantOp::create(rewriter, loc, rewriter.getF64FloatAttr(phase));
    GlobalPhaseOp::create(rewriter, loc, /*out_ctrl_qubits=*/TypeRange{}, /*params=*/phaseValue,
                          /*adjoint=*/false, /*in_ctrl_qubits*/ ValueRange{},
                          /*in_ctrl_values*/ ValueRange{});
}

// Apply the global phase of the non-adjoint gate, inverting its sign if op is an adjoint
void applyGateGlobalPhase(CustomOp op, double phase, ConversionPatternRewriter &rewriter) {
    applyGlobalPhase(op->getLoc(), op.getAdjoint() ? -phase : phase, rewriter);
}

//===----------------------------------------------------------------------===//
//                       Gate conversion functions
//===----------------------------------------------------------------------===//

// C(P) = G(Angle)
void applySingleQubitConversion(CustomOp op, const ArrayRef<GateConversion> &gateConversions,
                                ConversionPatternRewriter &rewriter) {
    Location loc = op->getLoc();
    ValueRange inQubits = op.getInQubits();
    PPRotationOp pprOp;

    for (auto gateConversion : gateConversions) {
        applyAdjointIfNeeded(gateConversion, op);

        pprOp = PPRotationOp::create(rewriter, loc, gateConversion.pauliOperators,
                                     gateConversion.rotationKind, inQubits);
        inQubits = pprOp.getOutQubits();
    }

    rewriter.replaceOp(op, pprOp.getOutQubits());
}

// Ref: Fig. 5 in [A Game of Surface Codes](https://doi.org/10.22331/q-2019-03-05-128)
// C(P1, P2) = G0 · G1 · G2
// G0 = (P1 ⊗ P2)π/4
// G1 = (P1 ⊗ 1)−π/4
// G2 = (1 ⊗ P2)−π/4
LogicalResult controlledConversion(CustomOp op, StringRef P1, StringRef P2,
                                   ConversionPatternRewriter &rewriter) {
    auto loc = op->getLoc();

    auto g0 = GateConversion({P1, P2}, 4);
    auto g1 = GateConversion({P1}, -4);
    auto g2 = GateConversion({P2}, -4);

    applyAdjointIfNeeded(g0, op);
    applyAdjointIfNeeded(g1, op);
    applyAdjointIfNeeded(g2, op);

    rewriter.setInsertionPoint(op);

    // G0 = (P1 ⊗ P2)π/4
    auto inQubitsValues = op.getInQubits();

    auto G0 =
        PPRotationOp::create(rewriter, loc, g0.pauliOperators, g0.rotationKind, inQubitsValues);

    // G1 = (P1 ⊗ 1)−π/4
    SmallVector<Value> inQubitsValues1{G0.getOutQubits()[0]};

    auto G1 =
        PPRotationOp::create(rewriter, loc, g1.pauliOperators, g1.rotationKind, inQubitsValues1);

    // G2 = (1 ⊗ P2)−π/4
    SmallVector<Value> inQubitsValues2{G0.getOutQubits()[1]};

    auto G2 =
        PPRotationOp::create(rewriter, loc, g2.pauliOperators, g2.rotationKind, inQubitsValues2);

    rewriter.replaceOp(op, {G1.getOutQubits()[0], G2.getOutQubits()[0]});
    return success();
}

// H = (Z · X · Z)π/4
LogicalResult convertHGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    applyGateGlobalPhase(op, -llvm::numbers::pi / 2, rewriter);

    auto Z0 = GateConversion({"Z"}, 4);
    auto X1 = GateConversion({"X"}, 4);
    auto Z2 = GateConversion({"Z"}, 4);
    applySingleQubitConversion(op, {Z0, X1, Z2}, rewriter);
    return success();
}

// S = (Z)π/4
LogicalResult convertSGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    applyGateGlobalPhase(op, -llvm::numbers::pi / 4, rewriter);

    auto gate = GateConversion({"Z"}, 4);
    applySingleQubitConversion(op, {gate}, rewriter);
    return success();
}

// T = (Z)π/8
LogicalResult convertTGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    applyGateGlobalPhase(op, -llvm::numbers::pi / 8, rewriter);

    auto gate = GateConversion({"Z"}, 8);
    applySingleQubitConversion(op, {gate}, rewriter);
    return success();
}

// X = (X)π/2
LogicalResult convertXGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    applyGateGlobalPhase(op, -llvm::numbers::pi / 2, rewriter);

    auto gate = GateConversion({"X"}, 2);
    applySingleQubitConversion(op, {gate}, rewriter);
    return success();
}

// Y = (Y)π/2
LogicalResult convertYGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    applyGateGlobalPhase(op, -llvm::numbers::pi / 2, rewriter);

    auto gate = GateConversion({"Y"}, 2);
    applySingleQubitConversion(op, {gate}, rewriter);
    return success();
}

// Z = (Z)π/2
LogicalResult convertZGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    applyGateGlobalPhase(op, -llvm::numbers::pi / 2, rewriter);

    auto gate = GateConversion({"Z"}, 2);
    applySingleQubitConversion(op, {gate}, rewriter);
    return success();
}

// I = I
LogicalResult convertIGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    rewriter.replaceOp(op, op.getInQubits());
    return success();
}

LogicalResult convertCNOTGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    applyGateGlobalPhase(op, llvm::numbers::pi / 4, rewriter);
    return controlledConversion(op, "Z", "X", rewriter);
}

LogicalResult convertCYGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    applyGateGlobalPhase(op, llvm::numbers::pi / 4, rewriter);
    return controlledConversion(op, "Z", "Y", rewriter);
}

LogicalResult convertCZGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    applyGateGlobalPhase(op, llvm::numbers::pi / 4, rewriter);
    return controlledConversion(op, "Z", "Z", rewriter);
}

// Convert a MeasureOp to a PPMeasurementOp
LogicalResult convertMeasureOpToPPM(MeasureOp op, StringRef axis,
                                    ConversionPatternRewriter &rewriter) {
    auto loc = op.getLoc();

    ArrayAttr pauliProduct = rewriter.getStrArrayAttr({axis});
    auto inQubits = op.getInQubit();

    Type qubitType = op.getOutQubit().getType();
    Type mresType = op.getMres().getType();
    SmallVector<Type> outQubitTypes({qubitType});

    auto ppmOp = PPMeasurementOp::create(rewriter, loc, mresType, outQubitTypes, pauliProduct,
                                         nullptr, inQubits);

    rewriter.replaceOp(op, ppmOp);
    return success();
}

LogicalResult convertRotationLikeGate(Operation *op, Value angleValue, ArrayAttr pauliProduct,
                                      ValueRange inQubits, bool isAdjoint,
                                      ConversionPatternRewriter &rewriter) {
    Location loc = op->getLoc();
    SmallVector<Type> outQubitTypes{inQubits.size(), QubitType::get(rewriter.getContext())};

    std::optional<double> angleOpt = resolveConstant(angleValue);
    if (angleOpt.has_value()) {
        constexpr double PI = llvm::numbers::pi;
        constexpr double SPECIFIC_ANGLES[6] = {PI / 2, PI / 4, PI / 8, -PI / 8, -PI / 4, -PI / 2};
        constexpr int8_t SPECIFIC_DENOMINATORS[6] = {2, 4, 8, -8, -4, -2};
        // We are choosing a very small tolerance to accommodate floating point precision issues.
        // We choose this because it is a few bits away from the precision allowed by float 64
        // and we assume the angles have magnitudes on the order of pi.
        constexpr double TOLERANCE = 1e-12;

        double pprAngle = angleOpt.value() / 2;
        double angle = std::fmod(pprAngle, PI);
        // exp(-i(angle + kπ)P) = (-1)^k exp(-i angle P), so removing an odd number k of half
        // turns from the angle requires a global phase of π.
        int64_t halfTurns = std::llround((pprAngle - angle) / PI);

        bool isHalfTurn = PI - std::abs(angle) < TOLERANCE;

        if (std::abs(angle) < TOLERANCE || isHalfTurn) {
            // If the angle is 0 or ±π, the rotation is ±I and we can erase the operation.
            if (isHalfTurn) {
                halfTurns++;
            }
            if (halfTurns % 2 != 0) {
                applyGlobalPhase(loc, PI, rewriter);
            }
            rewriter.replaceOp(op, inQubits);
            return success();
        }

        for (auto [i, specificAngle] : llvm::enumerate(SPECIFIC_ANGLES)) {
            if (std::abs(angle - specificAngle) < TOLERANCE) {
                int8_t rotationKind = SPECIFIC_DENOMINATORS[i];
                if (isAdjoint) {
                    rotationKind = -rotationKind;
                }
                if (halfTurns % 2 != 0) {
                    applyGlobalPhase(loc, PI, rewriter);
                }

                auto pprOp =
                    PPRotationOp::create(rewriter, loc, pauliProduct, rotationKind, inQubits);

                rewriter.replaceOp(op, pprOp.getOutQubits());
                return success();
            }
        }
    }

    // Angle is not static or not a multiple of π/8, consider this as an arbitrary angle PPR.
    Value denominator =
        arith::ConstantOp::create(rewriter, loc, rewriter.getF64FloatAttr(isAdjoint ? -2.0 : 2.0));
    auto arbitraryAngle = arith::DivFOp::create(rewriter, loc, angleValue, denominator).getResult();

    auto pprArbitraryOp = PPRotationArbitraryOp::create(rewriter, loc, outQubitTypes, pauliProduct,
                                                        arbitraryAngle, inQubits);

    rewriter.replaceOp(op, pprArbitraryOp.getOutQubits());
    return success();
}

FailureOr<Value> getSingleRotationParameter(CustomOp op) {
    if (op.getParams().size() != 1) {
        return op->emitOpError("expected exactly one parameter on " + op.getGateName());
    }
    return op.getParams().front();
}

LogicalResult convertRXGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    auto angleOrError = getSingleRotationParameter(op);
    if (failed(angleOrError)) {
        return failure();
    }
    auto pauliProduct = rewriter.getStrArrayAttr({"X"});
    return convertRotationLikeGate(op, *angleOrError, pauliProduct, op.getInQubits(),
                                   op.getAdjoint(), rewriter);
}

LogicalResult convertRYGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    auto angleOrError = getSingleRotationParameter(op);
    if (failed(angleOrError)) {
        return failure();
    }
    auto pauliProduct = rewriter.getStrArrayAttr({"Y"});
    return convertRotationLikeGate(op, *angleOrError, pauliProduct, op.getInQubits(),
                                   op.getAdjoint(), rewriter);
}

LogicalResult convertRZGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    auto angleOrError = getSingleRotationParameter(op);
    if (failed(angleOrError)) {
        return failure();
    }
    auto pauliProduct = rewriter.getStrArrayAttr({"Z"});
    return convertRotationLikeGate(op, *angleOrError, pauliProduct, op.getInQubits(),
                                   op.getAdjoint(), rewriter);
}

LogicalResult convertIsingXXGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    auto angleOrError = getSingleRotationParameter(op);
    if (failed(angleOrError)) {
        return failure();
    }
    auto pauliProduct = rewriter.getStrArrayAttr({"X", "X"});
    return convertRotationLikeGate(op, *angleOrError, pauliProduct, op.getInQubits(),
                                   op.getAdjoint(), rewriter);
}

LogicalResult convertIsingYYGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    auto angleOrError = getSingleRotationParameter(op);
    if (failed(angleOrError)) {
        return failure();
    }
    auto pauliProduct = rewriter.getStrArrayAttr({"Y", "Y"});
    return convertRotationLikeGate(op, *angleOrError, pauliProduct, op.getInQubits(),
                                   op.getAdjoint(), rewriter);
}

LogicalResult convertIsingZZGate(CustomOp op, ConversionPatternRewriter &rewriter) {
    auto angleOrError = getSingleRotationParameter(op);
    if (failed(angleOrError)) {
        return failure();
    }
    auto pauliProduct = rewriter.getStrArrayAttr({"Z", "Z"});
    return convertRotationLikeGate(op, *angleOrError, pauliProduct, op.getInQubits(),
                                   op.getAdjoint(), rewriter);
}

LogicalResult convertMultiRZGate(MultiRZOp op, ConversionPatternRewriter &rewriter) {
    SmallVector<Attribute> pauliVector(op.getInQubits().size(), rewriter.getStringAttr("Z"));
    auto pauliProduct = rewriter.getArrayAttr(pauliVector);
    return convertRotationLikeGate(op, op.getTheta(), pauliProduct, op.getInQubits(),
                                   op.getAdjoint(), rewriter);
}

LogicalResult convertPauliRotGate(PauliRotOp op, ConversionPatternRewriter &rewriter) {
    return convertRotationLikeGate(op, op.getAngle(), op.getPauliProduct(), op.getInQubits(),
                                   op.getAdjoint(), rewriter);
}

// The PPR_k operators (k = 2, 4, 8) carry their angle denominator in the op name.
std::optional<int8_t> getPPROperatorDenominator(StringRef opName) {
    return llvm::StringSwitch<std::optional<int8_t>>(opName)
        .Case("PPR_2", 2)
        .Case("PPR_4", 4)
        .Case("PPR_8", 8)
        .Default(std::nullopt);
}

LogicalResult convertPPROperator(OperatorOp op, int8_t denominator,
                                 ConversionPatternRewriter &rewriter) {
    if (!op.getAllParams().empty()) {
        return op.emitError("PPR operators do not support dynamic parameters");
    }

    DictionaryAttr staticData = op.getStaticData();
    StringAttr pauliWordAttr = staticData ? staticData.getAs<StringAttr>("pauli_word") : nullptr;
    IntegerAttr signAttr = staticData ? staticData.getAs<IntegerAttr>("sign") : nullptr;
    // A boolean sign is stored as an i1 attribute, which must not be read as +-1.
    if (!pauliWordAttr || !signAttr || signAttr.getType().isInteger(1)) {
        return op.emitError("PPR operators require static_data with a string 'pauli_word' and an "
                            "integer 'sign'");
    }
    // don't use getInt, since it asserts signless (cannot handle signed data)
    int64_t sign = signAttr.getValue().getSExtValue();
    if (sign != 1 && sign != -1) {
        return op.emitError("PPR operators require a sign of 1 or -1, but got ") << sign;
    }

    StringRef pauliWord = pauliWordAttr.getValue();
    SmallVector<Attribute> pauliCharacters;
    pauliCharacters.reserve(pauliWord.size());
    for (char pauli : pauliWord) {
        pauliCharacters.push_back(rewriter.getStringAttr(StringRef(&pauli, 1)));
    }
    ArrayAttr pauliProduct = rewriter.getArrayAttr(pauliCharacters);

    int8_t rotationKind = static_cast<int8_t>(sign * denominator);
    if (op.getAdjoint()) {
        rotationKind = -rotationKind;
    }

    auto pprOp =
        PPRotationOp::create(rewriter, op.getLoc(), pauliProduct, rotationKind, op.getInQubits());
    rewriter.replaceOp(op, pprOp.getOutQubits());
    return success();
}

//===----------------------------------------------------------------------===//
//                       PBC Lowering Patterns
//===----------------------------------------------------------------------===//

struct PBCGateLowering : public OpInterfaceConversionPattern<QuantumOperation> {
    using OpInterfaceConversionPattern::OpInterfaceConversionPattern;

    LogicalResult matchAndRewrite(QuantumOperation operation, ArrayRef<Value> operands,
                                  ConversionPatternRewriter &rewriter) const final {
        StringRef supportedGates =
            "Supported gates: H, S, T, X, Y, Z, I, CNOT, CY, CZ, PPR_2, PPR_4, PPR_8, "
            "RX, RY, RZ, IsingXX, IsingYY, IsingZZ, MultiRZ, PauliRot, and their adjoints.";
        Operation *op = operation.getOperation();

        if (auto gateLikeOp = dyn_cast<QuantumGate>(op)) {
            if (!gateLikeOp.getCtrlQubitOperands().empty()) {
                return op->emitError("Unsupported controlled gate. " + supportedGates);
            }
        }

        if (auto originOp = dyn_cast<CustomOp>(op)) {
            switch (hashGate(originOp.getGateName())) {
            case GateEnum::H:
                return convertHGate(originOp, rewriter);
            case GateEnum::S:
                return convertSGate(originOp, rewriter);
            case GateEnum::T:
                return convertTGate(originOp, rewriter);
            case GateEnum::X:
                return convertXGate(originOp, rewriter);
            case GateEnum::Y:
                return convertYGate(originOp, rewriter);
            case GateEnum::Z:
                return convertZGate(originOp, rewriter);
            case GateEnum::CNOT:
                return convertCNOTGate(originOp, rewriter);
            case GateEnum::CY:
                return convertCYGate(originOp, rewriter);
            case GateEnum::CZ:
                return convertCZGate(originOp, rewriter);
            case GateEnum::I:
                return convertIGate(originOp, rewriter);
            case GateEnum::RX:
                return convertRXGate(originOp, rewriter);
            case GateEnum::RY:
                return convertRYGate(originOp, rewriter);
            case GateEnum::RZ:
                return convertRZGate(originOp, rewriter);
            case GateEnum::IsingXX:
                return convertIsingXXGate(originOp, rewriter);
            case GateEnum::IsingYY:
                return convertIsingYYGate(originOp, rewriter);
            case GateEnum::IsingZZ:
                return convertIsingZZGate(originOp, rewriter);
            case GateEnum::Unknown:
                return op->emitError("Unsupported gate for PBC conversion. " + supportedGates);
            }
        } else if (auto originOp = dyn_cast<MultiRZOp>(op)) {
            return convertMultiRZGate(originOp, rewriter);
        } else if (auto originOp = dyn_cast<PauliRotOp>(op)) {
            return convertPauliRotGate(originOp, rewriter);
        } else if (auto originOp = dyn_cast<OperatorOp>(op)) {
            if (auto denominator = getPPROperatorDenominator(originOp.getOpName())) {
                return convertPPROperator(originOp, *denominator, rewriter);
            }
        }

        return op->emitError("Unsupported operation for PBC conversion. " + supportedGates);
    }
};

struct PBCMeasureLowering : public OpConversionPattern<MeasureOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(MeasureOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const final {
        return convertMeasureOpToPPM(op, "Z", rewriter);
    }
};

struct PBCPauliMeasureLowering : public OpConversionPattern<MeasurementOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(MeasurementOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const final {
        if (op.getOpName() != "PauliMeasure") {
            return failure();
        }
        if (!op.getParams().empty() || op.getInQreg() || !op.getArrQubitIndices().empty()) {
            return rewriter.notifyMatchFailure(op, "expected explicit qubits and no parameters");
        }
        auto results = op.getMres();
        if (results.size() > 1 || (!results.empty() && !results.front().getType().isInteger(1))) {
            return rewriter.notifyMatchFailure(op, "expected at most one i1 measurement result");
        }

        auto staticData = op.getStaticData();
        auto pauliWord = staticData.getAs<StringAttr>("pauli_word");
        if (!pauliWord || pauliWord.getValue().size() != op.getInQubits().size()) {
            return rewriter.notifyMatchFailure(op,
                                               "expected a Pauli word matching the qubit count");
        }
        if (auto postselect = staticData.get("postselect");
            postselect && !isa<TypeAttr>(postselect)) {
            return op.emitOpError("postselection is not supported by PBC conversion");
        }
        for (NamedAttribute entry : staticData) {
            StringRef key = entry.getName();
            if (key != "pauli_word" && key != "postselect" && key != "meas_uid") {
                return op.emitOpError()
                       << "static_data entry '" << key << "' is not supported by PBC conversion";
            }
        }

        SmallVector<Attribute> paulis;
        for (char pauli : pauliWord.getValue()) {
            paulis.push_back(rewriter.getStringAttr(StringRef(&pauli, 1)));
        }
        auto ppm = PPMeasurementOp::create(rewriter, op.getLoc(), rewriter.getArrayAttr(paulis),
                                           op.getInQubits());
        SmallVector<Value> replacements;
        if (!results.empty()) {
            replacements.push_back(ppm.getMres());
        }
        llvm::append_range(replacements, ppm.getOutQubits());
        rewriter.replaceOp(op, replacements);
        return success();
    }
};

//===----------------------------------------------------------------------===//
//                       Resource effect
//===----------------------------------------------------------------------===//

/// What the patterns above replace an operation with, as the resource analysis counts it. The
/// angles of rotations are not known, so all rotations become arbitrary-angle PPRs.
std::optional<Substitution> getToPPRSubstitution(OpSpecializationAttr specialization,
                                                 const Pass &) {
    // The patterns do not convert controlled operations.
    if (specialization.getNumCtrls() > 0) {
        return std::nullopt;
    }
    MLIRContext *ctx = specialization.getContext();
    StringRef name = specialization.getName().getValue();

    // An adjoint operation is converted as the operation, with the signs of its rotations flipped,
    // which the specializations do not record.
    auto ppr = [&](StringRef rotation, StringRef pauliWord) {
        return SubstitutedOp{getPauliSpecialization(ctx, ("PPR-" + rotation).str(), pauliWord), 1,
                             /*decomposable=*/false};
    };
    auto ppm = [&](StringRef pauliWord) {
        return Substitution{
            {{getPauliSpecialization(ctx, "PPM", pauliWord), 1, /*decomposable=*/false}}};
    };
    const SubstitutedOp globalPhase{getGlobalPhaseSpecialization(ctx), 1, /*decomposable=*/true};
    // `controlledConversion`
    auto controlled = [&](StringRef target) {
        return Substitution{{ppr("pi/4", ("Z" + target).str()), ppr("pi/4", "Z"),
                             ppr("pi/4", target), globalPhase}};
    };

    switch (hashGate(name)) {
    case GateEnum::H:
        return Substitution{{ppr("pi/4", "Z"), ppr("pi/4", "X"), ppr("pi/4", "Z"), globalPhase}};
    case GateEnum::S:
        return Substitution{{ppr("pi/4", "Z"), globalPhase}};
    case GateEnum::T:
        return Substitution{{ppr("pi/8", "Z"), globalPhase}};
    case GateEnum::X:
        return Substitution{{ppr("pi/2", "X"), globalPhase}};
    case GateEnum::Y:
        return Substitution{{ppr("pi/2", "Y"), globalPhase}};
    case GateEnum::Z:
        return Substitution{{ppr("pi/2", "Z"), globalPhase}};
    case GateEnum::CNOT:
        return controlled("X");
    case GateEnum::CY:
        return controlled("Y");
    case GateEnum::CZ:
        return controlled("Z");
    case GateEnum::I:
        // The identity PPR is removed by the canonicalization.
        return Substitution{};
    case GateEnum::RX:
        return Substitution{{ppr("Phi", "X")}};
    case GateEnum::RY:
        return Substitution{{ppr("Phi", "Y")}};
    case GateEnum::RZ:
        return Substitution{{ppr("Phi", "Z")}};
    case GateEnum::IsingXX:
        return Substitution{{ppr("Phi", "XX")}};
    case GateEnum::IsingYY:
        return Substitution{{ppr("Phi", "YY")}};
    case GateEnum::IsingZZ:
        return Substitution{{ppr("Phi", "ZZ")}};
    case GateEnum::Unknown:
        break;
    }

    if (name == "MultiRZ") {
        size_t numWires = specialization.getNumBaseWires();
        if (numWires == kDynamicNumWires) {
            return std::nullopt;
        }
        return Substitution{{ppr("Phi", std::string(numWires, 'Z'))}};
    }
    if (name == "MidCircuitMeasure") {
        return ppm("Z");
    }
    auto pauliWord = specialization.getStaticData().getAs<StringAttr>("pauli_word");
    if (!pauliWord) {
        return std::nullopt;
    }
    if (name == "PauliRot") {
        return Substitution{{ppr("Phi", pauliWord.getValue())}};
    }
    if (std::optional<int8_t> denominator = getPPROperatorDenominator(name)) {
        return Substitution{
            {ppr(("pi/" + Twine(static_cast<int>(*denominator))).str(), pauliWord.getValue())}};
    }
    if (name == "PauliMeasure") {
        return ppm(pauliWord.getValue());
    }
    return std::nullopt;
}

} // namespace

namespace catalyst {
namespace pbc {

void populateToPPRPatterns(RewritePatternSet &patterns) {
    patterns.add<PBCGateLowering>(patterns.getContext());
    patterns.add<PBCMeasureLowering>(patterns.getContext());
    patterns.add<PBCPauliMeasureLowering>(patterns.getContext());
}

void registerToPPRResourceEffect() {
    [[maybe_unused]] static const bool once = [] {
        ResourceEffectRegistry::get().add("to-ppr", makeSubstitutionEffect(getToPPRSubstitution));
        return true;
    }();
}

} // namespace pbc
} // namespace catalyst
