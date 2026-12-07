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

#define DEBUG_TYPE "commute-cliffords"

#include <array>
#include <numbers>
#include <optional>

#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"

#include "Quantum/IR/QuantumOps.h"
#include "Quantum/Transforms/Patterns.h"

using llvm::dbgs;
using namespace mlir;
using namespace catalyst::quantum;

namespace {

enum class Pauli { X = 0, Y = 1, Z = 2 };

struct SignedPauli {
    Pauli pauli;
    bool negative;
};

/// Images of X, Y and Z under P -> C^† P C, for a single-qubit Clifford C.
using CliffordConjugation = std::array<SignedPauli, 3>;

constexpr SignedPauli pX{Pauli::X, false}, mX{Pauli::X, true};
constexpr SignedPauli pY{Pauli::Y, false}, mY{Pauli::Y, true};
constexpr SignedPauli pZ{Pauli::Z, false}, mZ{Pauli::Z, true};

/// Return the conjugation action of `op` if it is an uncontrolled single-qubit Clifford gate.
std::optional<CliffordConjugation> getCliffordConjugation(CustomOp op) {
    if (op.getInQubits().size() != 1 || !op.getInCtrlQubits().empty() || !op.getParams().empty()) {
        return std::nullopt;
    }

    bool adjoint = op.getAdjoint();
    return llvm::StringSwitch<std::optional<CliffordConjugation>>(op.getGateName())
        .Case("Hadamard", CliffordConjugation{pZ, mY, pX})
        .Case("PauliX", CliffordConjugation{pX, mY, mZ})
        .Case("PauliY", CliffordConjugation{mX, pY, mZ})
        .Case("PauliZ", CliffordConjugation{mX, mY, pZ})
        .Case("S", adjoint ? CliffordConjugation{pY, mX, pZ} : CliffordConjugation{mY, pX, pZ})
        .Case("SX", adjoint ? CliffordConjugation{pX, pZ, mY} : CliffordConjugation{pX, mZ, pY})
        .Default(std::nullopt);
}

char pauliChar(Pauli p) { return "XYZ"[static_cast<int>(p)]; }

std::optional<Pauli> parsePauli(char c) {
    switch (c) {
    case 'X':
        return Pauli::X;
    case 'Y':
        return Pauli::Y;
    case 'Z':
        return Pauli::Z;
    default:
        return std::nullopt;
    }
}

/// How a gate acts on one of its wires, as seen by a Clifford on that wire.
enum class WireKind {
    /// The gate depends on the wire only through `axis`. The Clifford passes iff it fixes `axis`.
    Commute,
    /// Rotation about `axis` on this wire: a sign flip negates the angle. If `renamePrefix` is
    /// set, a change of axis is absorbed by renaming the gate to `renamePrefix + axis`.
    Rotation,
    /// Rotation about a Pauli word, whose letter on this wire may change freely.
    PauliWord,
    /// Target of a controlled Pauli (CNOT, CY, CZ). A change of axis renames the gate.
    ControlledPauliTarget,
    /// Diagonal phase gate (PhaseShift, T). A sign flip inverts the phase up to a global phase.
    Phase,
    /// SWAP: the Clifford leaves on the other wire.
    Swap,
};

struct WireAction {
    WireKind kind;
    Pauli axis;
    StringRef renamePrefix = "";
};

/// Describe how `gate` acts on its qubit operand `operandIdx`, or return nullopt if the gate
/// is not supported.
std::optional<WireAction> getWireAction(QuantumGate gate, unsigned operandIdx) {
    Operation *op = gate.getOperation();
    Value operand = op->getOperand(operandIdx);

    if (llvm::is_contained(gate.getCtrlQubitOperands(), operand)) {
        return WireAction{WireKind::Commute, Pauli::Z};
    }

    ValueRange targets = gate.getNonCtrlQubitOperands();
    auto it = llvm::find(targets, operand);
    if (it == targets.end()) {
        return std::nullopt;
    }
    size_t targetIdx = std::distance(targets.begin(), it);

    if (isa<MultiRZOp>(op)) {
        return WireAction{WireKind::Rotation, Pauli::Z};
    }
    if (isa<PauliRotOp>(op)) {
        return WireAction{WireKind::PauliWord, Pauli::Z};
    }

    auto customOp = dyn_cast<CustomOp>(op);
    if (!customOp) {
        return std::nullopt;
    }

    StringRef name = customOp.getGateName();
    size_t numTargets = targets.size();

    if (numTargets == 1) {
        if (name == "RX" || name == "RY" || name == "RZ") {
            return WireAction{WireKind::Rotation, *parsePauli(name.back()), "R"};
        }
        if (name == "PhaseShift" || name == "T") {
            return WireAction{WireKind::Phase, Pauli::Z};
        }
        return std::nullopt;
    }

    if (numTargets == 2) {
        if (name == "CRX" || name == "CRY" || name == "CRZ") {
            if (targetIdx == 0) {
                return WireAction{WireKind::Commute, Pauli::Z};
            }
            return WireAction{WireKind::Rotation, *parsePauli(name.back()), "CR"};
        }
        if (name == "IsingXX" || name == "IsingYY" || name == "IsingZZ") {
            return WireAction{WireKind::Rotation, *parsePauli(name.back())};
        }
        if (name == "CNOT" || name == "CY") {
            if (targetIdx == 0) {
                return WireAction{WireKind::Commute, Pauli::Z};
            }
            return WireAction{WireKind::ControlledPauliTarget,
                              name == "CNOT" ? Pauli::X : Pauli::Y};
        }
        if (name == "CZ") {
            return WireAction{WireKind::ControlledPauliTarget, Pauli::Z};
        }
        if (name == "ControlledPhaseShift") {
            return WireAction{WireKind::Commute, Pauli::Z};
        }
        if (name == "SWAP" && gate.getCtrlQubitOperands().empty()) {
            return WireAction{WireKind::Swap, Pauli::Z};
        }
        return std::nullopt;
    }

    if (numTargets == 3 && name == "Toffoli") {
        return WireAction{WireKind::Commute, targetIdx == 2 ? Pauli::X : Pauli::Z};
    }

    return std::nullopt;
}

StringRef controlledPauliName(Pauli p) {
    switch (p) {
    case Pauli::X:
        return "CNOT";
    case Pauli::Y:
        return "CY";
    case Pauli::Z:
        return "CZ";
    }
    llvm_unreachable("unknown Pauli");
}

/// Plan for replacing `gate` with its conjugate C^† G C.
struct ConjugationPlan {
    std::optional<std::string> newName;
    std::optional<std::string> newPauliWord;
    bool negateAngle = false;
    bool toggleAdjoint = false;
    /// Swap the two target operands, so that the Clifford wire becomes the second one.
    bool swapTargets = false;
    /// The Clifford leaves `gate` on the other target wire.
    bool exitOnOtherTarget = false;
    /// Emit a global phase exp(i * sign * angle), where `angle` is the gate parameter, or pi/4 for
    /// T gates.
    std::optional<double> globalPhaseSign;
};

std::optional<ConjugationPlan> planConjugation(QuantumGate gate, unsigned operandIdx,
                                               const CliffordConjugation &conj) {
    std::optional<WireAction> action = getWireAction(gate, operandIdx);
    if (!action) {
        return std::nullopt;
    }

    ConjugationPlan plan;
    SignedPauli image = conj[static_cast<int>(action->axis)];
    bool fixed = image.pauli == action->axis;

    switch (action->kind) {
    case WireKind::Commute:
        if (fixed && !image.negative) {
            return plan;
        }
        return std::nullopt;

    case WireKind::Rotation:
        plan.negateAngle = image.negative;
        if (fixed) {
            return plan;
        }
        if (action->renamePrefix.empty()) {
            return std::nullopt;
        }
        plan.newName = (action->renamePrefix + Twine(pauliChar(image.pauli))).str();
        return plan;

    case WireKind::PauliWord: {
        auto pauliRot = cast<PauliRotOp>(gate.getOperation());
        size_t targetIdx =
            llvm::find(gate.getNonCtrlQubitOperands(), gate->getOperand(operandIdx)) -
            gate.getNonCtrlQubitOperands().begin();
        std::string word = pauliRot.getPauliWord();
        std::optional<Pauli> letter = parsePauli(word[targetIdx]);
        if (!letter) {
            // Identity on this wire.
            return plan;
        }
        SignedPauli letterImage = conj[static_cast<int>(*letter)];
        word[targetIdx] = pauliChar(letterImage.pauli);
        plan.negateAngle = letterImage.negative;
        if (letterImage.pauli != *letter) {
            plan.newPauliWord = word;
        }
        return plan;
    }

    case WireKind::ControlledPauliTarget: {
        if (image.negative) {
            return std::nullopt;
        }
        if (fixed) {
            return plan;
        }
        plan.newName = controlledPauliName(image.pauli).str();
        // The new controlled Pauli must target the Clifford wire. Only CZ is symmetric, so only
        // CZ can have the Clifford on its first operand.
        size_t targetIdx =
            llvm::find(gate.getNonCtrlQubitOperands(), gate->getOperand(operandIdx)) -
            gate.getNonCtrlQubitOperands().begin();
        plan.swapTargets = targetIdx == 0;
        return plan;
    }

    case WireKind::Phase:
        if (fixed && !image.negative) {
            return plan;
        }
        // The global phase would become a relative phase under controls.
        if (!fixed || !gate.getCtrlQubitOperands().empty()) {
            return std::nullopt;
        }
        // X P(phi) X = exp(i phi) P(-phi), and its adjoint flips the sign of the phase.
        if (cast<CustomOp>(gate.getOperation()).getGateName() == "T") {
            plan.toggleAdjoint = true;
        } else {
            plan.negateAngle = true;
        }
        plan.globalPhaseSign = gate.getAdjointFlag() ? -1.0 : 1.0;
        return plan;

    case WireKind::Swap:
        plan.exitOnOtherTarget = true;
        return plan;
    }
    llvm_unreachable("unknown wire kind");
}

Value getAngle(Operation *op) {
    if (auto customOp = dyn_cast<CustomOp>(op)) {
        return customOp.getParams()[0];
    }
    if (auto multiRZ = dyn_cast<MultiRZOp>(op)) {
        return multiRZ.getTheta();
    }
    return cast<PauliRotOp>(op).getAngle();
}

void setAngle(Operation *op, Value angle) {
    if (auto customOp = dyn_cast<CustomOp>(op)) {
        customOp.getParamsMutable()[0].assign(angle);
    } else if (auto multiRZ = dyn_cast<MultiRZOp>(op)) {
        multiRZ.getThetaMutable().assign(angle);
    } else {
        cast<PauliRotOp>(op).getAngleMutable().assign(angle);
    }
}

/// Rewrites  C ; G  into  (C^† G C) ; C  for a single-qubit Clifford C followed by a gate G on
/// the same wire.
struct CommuteCliffordPattern : public OpRewritePattern<CustomOp> {
    using OpRewritePattern<CustomOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(CustomOp clifford, PatternRewriter &rewriter) const override {
        std::optional<CliffordConjugation> conj = getCliffordConjugation(clifford);
        if (!conj) {
            return failure();
        }

        Value wire = clifford.getOutQubits()[0];
        if (!wire.hasOneUse()) {
            return failure();
        }
        OpOperand &use = *wire.getUses().begin();
        auto gate = dyn_cast<QuantumGate>(use.getOwner());
        if (!gate || gate->getBlock() != clifford->getBlock()) {
            return failure();
        }
        // Cliffords stop at each other, so that two Cliffords cannot swap back and forth.
        if (auto customGate = dyn_cast<CustomOp>(gate.getOperation());
            customGate && getCliffordConjugation(customGate)) {
            return failure();
        }

        std::optional<ConjugationPlan> plan = planConjugation(gate, use.getOperandNumber(), *conj);
        if (!plan) {
            return failure();
        }

        LLVM_DEBUG(dbgs() << "Commuting " << clifford << "\n  past " << *gate << "\n");

        Location loc = gate->getLoc();
        rewriter.setInsertionPoint(gate);

        Value negatedAngle;
        if (plan->negateAngle) {
            negatedAngle = arith::NegFOp::create(rewriter, loc, getAngle(gate.getOperation()));
        }

        if (plan->globalPhaseSign) {
            // GlobalPhase(theta) = exp(-i theta), so exp(i s phi) = GlobalPhase(-s phi).
            double sign = *plan->globalPhaseSign;
            Value phase;
            if (cast<CustomOp>(gate.getOperation()).getGateName() == "T") {
                phase = arith::ConstantOp::create(
                    rewriter, loc, rewriter.getF64FloatAttr(-sign * std::numbers::pi / 4));
            } else {
                Value angle = getAngle(gate.getOperation());
                phase = sign > 0 ? arith::NegFOp::create(rewriter, loc, angle).getResult() : angle;
            }
            GlobalPhaseOp::create(rewriter, loc, phase);
        }

        auto oldTargetResults = gate.getNonCtrlQubitResults();
        unsigned wireResultNumber = 0;
        if (llvm::is_contained(gate.getCtrlQubitOperands(), wire)) {
            auto ctrls = gate.getCtrlQubitOperands();
            wireResultNumber = gate.getCtrlQubitResults()[llvm::find(ctrls, wire) - ctrls.begin()]
                                   .getResultNumber();
        } else {
            auto targets = gate.getNonCtrlQubitOperands();
            unsigned targetIdx = llvm::find(targets, wire) - targets.begin();
            if (plan->exitOnOtherTarget) {
                targetIdx = 1 - targetIdx;
            }
            wireResultNumber = oldTargetResults[targetIdx].getResultNumber();
        }

        Operation *newGate = rewriter.clone(*gate);
        auto newQuantumGate = cast<QuantumGate>(newGate);

        rewriter.modifyOpInPlace(newGate, [&] {
            newGate->setOperand(use.getOperandNumber(), clifford.getInQubits()[0]);

            if (negatedAngle) {
                setAngle(newGate, negatedAngle);
            }

            if (plan->swapTargets) {
                SmallVector<Value> targets(newQuantumGate.getNonCtrlQubitOperands());
                std::swap(targets[0], targets[1]);
                newQuantumGate.setNonCtrlQubitOperands(targets);
            }
            if (plan->newName) {
                cast<CustomOp>(newGate).setGateName(*plan->newName);
            }
            if (plan->newPauliWord) {
                SmallVector<StringRef> letters;
                for (char &c : *plan->newPauliWord) {
                    letters.push_back(StringRef(&c, 1));
                }
                cast<PauliRotOp>(newGate).setPauliProductAttr(rewriter.getStrArrayAttr(letters));
            }
            if (plan->toggleAdjoint) {
                newQuantumGate.setAdjointFlag(!newQuantumGate.getAdjointFlag());
            }
        });

        // Map each old result to the new result on the same wire.
        SmallVector<Value> replacements(newGate->getResults());
        if (plan->swapTargets) {
            auto newTargetResults = newQuantumGate.getNonCtrlQubitResults();
            replacements[oldTargetResults[0].getResultNumber()] = newTargetResults[1];
            replacements[oldTargetResults[1].getResultNumber()] = newTargetResults[0];
        }

        rewriter.setInsertionPointAfter(newGate);
        auto newClifford = CustomOp::create(rewriter, clifford.getLoc(), clifford.getGateName(),
                                            ValueRange{replacements[wireResultNumber]},
                                            ValueRange{}, clifford.getAdjoint());
        replacements[wireResultNumber] = newClifford.getOutQubits()[0];

        rewriter.replaceOp(gate, replacements);
        rewriter.eraseOp(clifford);
        return success();
    }
};

} // namespace

namespace catalyst {
namespace quantum {

void populateCommuteCliffordsPatterns(RewritePatternSet &patterns) {
    patterns.add<CommuteCliffordPattern>(patterns.getContext(), 1);
}

} // namespace quantum
} // namespace catalyst
