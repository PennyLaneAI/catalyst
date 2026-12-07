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

#define DEBUG_TYPE "push-single-qubit-cliffords"

#include <array>
#include <cmath>
#include <complex>
#include <map>
#include <numbers>
#include <optional>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"

#include "PBC/IR/PBCOpInterfaces.h"
#include "PBC/IR/PBCOps.h"
#include "PBC/Transforms/Patterns.h"
#include "Quantum/IR/QuantumOps.h"

using llvm::dbgs;
using namespace mlir;
using namespace catalyst::pbc;

namespace {

//===----------------------------------------------------------------------===//
//                       Single-qubit Pauli algebra
//===----------------------------------------------------------------------===//

enum class Pauli : uint8_t { I = 0, X = 1, Y = 2, Z = 3 };

std::optional<Pauli> parsePauli(Attribute attr) {
    StringRef s = cast<StringAttr>(attr).getValue();
    if (s == "I") {
        return Pauli::I;
    }
    if (s == "X") {
        return Pauli::X;
    }
    if (s == "Y") {
        return Pauli::Y;
    }
    if (s == "Z") {
        return Pauli::Z;
    }
    return std::nullopt;
}

StringRef pauliName(Pauli p) {
    static constexpr StringRef names[] = {"I", "X", "Y", "Z"};
    return names[static_cast<int>(p)];
}

struct SignedPauli {
    Pauli pauli;
    bool negative;
};

/// A single-qubit Clifford PPR exp(-i (pi / rotationKind) axis).
struct SingleQubitClifford {
    Pauli axis;
    int8_t rotationKind;
};

/// Return the rotation if `op` is an unconditional single-qubit Clifford PPR.
std::optional<SingleQubitClifford> getSingleQubitClifford(Operation *op) {
    auto ppr = dyn_cast_or_null<PPRotationOp>(op);
    if (!ppr || ppr.getCondition() || ppr.getInQubits().size() != 1 || ppr.isNonClifford()) {
        return std::nullopt;
    }
    std::optional<Pauli> axis = parsePauli(ppr.getPauliProduct()[0]);
    if (!axis) {
        return std::nullopt;
    }
    return SingleQubitClifford{*axis, ppr.getRotationKind()};
}

/// Compute C^† P C for a single-qubit Clifford C and a Pauli P on the same qubit.
SignedPauli conjugate(const SingleQubitClifford &c, Pauli p) {
    int absKind = std::abs(c.rotationKind);
    if (p == Pauli::I || c.axis == Pauli::I || p == c.axis || absKind == 1) {
        return {p, false};
    }
    if (absKind == 2) {
        // C is proportional to Q, which anticommutes with P.
        return {p, true};
    }
    // For C = exp(-i s pi/4 Q), C^† P C = i s Q P = -s eps(Q, P) R with R the third Pauli.
    auto q = static_cast<int>(c.axis);
    auto pp = static_cast<int>(p);
    auto r = static_cast<Pauli>(6 - q - pp);
    bool cyclic = (pp - q + 3) % 3 == 1;
    bool positiveKind = c.rotationKind > 0;
    return {r, positiveKind == cyclic};
}

//===----------------------------------------------------------------------===//
//                  Canonical forms of single-qubit Cliffords
//===----------------------------------------------------------------------===//

using Matrix = std::array<std::complex<double>, 4>;

Matrix multiply(const Matrix &a, const Matrix &b) {
    return {a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2],
            a[2] * b[1] + a[3] * b[3]};
}

Matrix pprMatrix(const SingleQubitClifford &c) {
    using namespace std::complex_literals;
    static const Matrix paulis[] = {{1, 0, 0, 1}, {0, 1, 1, 0}, {0, -1i, 1i, 0}, {1, 0, 0, -1}};
    double theta = std::numbers::pi / c.rotationKind;
    const Matrix &p = paulis[static_cast<int>(c.axis)];
    Matrix m;
    for (int i = 0; i < 4; ++i) {
        m[i] = (i == 0 || i == 3 ? std::cos(theta) : 0.0) - 1i * std::sin(theta) * p[i];
    }
    return m;
}

/// The phase of the first entry of `m` that is not zero.
std::complex<double> leadingPhase(const Matrix &m) {
    for (const auto &z : m) {
        if (std::abs(z) > 0.1) {
            return z / std::abs(z);
        }
    }
    llvm_unreachable("unitary matrix cannot vanish");
}

/// Identify a single-qubit Clifford unitary up to its global phase.
using CliffordKey = std::array<int64_t, 8>;

CliffordKey getKey(const Matrix &m) {
    std::complex<double> phase = leadingPhase(m);
    CliffordKey key;
    for (int i = 0; i < 4; ++i) {
        std::complex<double> z = m[i] / phase;
        key[2 * i] = std::llround(z.real() * 1e6);
        key[2 * i + 1] = std::llround(z.imag() * 1e6);
    }
    return key;
}

struct CanonicalClifford {
    SmallVector<SingleQubitClifford, 2> word;
    Matrix matrix;
};

/// Shortest PPR sequence for each of the 24 single-qubit Cliffords up to a global phase.
/// Paulis are preferred over pi/4 rotations among sequences of the same length.
const std::map<CliffordKey, CanonicalClifford> &getCanonicalCliffords() {
    static const std::map<CliffordKey, CanonicalClifford> table = [] {
        const SingleQubitClifford generators[] = {{Pauli::Z, 2},  {Pauli::X, 2},  {Pauli::Y, 2},
                                                  {Pauli::Z, 4},  {Pauli::Z, -4}, {Pauli::X, 4},
                                                  {Pauli::X, -4}, {Pauli::Y, 4},  {Pauli::Y, -4}};

        std::map<CliffordKey, CanonicalClifford> result;
        CanonicalClifford identity{{}, {1, 0, 0, 1}};
        result.emplace(getKey(identity.matrix), identity);

        SmallVector<CanonicalClifford> frontier{identity};
        while (!frontier.empty()) {
            SmallVector<CanonicalClifford> next;
            for (const CanonicalClifford &entry : frontier) {
                for (const SingleQubitClifford &g : generators) {
                    CanonicalClifford candidate = entry;
                    candidate.word.push_back(g);
                    candidate.matrix = multiply(pprMatrix(g), entry.matrix);
                    if (result.emplace(getKey(candidate.matrix), candidate).second) {
                        next.push_back(candidate);
                    }
                }
            }
            frontier = std::move(next);
        }
        assert(result.size() == 24 && "there are 24 single-qubit Cliffords up to a phase");
        return result;
    }();
    return table;
}

//===----------------------------------------------------------------------===//
//                       Tracing a qubit through operations
//===----------------------------------------------------------------------===//

/// A PBC operation acting on the traced qubit, at position `qubitIdx` of its Pauli product.
struct ConjugationSite {
    PBCOpInterface op;
    unsigned qubitIdx;
};

/// Return the unique operation in `block` that contains all uses of `value` in `block`.
Operation *getUniqueUserIn(Value value, Block *block) {
    Operation *user = nullptr;
    for (Operation *owner : value.getUsers()) {
        Operation *ancestor = block->findAncestorOpInBlock(*owner);
        if (!ancestor) {
            continue;
        }
        if (user && ancestor != user) {
            return nullptr;
        }
        user = ancestor;
    }
    return user;
}

LogicalResult traceOperation(Operation *op, Value qubit, SmallVectorImpl<ConjugationSite> &sites,
                             Value &exit);

/// Follow `qubit` through `block` up to its terminator, and return its position in the yield.
FailureOr<unsigned> traceToYield(Value qubit, Block *block,
                                 SmallVectorImpl<ConjugationSite> &sites) {
    while (true) {
        Operation *user = getUniqueUserIn(qubit, block);
        if (!user) {
            return failure();
        }
        if (user == block->getTerminator()) {
            auto yield = dyn_cast<scf::YieldOp>(user);
            if (!yield || llvm::count(yield.getOperands(), qubit) != 1) {
                return failure();
            }
            return static_cast<unsigned>(llvm::find(yield.getOperands(), qubit) -
                                         yield.getOperands().begin());
        }
        Value next;
        if (failed(traceOperation(user, qubit, sites, next))) {
            return failure();
        }
        qubit = next;
    }
}

/// Collect the PBC operations that act on `qubit` within `op`, and the value of the qubit after
/// `op` in `exit`. Fails if `op` uses the qubit in any other way.
LogicalResult traceOperation(Operation *op, Value qubit, SmallVectorImpl<ConjugationSite> &sites,
                             Value &exit) {
    if (isa<PPRotationOp, PPRotationArbitraryOp, PPMeasurementOp>(op)) {
        auto pbcOp = cast<PBCOpInterface>(op);
        auto inQubits = pbcOp.getInQubits();
        if (llvm::count(inQubits, qubit) != 1) {
            return failure();
        }
        unsigned idx = llvm::find(inQubits, qubit) - inQubits.begin();
        sites.push_back({pbcOp, idx});
        exit = pbcOp.getOutQubits()[idx];
        return success();
    }

    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        if (!qubit.hasOneUse()) {
            return failure();
        }
        unsigned operandNumber = qubit.getUses().begin()->getOperandNumber();
        if (operandNumber < forOp.getNumControlOperands()) {
            return failure();
        }
        unsigned idx = operandNumber - forOp.getNumControlOperands();
        FailureOr<unsigned> yieldIdx =
            traceToYield(forOp.getRegionIterArgs()[idx], forOp.getBody(), sites);
        // The qubit must stay at the same position, so that every iteration is conjugated alike.
        if (failed(yieldIdx) || *yieldIdx != idx) {
            return failure();
        }
        exit = forOp.getResult(idx);
        return success();
    }

    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        if (ifOp.getElseRegion().empty()) {
            return failure();
        }
        FailureOr<unsigned> thenIdx = traceToYield(qubit, ifOp.thenBlock(), sites);
        FailureOr<unsigned> elseIdx = traceToYield(qubit, ifOp.elseBlock(), sites);
        if (failed(thenIdx) || failed(elseIdx) || *thenIdx != *elseIdx) {
            return failure();
        }
        exit = ifOp.getResult(*thenIdx);
        return success();
    }

    return failure();
}

/// Replace the operation at `site` by its conjugate C^† G C.
void conjugateSite(const ConjugationSite &site, const SingleQubitClifford &clifford,
                   PatternRewriter &rewriter) {
    PBCOpInterface op = site.op;
    std::optional<Pauli> letter = parsePauli(op.getPauliProduct()[site.qubitIdx]);
    assert(letter && "PBC operations act with Pauli operators");
    SignedPauli image = conjugate(clifford, *letter);
    if (image.pauli == *letter && !image.negative) {
        return;
    }

    Value negatedAngle;
    if (auto arbitrary = dyn_cast<PPRotationArbitraryOp>(op.getOperation());
        arbitrary && image.negative) {
        rewriter.setInsertionPoint(arbitrary);
        negatedAngle =
            arith::NegFOp::create(rewriter, arbitrary.getLoc(), arbitrary.getArbitraryAngle());
    }

    SmallVector<Attribute> product(op.getPauliProduct().getValue());
    product[site.qubitIdx] = rewriter.getStringAttr(pauliName(image.pauli));

    rewriter.modifyOpInPlace(op, [&] {
        op.setPauliProductAttr(rewriter.getArrayAttr(product));
        if (!image.negative) {
            return;
        }
        if (auto ppr = dyn_cast<PPRotationOp>(op.getOperation())) {
            ppr.setRotationKindAttr(rewriter.getIntegerAttr(
                rewriter.getIntegerType(8, /*isSigned=*/true), -ppr.getRotationKind()));
        } else if (auto arbitrary = dyn_cast<PPRotationArbitraryOp>(op.getOperation())) {
            arbitrary.getArbitraryAngleMutable().assign(negatedAngle);
        } else {
            auto ppm = cast<PPMeasurementOp>(op.getOperation());
            ppm.setNegated(!ppm.getNegated());
        }
    });
}

//===----------------------------------------------------------------------===//
//                                Patterns
//===----------------------------------------------------------------------===//

/// Rewrites  C ; G  into  (C^† G C) ; C  for a single-qubit Clifford PPR C followed by an
/// operation G on the same qubit.
struct PushSingleQubitClifford : public OpRewritePattern<PPRotationOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(PPRotationOp op, PatternRewriter &rewriter) const override {
        std::optional<SingleQubitClifford> clifford = getSingleQubitClifford(op);
        if (!clifford || clifford->axis == Pauli::I) {
            return failure();
        }

        Value qubit = op.getOutQubits()[0];
        Operation *next = getUniqueUserIn(qubit, op->getBlock());
        // Adjacent Cliffords are fused instead, so that they cannot swap back and forth.
        if (!next || getSingleQubitClifford(next)) {
            return failure();
        }

        SmallVector<ConjugationSite> sites;
        Value exit;
        if (failed(traceOperation(next, qubit, sites, exit))) {
            return failure();
        }

        LLVM_DEBUG(dbgs() << "Pushing " << op << "\n  past " << *next << "\n");

        for (const ConjugationSite &site : sites) {
            conjugateSite(site, *clifford, rewriter);
        }
        rewriter.replaceAllUsesWith(qubit, op.getInQubits()[0]);

        rewriter.setInsertionPointAfter(next);
        auto pushed = PPRotationOp::create(rewriter, op.getLoc(), op.getPauliProduct(),
                                           op.getRotationKind(), ValueRange{exit});
        rewriter.replaceAllUsesExcept(exit, pushed.getOutQubits()[0], pushed);
        rewriter.eraseOp(op);
        return success();
    }
};

/// Replaces a run of adjacent single-qubit Clifford PPRs on the same qubit by its shortest
/// equivalent sequence, if that is shorter.
struct FuseSingleQubitCliffords : public OpRewritePattern<PPRotationOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(PPRotationOp op, PatternRewriter &rewriter) const override {
        if (!getSingleQubitClifford(op)) {
            return failure();
        }
        // Only match the first Clifford of a run.
        Value input = op.getInQubits()[0];
        Operation *prev = input.getDefiningOp();
        if (getSingleQubitClifford(prev) && input.hasOneUse() &&
            prev->getBlock() == op->getBlock()) {
            return failure();
        }

        SmallVector<PPRotationOp> run{op};
        Matrix product = pprMatrix(*getSingleQubitClifford(op));
        while (run.back().getOutQubits()[0].hasOneUse()) {
            Operation *user = *run.back().getOutQubits()[0].getUsers().begin();
            std::optional<SingleQubitClifford> clifford = getSingleQubitClifford(user);
            if (!clifford || user->getBlock() != op->getBlock()) {
                break;
            }
            run.push_back(cast<PPRotationOp>(user));
            product = multiply(pprMatrix(*clifford), product);
        }

        const CanonicalClifford &canonical = getCanonicalCliffords().at(getKey(product));
        if (canonical.word.size() >= run.size()) {
            return failure();
        }

        LLVM_DEBUG(dbgs() << "Fusing " << run.size() << " Cliffords into " << canonical.word.size()
                          << "\n");

        Location loc = op.getLoc();
        rewriter.setInsertionPoint(op);

        // product = exp(i alpha) canonical, and GlobalPhase(theta) = exp(-i theta).
        double alpha = std::arg(leadingPhase(product) / leadingPhase(canonical.matrix));
        if (std::abs(alpha) > 1e-12) {
            Value phase =
                arith::ConstantOp::create(rewriter, loc, rewriter.getF64FloatAttr(-alpha));
            catalyst::quantum::GlobalPhaseOp::create(rewriter, loc, phase);
        }

        Value qubit = input;
        for (const SingleQubitClifford &g : canonical.word) {
            qubit = PPRotationOp::create(rewriter, loc, ArrayRef<StringRef>{pauliName(g.axis)},
                                         g.rotationKind, ValueRange{qubit})
                        .getOutQubits()[0];
        }

        rewriter.replaceAllUsesWith(run.back().getOutQubits()[0], qubit);
        for (PPRotationOp member : llvm::reverse(run)) {
            rewriter.eraseOp(member);
        }
        return success();
    }
};

} // namespace

namespace catalyst {
namespace pbc {

void populatePushSingleQubitCliffordsPatterns(RewritePatternSet &patterns) {
    patterns.add<PushSingleQubitClifford, FuseSingleQubitCliffords>(patterns.getContext());
}

} // namespace pbc
} // namespace catalyst
