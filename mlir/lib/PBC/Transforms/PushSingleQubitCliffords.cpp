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
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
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
//                   Conjugation by single-qubit Cliffords
//===----------------------------------------------------------------------===//

/// Return `op` if it is an unconditional single-qubit Clifford PPR.
PPRotationOp getSingleQubitClifford(Operation *op) {
    auto ppr = dyn_cast_or_null<PPRotationOp>(op);
    if (!ppr || ppr.getCondition() || ppr.getInQubits().size() != 1 || !ppr.isClifford()) {
        return nullptr;
    }
    return ppr;
}

StringRef getAxis(PPRotationOp clifford) {
    return cast<StringAttr>(clifford.getPauliProduct()[0]).getValue();
}

/// Compute C^† P C for a single-qubit Clifford PPR C and a single-qubit Pauli P. Returns the new
/// Pauli and whether its sign flips.
std::pair<StringRef, bool> conjugate(PPRotationOp clifford, StringRef pauli) {
    constexpr StringLiteral paulis = "XYZ";
    size_t axisIdx = paulis.find(getAxis(clifford));
    size_t pauliIdx = paulis.find(pauli);
    if (axisIdx == StringRef::npos || pauliIdx == StringRef::npos || axisIdx == pauliIdx) {
        return {pauli, false};
    }

    // A Pauli rotation is C = ±i A, so C^† P C = A P A = -P.
    int8_t rotationKind = clifford.getRotationKind();
    if (rotationKind == 2 || rotationKind == -2) {
        return {pauli, true};
    }

    // C = exp(-i s pi/4 A) gives C^† P C = i s A P, which is -s R if (A, P, R) is a cyclic
    // permutation of (X, Y, Z), and s R otherwise.
    bool cyclic = (pauliIdx + 3 - axisIdx) % 3 == 1;
    return {paulis.substr(3 - axisIdx - pauliIdx, 1), cyclic == (rotationKind > 0)};
}

/// Compute D^† P D for the run D of single-qubit Cliffords, given in the order they are applied.
std::pair<StringRef, bool> conjugateByRun(ArrayRef<PPRotationOp> run, StringRef pauli) {
    bool negative = false;
    for (PPRotationOp clifford : llvm::reverse(run)) {
        auto [image, flipped] = conjugate(clifford, pauli);
        pauli = image;
        negative = negative != flipped;
    }
    return {pauli, negative};
}

//===----------------------------------------------------------------------===//
//                  Canonical forms of single-qubit Cliffords
//===----------------------------------------------------------------------===//

// Stabilizer tableaus, e.g. those of stim, drop the global phase, so products of Cliffords are
// computed as 2x2 unitaries here.
using Matrix = std::array<std::complex<double>, 4>;

/// A single-qubit Clifford PPR exp(-i (pi / rotationKind) axis).
struct SingleQubitClifford {
    StringRef axis;
    int8_t rotationKind;
};

SingleQubitClifford getRotation(PPRotationOp clifford) {
    return {getAxis(clifford), clifford.getRotationKind()};
}

Matrix multiply(const Matrix &a, const Matrix &b) {
    return {a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2],
            a[2] * b[1] + a[3] * b[3]};
}

Matrix pprMatrix(const SingleQubitClifford &c) {
    using namespace std::complex_literals;
    static const Matrix paulis[] = {{1, 0, 0, 1}, {0, 1, 1, 0}, {0, -1i, 1i, 0}, {1, 0, 0, -1}};
    double theta = std::numbers::pi / c.rotationKind;
    const Matrix &p = paulis[StringRef("IXYZ").find(c.axis)];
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
        const SingleQubitClifford generators[] = {{"Z", 2},  {"X", 2},  {"Y", 2},
                                                  {"Z", 4},  {"Z", -4}, {"X", 4},
                                                  {"X", -4}, {"Y", 4},  {"Y", -4}};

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

/// The unitary of a run of single-qubit Cliffords, given in the order they are applied.
Matrix getRunMatrix(ArrayRef<PPRotationOp> run) {
    Matrix product{1, 0, 0, 1};
    for (PPRotationOp clifford : run) {
        product = multiply(pprMatrix(getRotation(clifford)), product);
    }
    return product;
}

Matrix power(Matrix base, int64_t exponent) {
    Matrix result{1, 0, 0, 1};
    for (; exponent > 0; exponent >>= 1) {
        if (exponent & 1) {
            result = multiply(base, result);
        }
        base = multiply(base, base);
    }
    return result;
}

/// Apply the single-qubit Clifford `matrix` to `qubit` as its shortest PPR sequence and a global
/// phase, and return the resulting qubit.
Value createClifford(PatternRewriter &rewriter, Location loc, Value qubit, const Matrix &matrix) {
    const CanonicalClifford &canonical = getCanonicalCliffords().at(getKey(matrix));

    // matrix = exp(i alpha) canonical, and GlobalPhase(theta) = exp(-i theta). All phases are
    // multiples of pi/4, so alpha is rounded to emit exact constants.
    constexpr double quarterPi = std::numbers::pi / 4;
    double alpha =
        std::round(std::arg(leadingPhase(matrix) / leadingPhase(canonical.matrix)) / quarterPi) *
        quarterPi;
    if (alpha != 0) {
        Value phase = arith::ConstantOp::create(rewriter, loc, rewriter.getF64FloatAttr(-alpha));
        catalyst::quantum::GlobalPhaseOp::create(rewriter, loc, phase);
    }

    for (const SingleQubitClifford &g : canonical.word) {
        qubit = PPRotationOp::create(rewriter, loc, ArrayRef<StringRef>{g.axis}, g.rotationKind,
                                     ValueRange{qubit})
                    .getOutQubits()[0];
    }
    return qubit;
}

//===----------------------------------------------------------------------===//
//                       Tracing a qubit through operations
//===----------------------------------------------------------------------===//

/// A PBC operation acting on the traced qubit, at position `qubitIdx` of its Pauli product(s).
struct ConjugationSite {
    Operation *op;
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

/// The operand of `op` that is `qubit`, if `qubit` is used exactly once within `op`, including its
/// regions. Uses outside `op`, e.g. in another branch of an enclosing `scf.if`, are ignored.
OpOperand *getSingleOperandUse(Value qubit, Operation *op) {
    OpOperand *operand = nullptr;
    for (OpOperand &use : qubit.getUses()) {
        if (!op->isAncestor(use.getOwner())) {
            continue;
        }
        if (operand || use.getOwner() != op) {
            return nullptr;
        }
        operand = &use;
    }
    return operand;
}

/// Follow `qubit` through `block` up to its terminator, and return its position among the values
/// forwarded by the terminator (`scf.yield` or `scf.condition`).
FailureOr<unsigned> traceToYield(Value qubit, Block *block,
                                 SmallVectorImpl<ConjugationSite> &sites) {
    while (true) {
        Operation *user = getUniqueUserIn(qubit, block);
        if (!user) {
            return failure();
        }
        if (user == block->getTerminator()) {
            OperandRange forwarded = user->getOperands();
            if (auto condition = dyn_cast<scf::ConditionOp>(user)) {
                forwarded = condition.getArgs();
            } else if (!isa<scf::YieldOp>(user)) {
                return failure();
            }
            if (llvm::count(forwarded, qubit) != 1) {
                return failure();
            }
            return static_cast<unsigned>(llvm::find(forwarded, qubit) - forwarded.begin());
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
    auto traceThrough = [&](ValueRange inQubits, ValueRange outQubits) -> LogicalResult {
        if (llvm::count(inQubits, qubit) != 1) {
            return failure();
        }
        unsigned idx = llvm::find(inQubits, qubit) - inQubits.begin();
        sites.push_back({op, idx});
        exit = outQubits[idx];
        return success();
    };
    if (isa<PPRotationOp, PPRotationArbitraryOp, PPMeasurementOp>(op)) {
        auto pbcOp = cast<PBCOpInterface>(op);
        return traceThrough(pbcOp.getInQubits(), pbcOp.getOutQubits());
    }
    if (auto selectPPM = dyn_cast<SelectPPMeasurementOp>(op)) {
        return traceThrough(selectPPM.getInQubits(), selectPPM.getOutQubits());
    }

    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        OpOperand *use = getSingleOperandUse(qubit, op);
        if (!use) {
            return failure();
        }
        unsigned operandNumber = use->getOperandNumber();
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

    if (auto switchOp = dyn_cast<scf::IndexSwitchOp>(op)) {
        std::optional<unsigned> resultIdx;
        for (Region &region : switchOp->getRegions()) {
            FailureOr<unsigned> idx = traceToYield(qubit, &region.front(), sites);
            if (failed(idx) || (resultIdx && *idx != *resultIdx)) {
                return failure();
            }
            resultIdx = *idx;
        }
        exit = switchOp.getResult(*resultIdx);
        return success();
    }

    // The wire runs  init[i] -> before -> condition[j] -> after -> yield[i]  and exits as
    // result[j], so the loop implements B (A B)^n and both regions are conjugated.
    if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
        OpOperand *use = getSingleOperandUse(qubit, op);
        if (!use) {
            return failure();
        }
        unsigned idx = use->getOperandNumber();
        FailureOr<unsigned> conditionIdx =
            traceToYield(whileOp.getBeforeArguments()[idx], whileOp.getBeforeBody(), sites);
        if (failed(conditionIdx)) {
            return failure();
        }
        FailureOr<unsigned> yieldIdx =
            traceToYield(whileOp.getAfterArguments()[*conditionIdx], whileOp.getAfterBody(), sites);
        if (failed(yieldIdx) || *yieldIdx != idx) {
            return failure();
        }
        exit = whileOp.getResult(*conditionIdx);
        return success();
    }

    return failure();
}

/// Conjugate the letter at `qubitIdx` of the Pauli word `product` by the run of single-qubit
/// Cliffords `run`. Returns the new word and whether its sign flips.
std::pair<ArrayAttr, bool> conjugateWord(ArrayAttr product, unsigned qubitIdx,
                                         ArrayRef<PPRotationOp> run, Builder &builder) {
    SmallVector<StringRef> letters(product.getAsValueRange<StringAttr>());
    auto [image, negative] = conjugateByRun(run, letters[qubitIdx]);
    letters[qubitIdx] = image;
    return {builder.getStrArrayAttr(letters), negative};
}

/// Replace the operation at `site` by its conjugate D^† G D for the run D of single-qubit
/// Cliffords.
void conjugateSite(const ConjugationSite &site, ArrayRef<PPRotationOp> run,
                   PatternRewriter &rewriter) {
    if (auto selectPPM = dyn_cast<SelectPPMeasurementOp>(site.op)) {
        auto [product0, negative0] =
            conjugateWord(selectPPM.getPauliProduct_0(), site.qubitIdx, run, rewriter);
        auto [product1, negative1] =
            conjugateWord(selectPPM.getPauliProduct_1(), site.qubitIdx, run, rewriter);
        rewriter.modifyOpInPlace(selectPPM, [&] {
            selectPPM.setPauliProduct_0Attr(product0);
            selectPPM.setPauliProduct_1Attr(product1);
            selectPPM.setNegated_0(selectPPM.getNegated_0() != negative0);
            selectPPM.setNegated_1(selectPPM.getNegated_1() != negative1);
        });
        return;
    }

    auto op = cast<PBCOpInterface>(site.op);
    auto [product, negative] = conjugateWord(op.getPauliProduct(), site.qubitIdx, run, rewriter);

    Value negatedAngle;
    if (auto arbitrary = dyn_cast<PPRotationArbitraryOp>(site.op); arbitrary && negative) {
        rewriter.setInsertionPoint(arbitrary);
        negatedAngle =
            arith::NegFOp::create(rewriter, arbitrary.getLoc(), arbitrary.getArbitraryAngle());
    }

    rewriter.modifyOpInPlace(op, [&] {
        op.setPauliProductAttr(product);
        if (!negative) {
            return;
        }
        if (auto ppr = dyn_cast<PPRotationOp>(site.op)) {
            ppr.setRotationKindAttr(rewriter.getIntegerAttr(
                rewriter.getIntegerType(8, /*isSigned=*/true), -ppr.getRotationKind()));
        } else if (auto arbitrary = dyn_cast<PPRotationArbitraryOp>(site.op)) {
            arbitrary.getArbitraryAngleMutable().assign(negatedAngle);
        } else {
            auto ppm = cast<PPMeasurementOp>(site.op);
            ppm.setNegated(!ppm.getNegated());
        }
    });
}

/// The Pauli words of the operation at `site`.
SmallVector<ArrayAttr, 2> getSiteProducts(const ConjugationSite &site) {
    if (auto selectPPM = dyn_cast<SelectPPMeasurementOp>(site.op)) {
        return {selectPPM.getPauliProduct_0(), selectPPM.getPauliProduct_1()};
    }
    return {cast<PBCOpInterface>(site.op).getPauliProduct()};
}

/// Whether the run D of single-qubit Cliffords commutes with the operations at all `sites`.
bool commutesWithSites(ArrayRef<ConjugationSite> sites, ArrayRef<PPRotationOp> run) {
    return llvm::all_of(sites, [&](const ConjugationSite &site) {
        return llvm::all_of(getSiteProducts(site), [&](ArrayAttr product) {
            StringRef letter = cast<StringAttr>(product[site.qubitIdx]).getValue();
            auto [image, negative] = conjugateByRun(run, letter);
            return image == letter && !negative;
        });
    });
}

//===----------------------------------------------------------------------===//
//                                Patterns
//===----------------------------------------------------------------------===//

/// Rewrites  D ; G  into  (D^† G D) ; D  for the run D of adjacent single-qubit Clifford PPRs that
/// ends in the matched op, followed by an operation G on the same qubit. Moving the run as a whole
/// keeps its Cliffords together, so that they fuse with the next Clifford they meet instead of
/// each travelling on its own.
struct PushSingleQubitClifford : public OpRewritePattern<PPRotationOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(PPRotationOp op, PatternRewriter &rewriter) const override {
        if (!getSingleQubitClifford(op) || getAxis(op) == "I") {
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

        SmallVector<PPRotationOp> run{op};
        while (PPRotationOp prev =
                   getSingleQubitClifford(run.back().getInQubits()[0].getDefiningOp())) {
            if (prev->getBlock() != op->getBlock() || !prev.getOutQubits()[0].hasOneUse()) {
                break;
            }
            run.push_back(prev);
        }
        std::reverse(run.begin(), run.end());

        LLVM_DEBUG(dbgs() << "Pushing " << run.size() << " Cliffords past " << *next << "\n");

        for (const ConjugationSite &site : sites) {
            conjugateSite(site, run, rewriter);
        }
        rewriter.replaceAllUsesWith(qubit, run.front().getInQubits()[0]);

        rewriter.setInsertionPointAfter(next);
        Value pushed = exit;
        Operation *first = nullptr;
        for (PPRotationOp clifford : run) {
            auto copy =
                PPRotationOp::create(rewriter, clifford.getLoc(), clifford.getPauliProduct(),
                                     clifford.getRotationKind(), ValueRange{pushed});
            first = first ? first : copy.getOperation();
            pushed = copy.getOutQubits()[0];
        }
        rewriter.replaceAllUsesExcept(exit, pushed, first);
        for (PPRotationOp clifford : llvm::reverse(run)) {
            rewriter.eraseOp(clifford);
        }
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
        while (run.back().getOutQubits()[0].hasOneUse()) {
            Operation *user = *run.back().getOutQubits()[0].getUsers().begin();
            PPRotationOp clifford = getSingleQubitClifford(user);
            if (!clifford || user->getBlock() != op->getBlock()) {
                break;
            }
            run.push_back(clifford);
        }

        Matrix product = getRunMatrix(run);
        const CanonicalClifford &canonical = getCanonicalCliffords().at(getKey(product));
        if (canonical.word.size() >= run.size()) {
            return failure();
        }

        LLVM_DEBUG(dbgs() << "Fusing " << run.size() << " Cliffords into " << canonical.word.size()
                          << "\n");

        rewriter.setInsertionPoint(op);
        Value qubit = createClifford(rewriter, op.getLoc(), input, product);
        rewriter.replaceAllUsesWith(run.back().getOutQubits()[0], qubit);
        for (PPRotationOp member : llvm::reverse(run)) {
            rewriter.eraseOp(member);
        }
        return success();
    }
};

/// Collect the measurement processes reading the observable `obs`. They must be expectation values
/// or variances, possibly of tensor products containing `obs`. Expectation values are added to
/// `expvals`.
LogicalResult collectObservableReaders(Value obs,
                                       SmallVectorImpl<catalyst::quantum::ExpvalOp> &expvals) {
    for (Operation *user : obs.getUsers()) {
        if (auto expval = dyn_cast<catalyst::quantum::ExpvalOp>(user)) {
            expvals.push_back(expval);
        } else if (auto tensor = dyn_cast<catalyst::quantum::TensorOp>(user)) {
            if (failed(collectObservableReaders(tensor.getObs(), expvals))) {
                return failure();
            }
        } else if (!isa<catalyst::quantum::VarianceOp>(user)) {
            return failure();
        }
    }
    return success();
}

/// Whether the qubit inserted by `insert` is never read again: the register is only deallocated,
/// or used to insert or extract qubits at other static indices.
bool isDiscarded(catalyst::quantum::InsertOp insert) {
    std::optional<uint64_t> idx = insert.getIdxAttr();
    if (!idx) {
        return false;
    }
    auto isOtherIndex = [&](std::optional<uint64_t> other) { return other && *other != *idx; };

    SmallVector<Value> registers{insert.getOutQreg()};
    while (!registers.empty()) {
        Value reg = registers.pop_back_val();
        for (Operation *user : reg.getUsers()) {
            if (isa<catalyst::quantum::DeallocOp>(user)) {
                continue;
            }
            if (auto extract = dyn_cast<catalyst::quantum::ExtractOp>(user);
                extract && isOtherIndex(extract.getIdxAttr())) {
                continue;
            }
            if (auto next = dyn_cast<catalyst::quantum::InsertOp>(user);
                next && isOtherIndex(next.getIdxAttr())) {
                registers.push_back(next.getOutQreg());
                continue;
            }
            return false;
        }
    }
    return true;
}

/// Removes a single-qubit Clifford PPR C whose qubit is afterwards only measured by terminal
/// measurement processes or discarded. A Pauli observable P is replaced by C^† P C, negating the
/// expectation values if needed, and computational basis samples or probabilities are kept if C is
/// diagonal. The runtime applies operations in program order, so C must be removed entirely.
struct AbsorbTerminalClifford : public OpRewritePattern<PPRotationOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(PPRotationOp op, PatternRewriter &rewriter) const override {
        namespace quantum = catalyst::quantum;

        if (!getSingleQubitClifford(op)) {
            return failure();
        }
        bool diagonal = getAxis(op) == "Z" || getAxis(op) == "I";

        // A controlled Clifford entangles its qubit with the controls, so it may only be dropped
        // with the qubit outside of quantum.ctrl regions and of functions that could be called
        // from one.
        auto func = op->getParentOfType<func::FuncOp>();
        bool mayDiscard =
            func && func->hasAttr("quantum.node") && !op->getParentOfType<quantum::CtrlOp>();
        Value qubit = op.getOutQubits()[0];
        if (!mayDiscard && qubit.use_empty()) {
            return failure();
        }

        // The letters of the named observables Identity, PauliX, PauliY and PauliZ, in the order of
        // their enum values.
        constexpr StringLiteral namedPaulis = "IXYZ";
        SmallVector<std::pair<quantum::NamedObsOp, quantum::NamedObservable>> observables;
        SmallVector<quantum::ExpvalOp> negatedExpvals;
        for (Operation *user : qubit.getUsers()) {
            if (user->getBlock() != op->getBlock()) {
                return failure();
            }
            if (auto namedObs = dyn_cast<quantum::NamedObsOp>(user)) {
                if (namedObs.getType() == quantum::NamedObservable::Hadamard) {
                    return failure();
                }
                SmallVector<quantum::ExpvalOp> expvals;
                if (failed(collectObservableReaders(namedObs.getObs(), expvals))) {
                    return failure();
                }
                StringRef letter = namedPaulis.substr(static_cast<size_t>(namedObs.getType()), 1);
                auto [image, negative] = conjugate(op, letter);
                if (negative) {
                    negatedExpvals.append(expvals);
                }
                auto type = static_cast<quantum::NamedObservable>(namedPaulis.find(image));
                observables.push_back({namedObs, type});
                continue;
            }
            if (auto compbasis = dyn_cast<quantum::ComputationalBasisOp>(user)) {
                bool onlySampled = llvm::all_of(compbasis.getObs().getUsers(), [](Operation *u) {
                    return isa<quantum::ProbsOp, quantum::SampleOp, quantum::CountsOp>(u);
                });
                if (!diagonal || !onlySampled) {
                    return failure();
                }
                continue;
            }
            if (mayDiscard && isa<quantum::DeallocQubitOp>(user)) {
                continue;
            }
            if (auto insert = dyn_cast<quantum::InsertOp>(user);
                mayDiscard && insert && isDiscarded(insert)) {
                continue;
            }
            return failure();
        }

        LLVM_DEBUG(dbgs() << "Absorbing terminal " << op << "\n");

        for (auto &[namedObs, type] : observables) {
            rewriter.modifyOpInPlace(namedObs, [&] { namedObs.setType(type); });
        }
        for (quantum::ExpvalOp expval : negatedExpvals) {
            rewriter.setInsertionPointAfter(expval);
            auto negated = arith::NegFOp::create(rewriter, expval.getLoc(), expval.getExpval());
            rewriter.replaceAllUsesExcept(expval.getExpval(), negated, negated);
        }
        rewriter.replaceAllUsesWith(qubit, op.getInQubits()[0]);
        rewriter.eraseOp(op);
        return success();
    }
};

/// The trip count of `forOp`, if its bounds and step are constants. Unlike
/// scf::ForOp::getStaticTripCount, this does not overflow if ub - lb exceeds the bound type.
std::optional<APInt> getTripCount(scf::ForOp forOp) {
    auto lb = getConstantAPIntValue(forOp.getLowerBound());
    auto ub = getConstantAPIntValue(forOp.getUpperBound());
    auto step = getConstantAPIntValue(forOp.getStep());
    if (!lb || !ub || !step) {
        return std::nullopt;
    }
    unsigned width = lb->first.getBitWidth() + 1;
    auto extend = [&](const APInt &value) {
        return forOp.getUnsignedCmp() ? value.zext(width) : value.sext(width);
    };
    APInt lower = extend(lb->first);
    APInt upper = extend(ub->first);
    APInt stride = extend(step->first);
    if (!stride.isStrictlyPositive()) {
        return std::nullopt;
    }
    if (upper.sle(lower)) {
        return APInt(width, 0);
    }
    return (upper - lower + stride - 1).udiv(stride);
}

/// Moves the single-qubit Cliffords D at the end of the body V of an `scf.for` loop with a static
/// trip count n out of the loop, if D commutes with the operations of V on the qubit. Then
/// (D V)^n = D^n V^n, so D is removed from the body and D^n is applied after the loop.
struct PullCliffordsOutOfLoop : public OpRewritePattern<scf::ForOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(scf::ForOp forOp, PatternRewriter &rewriter) const override {
        std::optional<APInt> tripCount = getTripCount(forOp);
        if (!tripCount) {
            return failure();
        }

        Block *body = forOp.getBody();
        auto yield = cast<scf::YieldOp>(body->getTerminator());
        for (auto [idx, iterArg] : llvm::enumerate(forOp.getRegionIterArgs())) {
            if (!isa<catalyst::quantum::QubitType>(iterArg.getType())) {
                continue;
            }

            SmallVector<PPRotationOp> runOps;
            Value value = yield.getOperand(idx);
            while (auto ppr = dyn_cast_or_null<PPRotationOp>(value.getDefiningOp())) {
                if (!getSingleQubitClifford(ppr) || ppr->getBlock() != body || !value.hasOneUse()) {
                    break;
                }
                runOps.push_back(ppr);
                value = ppr.getInQubits()[0];
            }
            if (runOps.empty()) {
                continue;
            }
            std::reverse(runOps.begin(), runOps.end());

            SmallVector<ConjugationSite> sites;
            FailureOr<unsigned> yieldIdx = traceToYield(iterArg, body, sites);
            if (failed(yieldIdx) || *yieldIdx != idx) {
                continue;
            }
            llvm::erase_if(sites, [&](const ConjugationSite &site) {
                return llvm::any_of(runOps,
                                    [&](PPRotationOp op) { return op.getOperation() == site.op; });
            });

            // D^0 is the identity, so a body that never runs can always drop D.
            if (!tripCount->isZero() && !commutesWithSites(sites, runOps)) {
                continue;
            }

            LLVM_DEBUG(dbgs() << "Pulling " << runOps.size() << " Cliffords out of a loop with "
                              << *tripCount << " iterations\n");

            // The orders of all products of single-qubit Clifford PPRs divide 24, and smaller
            // exponents keep the rounding errors of the matrix products small.
            Matrix runPower = power(getRunMatrix(runOps), tripCount->urem(24));
            rewriter.modifyOpInPlace(
                yield, [&] { yield->setOperand(idx, runOps.front().getInQubits()[0]); });
            for (PPRotationOp op : llvm::reverse(runOps)) {
                rewriter.eraseOp(op);
            }

            Value result = forOp.getResult(idx);
            SmallVector<OpOperand *> uses =
                llvm::map_to_vector(result.getUses(), [](OpOperand &use) { return &use; });
            rewriter.setInsertionPointAfter(forOp);
            Value qubit = createClifford(rewriter, forOp.getLoc(), result, runPower);
            for (OpOperand *use : uses) {
                rewriter.modifyOpInPlace(use->getOwner(), [&] { use->set(qubit); });
            }
            return success();
        }
        return failure();
    }
};

} // namespace

namespace catalyst {
namespace pbc {

void populatePushSingleQubitCliffordsPatterns(RewritePatternSet &patterns) {
    patterns.add<PushSingleQubitClifford, FuseSingleQubitCliffords, AbsorbTerminalClifford,
                 PullCliffordsOutOfLoop>(patterns.getContext());
}

} // namespace pbc
} // namespace catalyst
