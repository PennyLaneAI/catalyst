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

#include "PBC/IR/PBCOps.h"

#include "llvm/ADT/TypeSwitch.h" // needed for enums
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Region.h"

#include "QRef/IR/QRefDialect.h"
#include "QRef/IR/QRefOps.h"
#include "Quantum/IR/QuantumDialect.h"
#include "Quantum/IR/QuantumOps.h"

#include <llvm/ADT/StringRef.h>
#include <mlir/IR/Attributes.h>

using namespace mlir;
using namespace catalyst::pbc;

//===----------------------------------------------------------------------===//
// PBC op definitions.
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "PBC/IR/PBCOps.cpp.inc"

//===----------------------------------------------------------------------===//
// PBC op canonicalizers/verifiers helper methods.
//===----------------------------------------------------------------------===//

template <typename OpType> bool isIdentityPPR(OpType op) {
    return llvm::all_of(op.getPauliProduct(), [](mlir::Attribute attr) {
        return llvm::cast<mlir::StringAttr>(attr).getValue() == "I";
    });
}

// An identity PPR exp(-iθI) is the global phase exp(-iθ), i.e. gphase(θ). If the PPR is
// conditional, the phase angle is θ when the condition holds and 0 otherwise.
template <typename OpType> Value getIdentityPPRPhase(OpType op, PatternRewriter &rewriter) {
    Location loc = op.getLoc();
    Value angle;
    if constexpr (std::is_same_v<OpType, PPRotationArbitraryOp>) {
        angle = op.getArbitraryAngle();
    } else {
        double angleValue = llvm::numbers::pi / op.getRotationKind();
        angle = arith::ConstantOp::create(rewriter, loc, rewriter.getF64FloatAttr(angleValue));
    }
    if (Value condition = op.getCondition()) {
        Value zero = arith::ConstantOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
        angle = arith::SelectOp::create(rewriter, loc, condition, angle, zero);
    }
    return angle;
}

template <typename OpType> LogicalResult canonicalizePPROp(OpType op, PatternRewriter &rewriter) {
    if (!isIdentityPPR(op)) {
        return mlir::failure();
    }
    catalyst::quantum::GlobalPhaseOp::create(rewriter, op.getLoc(),
                                             getIdentityPPRPhase(op, rewriter));
    rewriter.replaceOp(op, op.getInQubits());
    return mlir::success();
}

template <typename OpType> LogicalResult verifyPPROp(OpType op) {
    size_t numPauliProduct = op.getPauliProduct().size();

    if (numPauliProduct == 0) {
        return op.emitOpError("Pauli string must be non-empty");
    }

    if (numPauliProduct != op.getQubitOperands().size()) {
        return op.emitOpError("Number of qubits must match number of pauli operators");
    }
    return mlir::success();
}

template <typename OpType> LogicalResult verifyPPMOp(OpType op) {
    if (op.getQubitOperands().size() != op.getPauliProduct().size()) {
        return op.emitOpError("Number of qubits must match number of pauli operators");
    }
    for (Attribute attr : op.getPauliProduct()) {
        StringRef pauli = cast<StringAttr>(attr).getValue();
        if (pauli != "I" && pauli != "X" && pauli != "Y" && pauli != "Z") {
            return op.emitOpError()
                   << "Pauli operator must be I, X, Y or Z, but got \"" << pauli << "\"";
        }
    }
    return mlir::success();
}

template <typename OpType> LogicalResult verifySelectPPMOp(OpType op) {
    if (op.getQubitOperands().size() != op.getPauliProduct_0().size() ||
        op.getQubitOperands().size() != op.getPauliProduct_1().size()) {
        return op.emitOpError("Number of qubits must match number of pauli operators");
    }
    return mlir::success();
}

//===----------------------------------------------------------------------===//
// PBC op verifiers.
//===----------------------------------------------------------------------===//

LogicalResult PPRotationOp::verify() { return verifyPPROp(*this); }

LogicalResult PPRotationArbitraryOp::verify() { return verifyPPROp(*this); }

LogicalResult PPMeasurementOp::verify() { return verifyPPMOp(*this); }

LogicalResult SelectPPMeasurementOp::verify() { return verifySelectPPMOp(*this); }

LogicalResult PrepareStateOp::verify() {
    auto initState = getInitState();
    if (initState == LogicalInitKind::magic || initState == LogicalInitKind::magic_conj) {
        return emitOpError(
            "Magic state cannot be prepared by this operation, use `FabricateOp` instead.");
    }
    return mlir::success();
}

LogicalResult FabricateOp::verify() {
    auto initState = getInitState();
    if (initState == LogicalInitKind::zero || initState == LogicalInitKind::one ||
        initState == LogicalInitKind::plus || initState == LogicalInitKind::minus) {
        return emitOpError("Logical state should not be fabricated, use `PrepareStateOp` instead.");
    }
    return mlir::success();
}

LogicalResult RefPPRotationOp::verify() { return verifyPPROp(*this); }

LogicalResult RefPPMeasurementOp::verify() { return verifyPPMOp(*this); }

LogicalResult RefSelectPPMeasurementOp::verify() { return verifySelectPPMOp(*this); }

LogicalResult RefFabricateOp::verify() {
    auto initState = getInitState();
    if (initState == LogicalInitKind::zero || initState == LogicalInitKind::one ||
        initState == LogicalInitKind::plus || initState == LogicalInitKind::minus) {
        return emitOpError(
            "Logical state should not be fabricated, use `RefPrepareStateOp` instead.");
    }
    return success();
}

LogicalResult RefPrepareStateOp::verify() {
    auto initState = getInitState();
    if (initState == LogicalInitKind::magic || initState == LogicalInitKind::magic_conj) {
        return emitOpError(
            "Magic state cannot be prepared by this operation, use `RefFabricateOp` instead.");
    }
    return success();
}

LogicalResult PPRotationOp::canonicalize(PPRotationOp op, PatternRewriter &rewriter) {
    return canonicalizePPROp(op, rewriter);
}

LogicalResult PPRotationArbitraryOp::canonicalize(PPRotationArbitraryOp op,
                                                  PatternRewriter &rewriter) {
    return canonicalizePPROp(op, rewriter);
}

LogicalResult RefPPRotationOp::canonicalize(RefPPRotationOp op, PatternRewriter &rewriter) {
    if (!isIdentityPPR(op)) {
        return mlir::failure();
    }
    catalyst::qref::GlobalPhaseOp::create(rewriter, op.getLoc(), getIdentityPPRPhase(op, rewriter),
                                          /*adjoint=*/false, /*ctrl_qubits=*/ValueRange{},
                                          /*ctrl_values=*/ValueRange{});
    rewriter.eraseOp(op);
    return mlir::success();
}

void LayerOp::build(OpBuilder &builder, OperationState &result, ValueRange inValues,
                    ValueRange outValues, BodyBuilderFn bodyBuilder) {
    OpBuilder::InsertionGuard guard(builder);
    Location loc = result.location;

    // Set the operands of the layer op
    result.addOperands(inValues);

    // Set the result types of the layer op
    result.addTypes(outValues.getTypes());

    // Create the body region of the layer op
    Region *bodyRegion = result.addRegion();
    Block *bodyBlock = builder.createBlock(bodyRegion);
    for (Value v : inValues) {
        bodyBlock->addArgument(v.getType(), v.getLoc());
    }

    builder.setInsertionPointToStart(bodyBlock);
    bodyBuilder(builder, loc, bodyBlock->getArguments(), outValues);
}

ParseResult LayerOp::parse(OpAsmParser &parser, OperationState &result) {
    auto &builder = parser.getBuilder();

    // Parse the optional initial iteration arguments.
    SmallVector<OpAsmParser::Argument, 4> regionArgs;
    SmallVector<Type, 4> regionTypes;
    SmallVector<OpAsmParser::UnresolvedOperand, 4> operands;

    // Parse assignment list and results type list.
    if (parser.parseAssignmentList(regionArgs, operands) ||
        parser.parseColonTypeList(regionTypes)) {
        return failure();
    }

    if (regionArgs.size() != regionTypes.size()) {
        return parser.emitError(parser.getNameLoc(),
                                "mismatch in number of region-carried values and defined values");
    }

    // Set block argument types, so that they are known when parsing the region.
    for (auto [iterArg, type] : llvm::zip_equal(regionArgs, regionTypes)) {
        iterArg.type = type;
    }

    // Parse the body region
    Region *body = result.addRegion();
    if (parser.parseRegion(*body, regionArgs)) {
        return failure();
    }

    if (!body->hasOneBlock()) {
        return parser.emitError(parser.getNameLoc(), "LayerOp must have exactly one block");
    }

    // Get last operation in the first block and check if it is a pbc.yield op
    auto &block = body->front();
    auto yieldOp = dyn_cast<YieldOp>(block.getTerminator());
    if (!yieldOp) {
        return parser.emitError(parser.getNameLoc(),
                                "LayerOp must have a pbc.yield op as its terminator");
    }

    result.addTypes(yieldOp.getOperandTypes());

    LayerOp::ensureTerminator(*body, builder, result.location);

    // Resolve input operands. This should be done after parsing the region to
    // catch invalid IR where operands were defined inside of the region.
    for (auto argOperandType : llvm::zip_equal(regionArgs, operands, regionTypes)) {
        Type type = std::get<2>(argOperandType);
        std::get<0>(argOperandType).type = type;
        if (parser.resolveOperand(std::get<1>(argOperandType), type, result.operands)) {
            return failure();
        }
    }

    return success();
}

void LayerOp::print(OpAsmPrinter &p) {
    // Prints the initialization list in the form of
    // (%inner = %outer, %inner2 = %outer2, <...>)
    // where 'inner' values are assumed to be region arguments and 'outer' values
    // are regular SSA values.
    Block::BlockArgListType blocksArgs = getBody()->getArguments();
    ValueRange initializers = getInitArgs();

    p << '(';
    llvm::interleaveComma(llvm::zip(blocksArgs, initializers), p,
                          [&](auto it) { p << std::get<0>(it) << " = " << std::get<1>(it); });
    p << ')';

    // Print type(s) that corresponds to the initialization list
    if (!getInitArgs().empty()) {
        p << " : " << getInitArgs().getTypes();
    }
    p << ' ';

    // Print the regions
    p.printRegion(getRegion(),
                  /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/!getInitArgs().empty());
}

//===----------------------------------------------------------------------===//
// Implement ResourceQuantumOpInterface methods.
//===----------------------------------------------------------------------===//
template <typename OpType> static llvm::StringRef getPPRResourceName(OpType op) {
    switch (std::abs(op.getRotationKind())) {
    case 1:
        return "PPR-identity";
    case 2:
        return "PPR-pi/2";
    case 4:
        return "PPR-pi/4";
    case 8:
        return "PPR-pi/8";
    }
    assert(false && "getPPRResourceName: invalid rotation kind");
    return "PPR-invalid";
}

llvm::StringRef PrepareStateOp::getResourceName() { return "pbc.prepare"; }
llvm::StringRef FabricateOp::getResourceName() { return "pbc.fabricate"; }
llvm::StringRef PPRotationOp::getResourceName() { return getPPRResourceName(*this); }
llvm::StringRef PPRotationArbitraryOp::getResourceName() { return "PPR-Phi"; }
llvm::StringRef PPMeasurementOp::getResourceName() { return "PPM"; }
llvm::StringRef SelectPPMeasurementOp::getResourceName() { return "PPM"; }
llvm::StringRef RefPrepareStateOp::getResourceName() { return "pbc.prepare"; }
llvm::StringRef RefFabricateOp::getResourceName() { return "pbc.fabricate"; }
llvm::StringRef RefPPRotationOp::getResourceName() { return getPPRResourceName(*this); }
llvm::StringRef RefPPMeasurementOp::getResourceName() { return "PPM"; }
llvm::StringRef RefSelectPPMeasurementOp::getResourceName() { return "PPM"; }

std::string getDetailedStateName(LogicalInitKind initState) {
    switch (initState) {
    case LogicalInitKind::zero:
        return "|0)";
    case LogicalInitKind::one:
        return "|1)";
    case LogicalInitKind::plus:
        return "|+)";
    case LogicalInitKind::minus:
        return "|-)";
    case LogicalInitKind::plus_i:
        return "|+i)";
    case LogicalInitKind::minus_i:
        return "|-i)";
    case LogicalInitKind::magic:
        return "|M)";
    case LogicalInitKind::magic_conj:
        return "|M†)";
    }
    return "";
}

static std::string getPauliProductString(ArrayAttr pauliProduct) {
    std::string result;
    for (Attribute attr : pauliProduct) {
        if (!result.empty()) {
            result += ',';
        }
        result += cast<StringAttr>(attr).getValue();
    }
    return result;
}

static llvm::StringRef getInitStateResourceDetailedName(MLIRContext *ctx, llvm::StringRef baseName,
                                                        LogicalInitKind initState) {
    return StringAttr::get(ctx, std::string(baseName) + "[" + getDetailedStateName(initState) + "]")
        .getValue();
}

static llvm::StringRef getPauliProductResourceDetailedName(MLIRContext *ctx,
                                                           llvm::StringRef baseName,
                                                           ArrayAttr pauliProduct) {
    return StringAttr::get(ctx,
                           std::string(baseName) + "[" + getPauliProductString(pauliProduct) + "]")
        .getValue();
}

static llvm::StringRef getSelectPauliProductResourceDetailedName(MLIRContext *ctx,
                                                                 llvm::StringRef baseName,
                                                                 ArrayAttr pauliProduct0,
                                                                 ArrayAttr pauliProduct1) {
    return StringAttr::get(ctx, std::string(baseName) + "[" + getPauliProductString(pauliProduct0) +
                                    ":" + getPauliProductString(pauliProduct1) + "]")
        .getValue();
}

llvm::StringRef PrepareStateOp::getResourceDetailedName() {
    return getInitStateResourceDetailedName(getContext(), getResourceName(), getInitState());
}
llvm::StringRef FabricateOp::getResourceDetailedName() {
    return getInitStateResourceDetailedName(getContext(), getResourceName(), getInitState());
}
llvm::StringRef PPRotationOp::getResourceDetailedName() {
    return getPauliProductResourceDetailedName(getContext(), getResourceName(), getPauliProduct());
}
llvm::StringRef PPRotationArbitraryOp::getResourceDetailedName() {
    return getPauliProductResourceDetailedName(getContext(), getResourceName(), getPauliProduct());
}
llvm::StringRef PPMeasurementOp::getResourceDetailedName() {
    return getPauliProductResourceDetailedName(getContext(), getResourceName(), getPauliProduct());
}
llvm::StringRef SelectPPMeasurementOp::getResourceDetailedName() {
    return getSelectPauliProductResourceDetailedName(getContext(), getResourceName(),
                                                     getPauliProduct_0(), getPauliProduct_1());
}

llvm::StringRef RefPrepareStateOp::getResourceDetailedName() {
    return getInitStateResourceDetailedName(getContext(), getResourceName(), getInitState());
}
llvm::StringRef RefFabricateOp::getResourceDetailedName() {
    return getInitStateResourceDetailedName(getContext(), getResourceName(), getInitState());
}
llvm::StringRef RefPPRotationOp::getResourceDetailedName() {
    return getPauliProductResourceDetailedName(getContext(), getResourceName(), getPauliProduct());
}
llvm::StringRef RefPPMeasurementOp::getResourceDetailedName() {
    return getPauliProductResourceDetailedName(getContext(), getResourceName(), getPauliProduct());
}
llvm::StringRef RefSelectPPMeasurementOp::getResourceDetailedName() {
    return getSelectPauliProductResourceDetailedName(getContext(), getResourceName(),
                                                     getPauliProduct_0(), getPauliProduct_1());
}

static std::string getPauliWord(ArrayAttr pauliProduct) {
    std::string word;
    for (Attribute attr : pauliProduct) {
        word += cast<StringAttr>(attr).getValue();
    }
    return word;
}

static DictionaryAttr getInitStateStaticData(MLIRContext *ctx, LogicalInitKind initState) {
    Builder builder(ctx);
    return builder.getDictionaryAttr(builder.getNamedAttr(
        "init_state", builder.getStringAttr(stringifyLogicalInitKind(initState))));
}

static DictionaryAttr getPauliProductStaticData(MLIRContext *ctx, ArrayAttr pauliProduct) {
    Builder builder(ctx);
    return builder.getDictionaryAttr(
        builder.getNamedAttr("pauli_word", builder.getStringAttr(getPauliWord(pauliProduct))));
}

static DictionaryAttr getSelectPauliProductStaticData(MLIRContext *ctx, ArrayAttr pauliProduct0,
                                                      ArrayAttr pauliProduct1) {
    Builder builder(ctx);
    return builder.getDictionaryAttr(
        {builder.getNamedAttr("pauli_word_0", builder.getStringAttr(getPauliWord(pauliProduct0))),
         builder.getNamedAttr("pauli_word_1", builder.getStringAttr(getPauliWord(pauliProduct1)))});
}

DictionaryAttr PrepareStateOp::getResourceStaticData() {
    return getInitStateStaticData(getContext(), getInitState());
}
DictionaryAttr FabricateOp::getResourceStaticData() {
    return getInitStateStaticData(getContext(), getInitState());
}
DictionaryAttr PPRotationOp::getResourceStaticData() {
    return getPauliProductStaticData(getContext(), getPauliProduct());
}
DictionaryAttr PPRotationArbitraryOp::getResourceStaticData() {
    return getPauliProductStaticData(getContext(), getPauliProduct());
}
DictionaryAttr PPMeasurementOp::getResourceStaticData() {
    return getPauliProductStaticData(getContext(), getPauliProduct());
}
DictionaryAttr SelectPPMeasurementOp::getResourceStaticData() {
    return getSelectPauliProductStaticData(getContext(), getPauliProduct_0(), getPauliProduct_1());
}

DictionaryAttr RefPrepareStateOp::getResourceStaticData() {
    return getInitStateStaticData(getContext(), getInitState());
}
DictionaryAttr RefFabricateOp::getResourceStaticData() {
    return getInitStateStaticData(getContext(), getInitState());
}
DictionaryAttr RefPPRotationOp::getResourceStaticData() {
    return getPauliProductStaticData(getContext(), getPauliProduct());
}
DictionaryAttr RefPPMeasurementOp::getResourceStaticData() {
    return getPauliProductStaticData(getContext(), getPauliProduct());
}
DictionaryAttr RefSelectPPMeasurementOp::getResourceStaticData() {
    return getSelectPauliProductStaticData(getContext(), getPauliProduct_0(), getPauliProduct_1());
}

// TODO: Once PBC's interface is improved, we can remove these implementation
// and only implement one in the interface definition.
uint64_t PrepareStateOp::getResourceNumQubits() { return 0; }
uint64_t FabricateOp::getResourceNumQubits() { return 0; }
uint64_t PPRotationOp::getResourceNumQubits() { return getInQubits().size(); }
uint64_t PPRotationArbitraryOp::getResourceNumQubits() { return getInQubits().size(); }
uint64_t PPMeasurementOp::getResourceNumQubits() { return getInQubits().size(); }
uint64_t SelectPPMeasurementOp::getResourceNumQubits() { return getInQubits().size(); }
uint64_t RefPPRotationOp::getResourceNumQubits() { return getQubits().size(); }
uint64_t RefPPMeasurementOp::getResourceNumQubits() { return getQubits().size(); }
uint64_t RefSelectPPMeasurementOp::getResourceNumQubits() { return getQubits().size(); }
uint64_t RefPrepareStateOp::getResourceNumQubits() { return 0; }
uint64_t RefFabricateOp::getResourceNumQubits() { return 0; }

uint64_t PrepareStateOp::getResourceNumCtrlQubits() { return 0; }
uint64_t FabricateOp::getResourceNumCtrlQubits() { return 0; }
uint64_t PPRotationOp::getResourceNumCtrlQubits() { return 0; }
uint64_t PPRotationArbitraryOp::getResourceNumCtrlQubits() { return 0; }
uint64_t PPMeasurementOp::getResourceNumCtrlQubits() { return 0; }
uint64_t SelectPPMeasurementOp::getResourceNumCtrlQubits() { return 0; }
uint64_t RefPPRotationOp::getResourceNumCtrlQubits() { return 0; }
uint64_t RefPPMeasurementOp::getResourceNumCtrlQubits() { return 0; }
uint64_t RefSelectPPMeasurementOp::getResourceNumCtrlQubits() { return 0; }
uint64_t RefPrepareStateOp::getResourceNumCtrlQubits() { return 0; }
uint64_t RefFabricateOp::getResourceNumCtrlQubits() { return 0; }

uint64_t PrepareStateOp::getResourceNumParams() { return 0; }
uint64_t FabricateOp::getResourceNumParams() { return 0; }
uint64_t PPRotationOp::getResourceNumParams() { return 0; }
uint64_t PPRotationArbitraryOp::getResourceNumParams() { return 0; }
uint64_t PPMeasurementOp::getResourceNumParams() { return 0; }
uint64_t SelectPPMeasurementOp::getResourceNumParams() { return 0; }
uint64_t RefPPRotationOp::getResourceNumParams() { return 0; }
uint64_t RefPPMeasurementOp::getResourceNumParams() { return 0; }
uint64_t RefSelectPPMeasurementOp::getResourceNumParams() { return 0; }
uint64_t RefPrepareStateOp::getResourceNumParams() { return 0; }
uint64_t RefFabricateOp::getResourceNumParams() { return 0; }

//===----------------------------------------------------------------------===//
// Implement ResourceAllocQubitOpInterface methods.
//===----------------------------------------------------------------------===//

uint64_t PrepareStateOp::getResourceNumAllocQubits() { return getOutQubits().size(); }
uint64_t FabricateOp::getResourceNumAllocQubits() { return getOutQubits().size(); }
uint64_t RefPrepareStateOp::getResourceNumAllocQubits() { return getOutQubits().size(); }
uint64_t RefFabricateOp::getResourceNumAllocQubits() { return getOutQubits().size(); }
