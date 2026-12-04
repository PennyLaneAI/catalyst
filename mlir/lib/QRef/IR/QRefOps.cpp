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

#include "QRef/IR/QRefOps.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"

#include "MBQC/IR/MBQCOps.h"
#include "PBC/IR/PBCOps.h"
#include "QRef/IR/QRefDialect.h"
#include "QRef/IR/QRefInterfaces.h"
#include "QRef/IR/QRefTypes.h"
#include "Quantum/IR/QuantumInterfaces.h"
#include "Quantum/IR/QuantumTypes.h"

#include "StringConstants.h"

using namespace mlir;
using namespace catalyst::qref;

//===----------------------------------------------------------------------===//
// QRef op definitions.
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "QRef/IR/QRefOps.cpp.inc"

namespace catalyst::qref {

// Utils
static LogicalResult verifyTensorResult(Type ty, int64_t length0, int64_t length1) {
    ShapedType tensor = cast<ShapedType>(ty);
    if (!tensor.hasStaticShape() || tensor.getShape().size() != 2 ||
        tensor.getShape()[0] != length0 || tensor.getShape()[1] != length1) {
        return failure();
    }

    return success();
}

//===----------------------------------------------------------------------===//
// QRef op canonicalizers.
//===----------------------------------------------------------------------===//
LogicalResult AllocOp::canonicalize(AllocOp alloc, mlir::PatternRewriter &rewriter) {
    if (alloc->use_empty()) {
        rewriter.eraseOp(alloc);
        return success();
    }

    return failure();
}

LogicalResult AllocQubitOp::canonicalize(AllocQubitOp allocQb, mlir::PatternRewriter &rewriter) {
    if (allocQb->use_empty()) {
        rewriter.eraseOp(allocQb);
        return success();
    }

    return failure();
}

LogicalResult DeallocOp::canonicalize(DeallocOp dealloc, mlir::PatternRewriter &rewriter) {
    if (auto alloc = dyn_cast_if_present<AllocOp>(dealloc.getQreg().getDefiningOp())) {
        if (dealloc.getQreg().hasOneUse()) {
            rewriter.eraseOp(dealloc);
            rewriter.eraseOp(alloc);
            return success();
        }
    }

    return failure();
}

LogicalResult DeallocQubitOp::canonicalize(DeallocQubitOp deallocQb,
                                           mlir::PatternRewriter &rewriter) {
    if (auto allocQb = dyn_cast_if_present<AllocQubitOp>(deallocQb.getQubit().getDefiningOp())) {
        if (allocQb.getQubit().hasOneUse()) {
            rewriter.eraseOp(deallocQb);
            rewriter.eraseOp(allocQb);
            return success();
        }
    }

    return failure();
}

template <typename IndexingOp> LogicalResult foldConstantIndexingOp(IndexingOp op, Attribute idx) {
    // Prefer using an attribute when the index is constant.
    bool hasNoIdxAttr = !op.getIdxAttr().has_value();
    bool isConstantIdx = isa_and_nonnull<IntegerAttr>(idx);
    if (hasNoIdxAttr && isConstantIdx) {
        auto constantIdx = cast<IntegerAttr>(idx);
        op.setIdxAttr(constantIdx.getValue().getSExtValue());

        // Remove the dynamic Value
        op.getIdxMutable().clear();
        return success();
    }
    return failure();
}

OpFoldResult GetOp::fold(FoldAdaptor adaptor) {
    if (succeeded(foldConstantIndexingOp(*this, adaptor.getIdx()))) {
        return getResult();
    }
    // Returning nullptr tells the caller the op was unchanged.
    return nullptr;
}

OpFoldResult CastOp::fold(FoldAdaptor adaptor) {
    // A cast to the same type is a no-op.
    if (getSource().getType() == getType()) {
        return getSource();
    }
    // Returning nullptr tells the caller the op was unchanged.
    return nullptr;
}

//===----------------------------------------------------------------------===//
// QRef op verifiers.
//===----------------------------------------------------------------------===//

static const mlir::StringSet<> validPauliWords = {"X", "Y", "Z", "I"};

LogicalResult AllocOp::verify() {
    if (!(getNqubits() || getNqubitsAttr().has_value())) {
        return emitOpError() << "expected op to have a non-null allocation size";
    }

    if (getNqubits() && getNqubitsAttr().has_value()) {
        return emitOpError() << "must have a single allocation size";
    }

    QuregType type = getQreg().getType();
    if (auto size = getNqubits()) {
        // Dynamic
        if (!type.isDynamic() || type.getSize().getInt() != mlir::ShapedType::kDynamic) {
            return emitOpError() << "expected result to have dynamic allocation size !qref.qreg<?>";
        }
    }

    else if (auto size = getNqubitsAttr()) {
        // Static
        if (!type.isStatic() || type.getSize().getInt() != size) {
            return emitOpError() << "expected result to have static allocation size !qref.qreg<"
                                 << *size << ">";
        }
    }

    return success();
}

LogicalResult CastOp::verify() {
    QuregType sourceType = getSource().getType();
    QuregType resultType = getResult().getType();
    if (sourceType.isStatic() && resultType.isStatic() &&
        sourceType.getSize().getInt() != resultType.getSize().getInt()) {
        return emitOpError() << "cannot cast between registers of different static sizes, "
                             << sourceType << " and " << resultType;
    }
    return success();
}

LogicalResult CustomOp::verify() {
    if (getQubits().size() == 0) {
        return emitOpError("expected op to have at least one qubit");
    }

    return success();
}

/// Verify that a name -> dense-i64-index dictionary is in-bounds and covers every
/// index in `[0, numInputs)`. No-op when `dict` is null (attribute absent).
static LogicalResult verifyDenseI64DictCoversAll(Operation *op, DictionaryAttr dict,
                                                 StringRef mapName, size_t numInputs,
                                                 StringRef boundsNoun, StringRef coverageNoun) {
    if (!dict) {
        return success();
    }

    llvm::SmallDenseSet<int64_t> covered;
    for (NamedAttribute namedAttr : dict) {
        auto denseArray = cast<DenseI64ArrayAttr>(namedAttr.getValue());
        for (int64_t idx : denseArray.asArrayRef()) {
            if (idx < 0 || idx >= static_cast<int64_t>(numInputs)) {
                return op->emitOpError()
                       << mapName << " index is out of bounds with respect to " << boundsNoun
                       << ": " << idx << " is not in [0, " << numInputs << ")";
            }
            covered.insert(idx);
        }
    }
    if (covered.size() != numInputs) {
        return op->emitOpError() << mapName << " must cover all " << coverageNoun << ": expected "
                                 << numInputs << ", got " << covered.size();
    }
    return success();
}

LogicalResult OperatorOp::verify() {
    const bool hasQregMode = static_cast<bool>(getQreg());
    const bool hasQubitMode = !getQubits().empty();

    // At most one mode must be used: explicit qubits or qreg-based addressing.
    if (hasQregMode && hasQubitMode) {
        return emitOpError() << "must use either qubits or registers, but not both";
    }

    if (!getForwardArgs().empty() && !getUID()) {
        return emitOpError() << "forward_args can only be present when UID is provided";
    }

    const bool hasQubitControls = !getCtrlQubits().empty() || !getCtrlValues().empty();
    const bool hasQregControls =
        static_cast<bool>(getArrCtrlIndices()) || static_cast<bool>(getArrCtrlValues());

    if (hasQubitControls && hasQregControls) {
        return emitOpError() << "cannot mix qubit controls (ctrl_qubits/ctrl_values) "
                             << "with register controls (arr_ctrl_indices/arr_ctrl_values)";
    }

    if (static_cast<bool>(getArrCtrlIndices()) != static_cast<bool>(getArrCtrlValues())) {
        return emitOpError()
               << "arr_ctrl_indices and arr_ctrl_values must either both be present or both absent";
    }

    if (hasQregControls) {
        auto ctrlIndType = cast<ShapedType>(getArrCtrlIndices().getType());
        auto ctrlValType = cast<ShapedType>(getArrCtrlValues().getType());
        if (ctrlIndType.getShape()[0] != ctrlValType.getShape()[0]) {
            return emitOpError() << "number of input control qubits (" << ctrlIndType.getShape()[0]
                                 << ") and control values (" << ctrlValType.getShape()[0]
                                 << ") must be the same";
        }
    }

    if (failed(verifyDenseI64DictCoversAll(getOperation(), getParamMapAttr(), "param_map",
                                           getParams().size(), "params", "params when provided"))) {
        return failure();
    }

    const size_t numTargets = hasQregMode ? getArrQubitIndices().size() : getQubits().size();
    const char *boundsNoun = hasQregMode ? "index arrays" : "qubits";
    const char *coverageNoun =
        hasQregMode ? "index arrays in register mode" : "qubit values in qubit mode";
    return verifyDenseI64DictCoversAll(getOperation(), getQubitMapAttr(), "qubit_map", numTargets,
                                       boundsNoun, coverageNoun);
}

LogicalResult PauliRotOp::verify() {
    size_t pauliWordLength = getPauliProduct().size();
    size_t numQubits = getQubits().size();
    if (pauliWordLength != numQubits) {
        return emitOpError() << "length of Pauli word (" << pauliWordLength
                             << ") and number of qubits (" << numQubits << ") must be the same";
    }

    if (!llvm::all_of(getPauliProduct(), [](mlir::Attribute attr) {
            auto pauliStr = llvm::cast<mlir::StringAttr>(attr);
            return validPauliWords.contains(pauliStr.getValue());
        })) {
        return emitOpError() << "Only \"X\", \"Y\", \"Z\", and \"I\" are valid Pauli words.";
    }

    return success();
}

LogicalResult QubitUnitaryOp::verify() {
    size_t dim = 1 << getQubits().size();
    if (failed(verifyTensorResult(cast<ShapedType>(getMatrix().getType()), dim, dim))) {
        return emitOpError("The Unitary matrix must be of size 2^(num_qubits) * 2^(num_qubits)");
    }

    return success();
}

LogicalResult MeasurementOp::verify() {
    const bool hasQregMode = static_cast<bool>(getQreg());

    if (hasQregMode && !getQubits().empty()) {
        return emitOpError("must use either qubits or registers, but not both");
    }
    if (!hasQregMode && !getArrQubitIndices().empty()) {
        return emitOpError("index arrays require a register");
    }

    auto isClassical = [](Type type) {
        bool classical = true;
        type.walk([&](Type nested) {
            if (isa<QRefDialect, catalyst::quantum::QuantumDialect>(nested.getDialect())) {
                classical = false;
            }
        });
        return classical;
    };
    for (Type type : getParams().getTypes()) {
        if (!isClassical(type)) {
            return emitOpError("params must have classical types, got ") << type;
        }
    }
    for (Type type : getMres().getTypes()) {
        if (!isClassical(type)) {
            return emitOpError("mres must have classical types, got ") << type;
        }
    }

    if (failed(verifyDenseI64DictCoversAll(getOperation(), getParamMapAttr(), "param_map",
                                           getParams().size(), "params", "params when provided"))) {
        return failure();
    }

    const size_t numTargets = hasQregMode ? getArrQubitIndices().size() : getQubits().size();
    if (numTargets == 0) {
        return emitOpError("expected at least one target qubit");
    }
    const char *boundsNoun = hasQregMode ? "index arrays" : "qubits";
    const char *coverageNoun =
        hasQregMode ? "index arrays in register mode" : "qubit values in qubit mode";
    return verifyDenseI64DictCoversAll(getOperation(), getQubitMapAttr(), "qubit_map", numTargets,
                                       boundsNoun, coverageNoun);
}

LogicalResult AdjointOp::verify() {
    auto res = this->getRegion().walk(
        [](catalyst::quantum::MeasurementProcess op) { return WalkResult::interrupt(); });

    if (res.wasInterrupted()) {
        return emitOpError("quantum measurements are not allowed in the adjoint regions");
    }

    Block &b = this->getRegion().front();
    if (b.getNumArguments() != 0) {
        return emitOpError("qref.adjoint op must have no arguments on its block");
    }

    return success();
}

LogicalResult CtrlOp::verify() {
    auto noMeasureWalkRes = this->getRegion().walk([](Operation *op) {
        return isa<quantum::MeasurementProcess, MeasureOp, pbc::RefPPMeasurementOp,
                   mbqc::RefMeasureInBasisOp>(op)
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
    });

    if (noMeasureWalkRes.wasInterrupted()) {
        return emitOpError("quantum measurements are not allowed in the ctrl regions");
    }

    Block &b = this->getRegion().front();
    if (b.getNumArguments() != 0) {
        return emitOpError("qref.ctrl op must have no arguments on its block");
    }

    if (this->getCtrlValues().size() != this->getCtrlQubits().size()) {
        return emitOpError("Ctrl op number of control values must be the same as the number of "
                           "control qubits");
    }
    if (getWorkWireType() != catalyst::CTRL_WORK_WIRE_TYPE_BORROWED &&
        getWorkWireType() != catalyst::CTRL_WORK_WIRE_TYPE_ZEROED) {
        return emitOpError("work_wire_type must be either \"")
               << catalyst::CTRL_WORK_WIRE_TYPE_BORROWED << "\" or \""
               << catalyst::CTRL_WORK_WIRE_TYPE_ZEROED << "\"";
    }

    llvm::SmallDenseSet<Value> regionCtrlQubits(getCtrlQubits().begin(), getCtrlQubits().end());
    auto noOverlappingCtrlQubitWalkRes = this->getRegion().walk([regionCtrlQubits](QuantumGate op) {
        for (Value opCtrlQubit : op.getCtrlQubitOperands()) {
            if (regionCtrlQubits.contains(opCtrlQubit)) {
                return WalkResult::interrupt();
            }
        }
        return WalkResult::advance();
    });

    if (noOverlappingCtrlQubitWalkRes.wasInterrupted()) {
        return emitOpError("Ctrl op ctrl qubits must not reappear as the individual gates' ctrl "
                           "qubits inside the ctrl region");
    }

    return success();
}

LogicalResult ComputationalBasisOp::verify() {
    if ((getQubits().size() != 0) && (getQreg() != nullptr)) {
        return emitOpError()
               << "computational basis op cannot simultaneously take in both qubits and quregs";
    }

    return success();
}

LogicalResult HermitianOp::verify() {
    size_t dim = std::pow(2, getQubits().size());
    if (failed(verifyTensorResult(cast<ShapedType>(getMatrix().getType()), dim, dim))) {
        return emitOpError("The Hermitian matrix must be of size 2^(num_qubits) * 2^(num_qubits)");
    }

    return success();
}

//===----------------------------------------------------------------------===//
// Quantum op builders.
//===----------------------------------------------------------------------===//

void MeasurementOp::build(OpBuilder &builder, OperationState &state, TypeRange mres,
                          llvm::StringRef op_name, ValueRange params, ValueRange qubits,
                          DictionaryAttr static_data, DictionaryAttr param_map,
                          DictionaryAttr qubit_map) {
    build(builder, state, mres, op_name, params, qubits, Value(), ValueRange(), static_data,
          param_map, qubit_map);
}

void MeasurementOp::build(OpBuilder &builder, OperationState &state, TypeRange mres,
                          llvm::StringRef op_name, ValueRange params, Value qreg,
                          ValueRange arr_qubit_indices, DictionaryAttr static_data,
                          DictionaryAttr param_map, DictionaryAttr qubit_map) {
    build(builder, state, mres, op_name, params, ValueRange(), qreg, arr_qubit_indices, static_data,
          param_map, qubit_map);
}

void OperatorOp::build(OpBuilder &odsBuilder, OperationState &odsState, llvm::StringRef op_name,
                       ValueRange params, ValueRange qubits, ValueRange ctrl_qubits,
                       ValueRange ctrl_values, ValueRange forward_args, bool adjoint,
                       std::optional<int64_t> UID, DictionaryAttr static_data,
                       DictionaryAttr param_map, DictionaryAttr qubit_map) {
    IntegerAttr uidAttr = UID ? odsBuilder.getI64IntegerAttr(*UID) : IntegerAttr();

    build(odsBuilder, odsState,
          /*op_name=*/op_name,
          /*params=*/params,
          /*forward_args=*/forward_args,
          /*qubits=*/qubits,
          /*ctrl_qubits=*/ctrl_qubits,
          /*ctrl_values=*/ctrl_values,
          /*qreg=*/Value(),
          /*arr_qubit_indices=*/ValueRange(),
          /*arr_ctrl_indices=*/Value(),
          /*arr_ctrl_values=*/Value(),
          /*adjoint=*/adjoint,
          /*UID=*/uidAttr,
          /*static_data=*/static_data,
          /*param_map=*/param_map,
          /*qubit_map=*/qubit_map);
}

void OperatorOp::build(OpBuilder &odsBuilder, OperationState &odsState, llvm::StringRef op_name,
                       ValueRange params, Value qreg, ValueRange arr_qubit_indices,
                       Value arr_ctrl_indices, Value arr_ctrl_values, ValueRange forward_args,
                       bool adjoint, std::optional<int64_t> UID, DictionaryAttr static_data,
                       DictionaryAttr param_map, DictionaryAttr qubit_map) {
    IntegerAttr uidAttr = UID ? odsBuilder.getI64IntegerAttr(*UID) : IntegerAttr();

    build(odsBuilder, odsState,
          /*op_name=*/op_name,
          /*params=*/params,
          /*forward_args=*/forward_args,
          /*qubits=*/ValueRange(),
          /*ctrl_qubits=*/ValueRange(),
          /*ctrl_values=*/ValueRange(),
          /*qreg=*/qreg,
          /*arr_qubit_indices=*/arr_qubit_indices,
          /*arr_ctrl_indices=*/arr_ctrl_indices,
          /*arr_ctrl_values=*/arr_ctrl_values,
          /*adjoint=*/adjoint,
          /*UID=*/uidAttr,
          /*static_data=*/static_data,
          /*param_map=*/param_map,
          /*qubit_map=*/qubit_map);
}

//===----------------------------------------------------------------------===//
// Quantum op printers/parsers.
//===----------------------------------------------------------------------===//

static void printDenseI64ArrayAsList(OpAsmPrinter &p, DenseI64ArrayAttr attr) {
    p << "[";
    llvm::interleaveComma(attr.asArrayRef(), p, [&](int64_t value) { p << value; });
    p << "]";
}

static void printDictionaryWithDenseI64Lists(OpAsmPrinter &p, DictionaryAttr dict) {
    p << "{";
    llvm::interleaveComma(dict, p, [&](NamedAttribute namedAttr) {
        p.printKeywordOrString(namedAttr.getName().strref());
        p << " = ";
        if (auto denseArray = dyn_cast<DenseI64ArrayAttr>(namedAttr.getValue())) {
            printDenseI64ArrayAsList(p, denseArray);
        } else {
            p << namedAttr.getValue();
        }
    });
    p << "}";
}

static ParseResult parseDenseI64ArrayDictionary(OpAsmParser &parser, Builder &builder,
                                                DictionaryAttr &dict) {
    NamedAttrList attrs;
    auto parseDictEntry = [&]() -> ParseResult {
        StringRef key;
        SmallVector<int64_t> values;
        auto parseArrayValue = [&]() -> ParseResult {
            int64_t value = 0;
            if (parser.parseInteger(value)) {
                return failure();
            }
            values.push_back(value);
            return success();
        };

        if (parser.parseKeyword(&key) || parser.parseEqual() ||
            parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Square, parseArrayValue)) {
            return failure();
        }
        attrs.append(builder.getStringAttr(key), builder.getDenseI64ArrayAttr(values));
        return success();
    };

    if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Braces, parseDictEntry)) {
        return failure();
    }
    dict = attrs.getDictionary(parser.getContext());
    return success();
}

void MeasurementOp::print(OpAsmPrinter &p) {
    // 1. Measurement name
    p << " ";
    p.printAttributeWithoutType(getOpNameAttr());

    auto printTypedOperands = [&](ValueRange operands) {
        llvm::interleaveComma(operands, p,
                              [&](Value value) { p << value << ": " << value.getType(); });
    };

    // 2. Variadic Inputs: (%arg0 : type, ...)
    p << "(";
    printTypedOperands(getParams());
    p << ")";

    // 3. Qubits or (Qreg and indices)
    if (Value qreg = getQreg()) {
        p << " quregs(" << qreg << ": " << qreg.getType() << ") indices(";
        printTypedOperands(getArrQubitIndices());
        p << ")";
    } else {
        p << " qubits(" << getQubits() << ")";
    }

    // 4. Optional static data
    if (Attribute staticData = getStaticDataAttr()) {
        p << " static_data = " << staticData;
    }

    // 5. Optional frontend maps
    if (getParamMapAttr()) {
        p << " param_map = ";
        printDictionaryWithDenseI64Lists(p, getParamMap());
    }
    if (getQubitMapAttr()) {
        p << " qubit_map = ";
        printDictionaryWithDenseI64Lists(p, getQubitMap());
    }

    // 6. Optional metadata
    p.printOptionalAttrDict((*this)->getAttrs(),
                            {"op_name", "static_data", "param_map", "qubit_map",
                             "operandSegmentSizes", "resultSegmentSizes"});
    p << " : ";

    // 7. Result types (always parenthesized)
    p << "(";
    llvm::interleaveComma(getOperation()->getResultTypes(), p);
    p << ")";
}

ParseResult MeasurementOp::parse(OpAsmParser &parser, OperationState &result) {
    Builder &builder = parser.getBuilder();
    auto *ctx = parser.getContext();
    auto loc = parser.getCurrentLocation();

    // 1. Parse measurement name
    std::string name;
    if (parser.parseString(&name)) {
        return failure();
    }
    result.addAttribute("op_name", builder.getStringAttr(name));

    SmallVector<OpAsmParser::UnresolvedOperand> params, qubits, indices;
    SmallVector<Type> paramTypes, indexTypes, resultTypes;
    auto parseTypedOperands = [&](auto &operands, auto &types) {
        return parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, [&]() -> ParseResult {
            OpAsmParser::UnresolvedOperand operand;
            Type type;
            if (parser.parseOperand(operand) || parser.parseColonType(type)) {
                return failure();
            }
            operands.push_back(operand);
            types.push_back(type);
            return success();
        });
    };

    // 2. Parse variadic params: (%arg0: type, ...)
    if (parseTypedOperands(params, paramTypes)) {
        return failure();
    }

    // 3. Parse qubits or (qreg and indices)
    SmallVector<OpAsmParser::UnresolvedOperand> qregs;
    Type qregType;
    if (succeeded(parser.parseOptionalKeyword("qubits"))) {
        if (parser.parseOperandList(qubits, OpAsmParser::Delimiter::Paren)) {
            return failure();
        }
    } else {
        OpAsmParser::UnresolvedOperand qreg;
        if (parser.parseKeyword("quregs") || parser.parseLParen() || parser.parseOperand(qreg) ||
            parser.parseColonType(qregType) || parser.parseRParen() ||
            parser.parseKeyword("indices") || parseTypedOperands(indices, indexTypes)) {
            return failure();
        }
        qregs.push_back(qreg);
    }

    // 4. Optional static data
    if (succeeded(parser.parseOptionalKeyword("static_data"))) {
        DictionaryAttr staticData;
        if (parser.parseEqual() ||
            parser.parseAttribute(staticData, "static_data", result.attributes)) {
            return failure();
        }
    }

    // 5. Optional frontend maps
    if (succeeded(parser.parseOptionalKeyword("param_map"))) {
        DictionaryAttr paramMap;
        if (parser.parseEqual() || parseDenseI64ArrayDictionary(parser, builder, paramMap)) {
            return failure();
        }
        result.addAttribute("param_map", paramMap);
    }
    if (succeeded(parser.parseOptionalKeyword("qubit_map"))) {
        DictionaryAttr qubitMap;
        if (parser.parseEqual() || parseDenseI64ArrayDictionary(parser, builder, qubitMap)) {
            return failure();
        }
        result.addAttribute("qubit_map", qubitMap);
    }

    // 6. Optional metadata
    if (parser.parseOptionalAttrDict(result.attributes) || parser.parseColon()) {
        return failure();
    }

    // 7. Result types
    if (parser.parseLParen() || (failed(parser.parseOptionalRParen()) &&
                                 (parser.parseTypeList(resultTypes) || parser.parseRParen()))) {
        return failure();
    }

    // 8. Resolve operands
    Type qubitType = QubitType::get(ctx);
    if (parser.resolveOperands(params, paramTypes, loc, result.operands) ||
        parser.resolveOperands(qubits, qubitType, result.operands) ||
        (!qregs.empty() && parser.resolveOperands(qregs, qregType, result.operands)) ||
        parser.resolveOperands(indices, indexTypes, loc, result.operands)) {
        return failure();
    }
    result.addAttribute("operandSegmentSizes",
                        builder.getDenseI32ArrayAttr({static_cast<int32_t>(params.size()),
                                                      static_cast<int32_t>(qubits.size()),
                                                      static_cast<int32_t>(qregs.size()),
                                                      static_cast<int32_t>(indices.size())}));
    result.addTypes(resultTypes);
    return success();
}

void OperatorOp::print(OpAsmPrinter &p) {
    // 1. Template Name
    p << " \"" << getOpName() << "\"";

    // 2. Variadic Inputs: (%arg0 : type, ...)
    p << "(";
    llvm::interleaveComma(llvm::zip(getParams(), getParams().getTypes()), p,
                          [&](auto pair) { p << std::get<0>(pair) << ": " << std::get<1>(pair); });
    p << ")";

    // 3. Adjoint
    if (getAdjoint()) {
        p << " adj";
    }

    // 4. Qubits
    if (!getQreg()) {
        p << " qubits(" << getQubits() << ")";
    }

    // 5. Attribute Dictionary
    SmallVector<StringRef> elidedAttrs = {
        "static_data", "param_map", "qubit_map", "operandSegmentSizes",
        "op_name",     "adjoint",   "UID"};
    p.printOptionalAttrDict(getOperation()->getAttrs(), elidedAttrs);

    p.increaseIndent();

    // 6. Python-only data
    if (getUID()) {
        p.printNewline();
        p << "UID(" << *getUID() << ")";
        if (!getForwardArgs().empty()) {
            p << " forward(";
            llvm::interleaveComma(
                llvm::zip(getForwardArgs(), getForwardArgs().getTypes()), p,
                [&](auto pair) { p << std::get<0>(pair) << ": " << std::get<1>(pair); });
            p << ")";
        }
    }

    // 7. Quantum register
    if (getQreg()) {
        p.printNewline();
        p << "quregs(" << getQreg() << " : " << getQreg().getType() << ") indices(";
        llvm::interleaveComma(
            llvm::zip(getArrQubitIndices(), getArrQubitIndices().getTypes()), p,
            [&](auto pair) { p << std::get<0>(pair) << ": " << std::get<1>(pair); });
        p << ")";
    }

    // 8. Control qubits
    if (!getCtrlQubits().empty()) {
        p.printNewline();
        p << "ctrls(" << getCtrlQubits() << ") ";
        p << "ctrl_vals(" << getCtrlValues() << ")";
    } else if (getArrCtrlIndices()) {
        p.printNewline();
        p << "ctrls(" << getArrCtrlIndices() << ": " << getArrCtrlIndices().getType() << ") ";
        p << "ctrl_vals(" << getArrCtrlValues() << ": " << getArrCtrlValues().getType() << ")";
    }

    // 9. Compilable static data
    if (getStaticDataAttr()) {
        p.printNewline();
        p << "static_data = " << getStaticData();
    }

    // 10. Optional metadata
    if (getParamMapAttr() || getQubitMapAttr()) {
        p.printNewline();
    }
    if (getParamMapAttr()) {
        p << "param_map = ";
        printDictionaryWithDenseI64Lists(p, getParamMap());
    }
    if (getParamMapAttr() && getQubitMapAttr()) {
        p << " ";
    }
    if (getQubitMapAttr()) {
        p << "qubit_map = ";
        printDictionaryWithDenseI64Lists(p, getQubitMap());
    }

    p.decreaseIndent();
}

static ParseResult parseOperandTypePair(OpAsmParser &parser,
                                        OpAsmParser::UnresolvedOperand &operand, Type &type) {
    return failure(parser.parseOperand(operand) || parser.parseColon() || parser.parseType(type));
}

ParseResult OperatorOp::parse(OpAsmParser &parser, OperationState &result) {
    Builder &builder = parser.getBuilder();
    MLIRContext *ctx = parser.getContext();

    // 1. Parse operation name string: "foo"
    std::string opName;
    if (parser.parseString(&opName)) {
        return failure();
    }
    result.addAttribute("op_name", builder.getStringAttr(opName));

    // 2. Parse variadic params: (%arg0: type, ...)
    SmallVector<OpAsmParser::UnresolvedOperand> params;
    SmallVector<Type> paramTypes;
    auto parseParamAndType = [&]() -> ParseResult {
        OpAsmParser::UnresolvedOperand operand;
        Type type;
        if (parseOperandTypePair(parser, operand, type)) {
            return failure();
        }
        params.push_back(operand);
        paramTypes.push_back(type);
        return success();
    };
    if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, parseParamAndType)) {
        return failure();
    }

    // 3. Optional adjoint marker.
    if (succeeded(parser.parseOptionalKeyword("adj"))) {
        result.addAttribute("adjoint", builder.getUnitAttr());
    }

    SmallVector<OpAsmParser::UnresolvedOperand> qubits;
    SmallVector<OpAsmParser::UnresolvedOperand> forwardArgs;
    SmallVector<Type> forwardArgTypes;
    SmallVector<OpAsmParser::UnresolvedOperand> ctrlQubits;
    SmallVector<OpAsmParser::UnresolvedOperand> ctrlValues;
    std::optional<OpAsmParser::UnresolvedOperand> qreg;
    std::optional<Type> qregType;
    SmallVector<OpAsmParser::UnresolvedOperand> arrQubitIndices;
    SmallVector<Type> arrQubitIndexTypes;
    std::optional<OpAsmParser::UnresolvedOperand> arrCtrlIndices;
    std::optional<Type> arrCtrlIndicesType;
    std::optional<OpAsmParser::UnresolvedOperand> arrCtrlValues;
    std::optional<Type> arrCtrlValuesType;

    // 4. Optional qubit section.
    if (succeeded(parser.parseOptionalKeyword("qubits"))) {
        auto parseQubitOperand = [&]() -> ParseResult {
            OpAsmParser::UnresolvedOperand operand;
            if (parser.parseOperand(operand)) {
                return failure();
            }
            qubits.push_back(operand);
            return success();
        };
        if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, parseQubitOperand)) {
            return failure();
        }
    }

    // 5. Parse optional generic attr-dict that printer emits before trailing sections.
    NamedAttrList genericAttrs;
    if (parser.parseOptionalAttrDict(genericAttrs)) {
        return failure();
    }
    result.addAttributes(genericAttrs);

    // 6. Optional Python-only metadata: UID(...) [forward(...)].
    if (succeeded(parser.parseOptionalKeyword("UID"))) {
        int64_t uid = 0;
        if (parser.parseLParen() || parser.parseInteger(uid) || parser.parseRParen()) {
            return failure();
        }
        result.addAttribute("UID", builder.getI64IntegerAttr(uid));

        if (succeeded(parser.parseOptionalKeyword("forward"))) {
            auto parseForwardArgAndType = [&]() -> ParseResult {
                OpAsmParser::UnresolvedOperand operand;
                Type type;
                if (parseOperandTypePair(parser, operand, type)) {
                    return failure();
                }
                forwardArgs.push_back(operand);
                forwardArgTypes.push_back(type);
                return success();
            };
            if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren,
                                               parseForwardArgAndType)) {
                return failure();
            }
        }
    }

    // 7. Optional qreg section.
    if (succeeded(parser.parseOptionalKeyword("quregs"))) {
        OpAsmParser::UnresolvedOperand operand;
        Type type;
        if (parser.parseLParen() || parser.parseOperand(operand) || parser.parseColon() ||
            parser.parseType(type) || parser.parseRParen()) {
            return failure();
        }
        qreg = operand;
        qregType = type;

        auto parseIndexAndType = [&]() -> ParseResult {
            OpAsmParser::UnresolvedOperand indexOperand;
            Type indexType;
            if (parseOperandTypePair(parser, indexOperand, indexType)) {
                return failure();
            }
            arrQubitIndices.push_back(indexOperand);
            arrQubitIndexTypes.push_back(indexType);
            return success();
        };
        if (parser.parseKeyword("indices") ||
            parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, parseIndexAndType)) {
            return failure();
        }
    }

    // 8. Optional controls section (qubit controls or register controls).
    if (succeeded(parser.parseOptionalKeyword("ctrls"))) {
        if (qreg) {
            OpAsmParser::UnresolvedOperand ctrlIndices;
            Type ctrlIndicesTy;
            if (parser.parseLParen() || parseOperandTypePair(parser, ctrlIndices, ctrlIndicesTy) ||
                parser.parseRParen()) {
                return failure();
            }
            arrCtrlIndices = ctrlIndices;
            arrCtrlIndicesType = ctrlIndicesTy;

            OpAsmParser::UnresolvedOperand ctrlValues;
            Type ctrlValuesTy;
            if (parser.parseKeyword("ctrl_vals") || parser.parseLParen() ||
                parseOperandTypePair(parser, ctrlValues, ctrlValuesTy) || parser.parseRParen()) {
                return failure();
            }
            arrCtrlValues = ctrlValues;
            arrCtrlValuesType = ctrlValuesTy;
        } else {
            auto parseCtrlQubit = [&]() -> ParseResult {
                OpAsmParser::UnresolvedOperand operand;
                if (parser.parseOperand(operand)) {
                    return failure();
                }
                ctrlQubits.push_back(operand);
                return success();
            };
            if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, parseCtrlQubit) ||
                parser.parseKeyword("ctrl_vals")) {
                return failure();
            }

            auto parseCtrlValue = [&]() -> ParseResult {
                OpAsmParser::UnresolvedOperand operand;
                if (parser.parseOperand(operand)) {
                    return failure();
                }
                ctrlValues.push_back(operand);
                return success();
            };
            if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, parseCtrlValue)) {
                return failure();
            }
        }
    }

    // 9. Optional inherent metadata blocks.
    if (succeeded(parser.parseOptionalKeyword("static_data"))) {
        DictionaryAttr staticData;
        if (parser.parseEqual() || parser.parseAttribute(staticData)) {
            return failure();
        }
        result.addAttribute("static_data", staticData);
    }
    if (succeeded(parser.parseOptionalKeyword("param_map"))) {
        DictionaryAttr paramMap;
        if (parser.parseEqual() || parseDenseI64ArrayDictionary(parser, builder, paramMap)) {
            return failure();
        }
        result.addAttribute("param_map", paramMap);
    }
    if (succeeded(parser.parseOptionalKeyword("qubit_map"))) {
        DictionaryAttr qubitMap;
        if (parser.parseEqual() || parseDenseI64ArrayDictionary(parser, builder, qubitMap)) {
            return failure();
        }
        result.addAttribute("qubit_map", qubitMap);
    }

    // 10. Resolve operands in segment order.
    if (parser.resolveOperands(params, paramTypes, parser.getCurrentLocation(), result.operands)) {
        return failure();
    }
    if (parser.resolveOperands(forwardArgs, forwardArgTypes, parser.getCurrentLocation(),
                               result.operands)) {
        return failure();
    }
    if (parser.resolveOperands(qubits, QubitType::get(ctx), result.operands)) {
        return failure();
    }
    if (parser.resolveOperands(ctrlQubits, QubitType::get(ctx), result.operands)) {
        return failure();
    }
    if (parser.resolveOperands(ctrlValues, builder.getI1Type(), result.operands)) {
        return failure();
    }
    if (qreg && parser.resolveOperand(*qreg, *qregType, result.operands)) {
        return failure();
    }
    if (parser.resolveOperands(arrQubitIndices, arrQubitIndexTypes, parser.getCurrentLocation(),
                               result.operands)) {
        return failure();
    }
    if (arrCtrlIndices &&
        parser.resolveOperand(*arrCtrlIndices, *arrCtrlIndicesType, result.operands)) {
        return failure();
    }
    if (arrCtrlValues &&
        parser.resolveOperand(*arrCtrlValues, *arrCtrlValuesType, result.operands)) {
        return failure();
    }

    // 12. Add explicit segment sizes.
    result.addAttribute(
        "operandSegmentSizes",
        builder.getDenseI32ArrayAttr(
            {static_cast<int32_t>(params.size()), static_cast<int32_t>(forwardArgs.size()),
             static_cast<int32_t>(qubits.size()), static_cast<int32_t>(ctrlQubits.size()),
             static_cast<int32_t>(ctrlValues.size()), qreg ? 1 : 0,
             static_cast<int32_t>(arrQubitIndices.size()), arrCtrlIndices ? 1 : 0,
             arrCtrlValues ? 1 : 0}));

    return success();
}

//===----------------------------------------------------------------------===//
// DecomposableOp op interface methods.
//===----------------------------------------------------------------------===//

// CustomOp

std::string CustomOp::getOperatorName() { return getGateName().str(); }

DynamicShape CustomOp::getDynamicShape() {
    DynamicShape ret;
    for (auto [i, param] : llvm::enumerate(getParams())) {
        ret.emplace_back(std::to_string(i), llvm::SmallVector<mlir::Type>({param.getType()}));
    }
    return ret;
}

WireLens CustomOp::getWireLens() { return {{"wires", getNonCtrlQubitOperands().size()}}; }

mlir::DictionaryAttr CustomOp::getStaticData() {
    return mlir::DictionaryAttr::get(getContext(), {});
}

// MultiRZOp

std::string MultiRZOp::getOperatorName() { return "MultiRZ"; }

DynamicShape MultiRZOp::getDynamicShape() {
    return {{"theta", {mlir::Float64Type::get(getContext())}}};
}

WireLens MultiRZOp::getWireLens() { return {{"wires", getNonCtrlQubitOperands().size()}}; }

mlir::DictionaryAttr MultiRZOp::getStaticData() {
    return mlir::DictionaryAttr::get(getContext(), {});
}

// PauliRotOp

std::string PauliRotOp::getOperatorName() { return "PauliRot"; }

DynamicShape PauliRotOp::getDynamicShape() {
    return {{"theta", {mlir::Float64Type::get(getContext())}}};
}

WireLens PauliRotOp::getWireLens() { return {{"wires", getNonCtrlQubitOperands().size()}}; }

mlir::DictionaryAttr PauliRotOp::getStaticData() {
    mlir::MLIRContext *ctx = getContext();
    mlir::NamedAttribute pauliWordEntry = mlir::NamedAttribute(
        mlir::StringAttr::get(ctx, "pauli_word"), mlir::StringAttr::get(ctx, getPauliWord()));
    return mlir::DictionaryAttr::get(ctx, {pauliWordEntry});
}

// PCPhaseOp

std::string PCPhaseOp::getOperatorName() { return "PCPhase"; }

DynamicShape PCPhaseOp::getDynamicShape() {
    return {{"phi", {mlir::Float64Type::get(getContext())}}};
}

WireLens PCPhaseOp::getWireLens() { return {{"wires", getNonCtrlQubitOperands().size()}}; }

mlir::DictionaryAttr PCPhaseOp::getStaticData() {
    mlir::MLIRContext *ctx = getContext();
    mlir::NamedAttribute dimEntry =
        mlir::NamedAttribute(mlir::StringAttr::get(ctx, "dim"), getDimAttr());
    return mlir::DictionaryAttr::get(ctx, {dimEntry});
}

// GlobalPhaseOp

std::string GlobalPhaseOp::getOperatorName() { return "GlobalPhase"; }

DynamicShape GlobalPhaseOp::getDynamicShape() {
    return {{"phi", {mlir::Float64Type::get(getContext())}}};
}

WireLens GlobalPhaseOp::getWireLens() { return {}; }

mlir::DictionaryAttr GlobalPhaseOp::getStaticData() {
    return mlir::DictionaryAttr::get(getContext(), {});
}

// QubitUnitaryOp

std::string QubitUnitaryOp::getOperatorName() { return "QubitUnitary"; }

DynamicShape QubitUnitaryOp::getDynamicShape() { return {{"U", {getMatrix().getType()}}}; }

WireLens QubitUnitaryOp::getWireLens() { return {{"wires", getNonCtrlQubitOperands().size()}}; }

mlir::DictionaryAttr QubitUnitaryOp::getStaticData() {
    return mlir::DictionaryAttr::get(getContext(), {});
}

// Return named parameter groups in operand order, rather than dictionary (name) order.
// Groups without operands have no position and go last, in name order.
static llvm::SmallVector<std::pair<llvm::StringRef, llvm::ArrayRef<int64_t>>>
getEntriesInOperandOrder(mlir::DictionaryAttr map) {
    llvm::SmallVector<std::pair<llvm::StringRef, llvm::ArrayRef<int64_t>>> entries;
    if (!map) {
        return entries;
    }
    for (mlir::NamedAttribute entry : map) {
        entries.emplace_back(entry.getName().getValue(),
                             cast<mlir::DenseI64ArrayAttr>(entry.getValue()).asArrayRef());
    }
    auto position = [](llvm::ArrayRef<int64_t> indices) {
        return indices.empty() ? std::numeric_limits<int64_t>::max() : indices.front();
    };
    llvm::stable_sort(entries, [&](const auto &lhs, const auto &rhs) {
        return position(lhs.second) < position(rhs.second);
    });
    return entries;
}

// Build DynamicShape from a param_map over a params operand list.
static DynamicShape getDynamicShapeFromParamMap(mlir::ValueRange params,
                                                mlir::DictionaryAttr paramMap) {
    DynamicShape dynamicShape;
    for (auto [name, indices] : getEntriesInOperandOrder(paramMap)) {
        llvm::SmallVector<mlir::Type> types;
        for (int64_t index : indices) {
            types.push_back(params[index].getType());
        }
        dynamicShape.emplace_back(name.str(), std::move(types));
    }

    return dynamicShape;
}

// OperatorOp

bool OperatorOp::requiresNonOverlappingNonCtrlQubitOperands() {
    // Generic composites may repeat targets in their logical wire layout.
    // Value-semantics conversion compacts these into unique physical operands.
    return false;
}

// Build WireLens from a qubit_map; in register mode, lengths come from index-tensor dims.
static WireLens getWireLensFromQubitMap(mlir::DictionaryAttr qubitMap,
                                        mlir::ValueRange arrQubitIndices, bool hasQreg) {
    WireLens wireLens;

    for (mlir::NamedAttribute entry : qubitMap) {
        auto indices = cast<mlir::DenseI64ArrayAttr>(entry.getValue()).asArrayRef();
        size_t numQubits;
        if (hasQreg) {
            numQubits = 0;
            for (int64_t index : indices) {
                auto indexTensorType =
                    cast<mlir::RankedTensorType>(arrQubitIndices[index].getType());
                numQubits += indexTensorType.getDimSize(0);
            }
        } else {
            numQubits = indices.size();
        }

        wireLens.emplace_back(entry.getName().getValue().str(), numQubits);
    }
    return wireLens;
}

// OperatorOp

std::string OperatorOp::getOperatorName() { return getOpName().str(); }

DynamicShape OperatorOp::getDynamicShape() {
    return getDynamicShapeFromParamMap(getParams(), getParamMap());
}

WireLens OperatorOp::getWireLens() {
    return getWireLensFromQubitMap(getQubitMap(), getArrQubitIndices(),
                                   static_cast<bool>(getQreg()));
}

std::string OperatorOp::getExtraData() {
    return getUID().has_value() ? std::to_string(getUID().value()) : "";
}

// MeasurementOp

std::string MeasurementOp::getOperatorName() { return getOpName().str(); }

DynamicShape MeasurementOp::getDynamicShape() {
    return getDynamicShapeFromParamMap(getParams(), getParamMap());
}

WireLens MeasurementOp::getWireLens() {
    return getWireLensFromQubitMap(getQubitMap(), getArrQubitIndices(),
                                   static_cast<bool>(getQreg()));
}

//===----------------------------------------------------------------------===//
// Implement ResourceQuantumOpInterface interface methods.
//===----------------------------------------------------------------------===//

llvm::StringRef CustomOp::getResourceName() { return getGateName(); }
llvm::StringRef SetStateOp::getResourceName() { return "SetState"; }
llvm::StringRef SetBasisStateOp::getResourceName() { return "SetBasisState"; }
llvm::StringRef OperatorOp::getResourceName() { return getOpName(); }
llvm::StringRef PauliRotOp::getResourceName() { return "PauliRot"; }
llvm::StringRef GlobalPhaseOp::getResourceName() { return "GlobalPhase"; }
llvm::StringRef MultiRZOp::getResourceName() { return "MultiRZ"; }
llvm::StringRef PCPhaseOp::getResourceName() { return "PCPhase"; }
llvm::StringRef QubitUnitaryOp::getResourceName() { return "QubitUnitary"; }

llvm::StringRef MeasurementOp::getResourceName() { return getOpName(); }
// Note: getResourceNumQubits for MeasurementOp does not consider QReg mode.
// This is currently consistent with behavior of OperatorOp, and must be updated together if the
// behavior is to be modifed.
uint64_t MeasurementOp::getResourceNumQubits() { return getQubits().size(); }
uint64_t MeasurementOp::getResourceNumCtrlQubits() { return 0; }
uint64_t MeasurementOp::getResourceNumParams() { return getParams().size(); }

llvm::StringRef MeasureOp::getResourceName() { return "MidCircuitMeasure"; }
uint64_t MeasureOp::getResourceNumQubits() { return 1; }
uint64_t MeasureOp::getResourceNumCtrlQubits() { return 0; }
uint64_t MeasureOp::getResourceNumParams() { return 0; }

//===----------------------------------------------------------------------===//
// Implement ResourceAllocQubitOpInterface interface methods.
//===----------------------------------------------------------------------===//

uint64_t AllocOp::getResourceNumAllocQubits() { return getNqubitsAttr().value_or(0); }
uint64_t AllocQubitOp::getResourceNumAllocQubits() { return 1; }

//===----------------------------------------------------------------------===//
// Implement ResourceDeallocQubitOpInterface interface methods.
//===----------------------------------------------------------------------===//

uint64_t DeallocQubitOp::getResourceNumDeallocQubits() { return 1; }

} // namespace catalyst::qref
