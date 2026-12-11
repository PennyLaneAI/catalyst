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

#include <algorithm> // std::move_backward
#include <cassert>
#include <cstddef>
#include <iterator>
#include <memory>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "QRef/IR/QRefInterfaces.h"
#include "QRef/Utils/QubitIndex.h"

#include "StringConstants.h"

using namespace mlir;

namespace catalyst {
namespace qref {

// The goal of this class is to analyze the signature of a custom operation to get the enough
// information to prepare the operands and results for replacing the op with the decomposition
// function.
class BaseSignatureAnalyzer {
  protected:
    bool isValid = true;

    llvm::SmallVector<mlir::Value, 4> paramsStorage;
    llvm::SmallVector<mlir::Value, 4> qubitsStorage;

    // Unified Signature Structure: All parameters, regardless of source (params or theta),
    // are stored in a ValueRange for generalized processing.
    struct Signature {
        mlir::ValueRange params;
        mlir::ValueRange inQubits;
        mlir::ValueRange inCtrlQubits;
        mlir::ValueRange inCtrlValues;

        // Qreg mode specific information (assuming QubitIndex is defined)
        llvm::SmallVector<QubitIndex> inWireIndices;
        llvm::SmallVector<QubitIndex> inCtrlWireIndices;
    } signature;

    BaseSignatureAnalyzer(mlir::Operation *op, mlir::ValueRange params, mlir::ValueRange inQubits,
                          mlir::ValueRange inCtrlQubits, mlir::ValueRange inCtrlValues,
                          bool enableQregMode)
        : paramsStorage(params.begin(), params.end()),
          qubitsStorage(inQubits.begin(), inQubits.end()),
          signature(Signature{.params = mlir::ValueRange(paramsStorage),
                              .inQubits = mlir::ValueRange(qubitsStorage),
                              .inCtrlQubits = inCtrlQubits,
                              .inCtrlValues = inCtrlValues,
                              .inWireIndices = {},
                              .inCtrlWireIndices = {}}) {
        initializeQregMode(op, enableQregMode);
    }

    BaseSignatureAnalyzer(mlir::Operation *op, Value param, mlir::ValueRange inQubits,
                          mlir::ValueRange inCtrlQubits, mlir::ValueRange inCtrlValues,
                          mlir::ValueRange outQubits, mlir::ValueRange outCtrlQubits,
                          bool enableQregMode)
        : paramsStorage(mlir::ValueRange(param).begin(), mlir::ValueRange(param).end()),
          qubitsStorage(inQubits.begin(), inQubits.end()),
          signature(Signature{.params = mlir::ValueRange(paramsStorage),
                              .inQubits = mlir::ValueRange(qubitsStorage),
                              .inCtrlQubits = inCtrlQubits,
                              .inCtrlValues = inCtrlValues,
                              .inWireIndices = {},
                              .inCtrlWireIndices = {}}) {
        initializeQregMode(op, enableQregMode);
    }

  public:
    virtual ~BaseSignatureAnalyzer() = default;

    // Public Methods (Identical to Original)
    operator bool() const { return isValid; }

    // The register a rule receives is simply the (unique) register all input qubits were taken
    // from.
    mlir::Value getRegister() {
        llvm::SetVector<mlir::Value> regs;
        for (const auto &index : signature.inWireIndices) {
            regs.insert(index.getReg());
        }
        for (const auto &index : signature.inCtrlWireIndices) {
            regs.insert(index.getReg());
        }
        assert(regs.size() == 1 ||
               (llvm::errs() << "register-mode decomposition rule cannot span multiple qregs yet, "
                                "got "
                             << regs.size() << " registers.\n",
                false));
        return regs.front();
    }

    // Prepare the operands for the decomposition function
    // There are two cases:
    // 1. The first input is a qreg, which means the decomposition function is a qreg mode function
    // 2. Otherwise, the decomposition function is a qubit mode function
    //
    // Type signatures:
    // 1. qreg mode:
    //    - func(qreg, param*, inWires*, inCtrlWires*?, inCtrlValues*?) -> qreg
    // 2. qubit mode:
    //    - func(param*, inQubits*, inCtrlQubits*?, inCtrlValues*?) -> outQubits*
    llvm::SmallVector<Value> prepareOperands(func::FuncOp rule, PatternRewriter &rewriter,
                                             Location loc) {
        auto funcType = rule.getFunctionType();
        auto funcInputs = funcType.getInputs();

        SmallVector<Type> funcInputsNoQreg;
        for (auto t : funcInputs) {
            if (!isa<qref::QuregType>(t)) {
                funcInputsNoQreg.push_back(t);
            }
        }

        SmallVector<Value> operands(funcInputs.size());

        auto qregIt = llvm::find_if(rule.getFunctionType().getInputs(),
                                    [](mlir::Type t) { return isa<qref::QuregType>(t); });
        int qregIdx = std::distance(rule.getFunctionType().getInputs().begin(), qregIt);
        bool hasQreg = (qregIt != rule.getFunctionType().getInputs().end());

        int operandIdx = 0;
        if (!signature.params.empty()) {
            // Let's match by total scalar-element count instead of number of params:
            size_t sigParamElements = 0;
            for (Value param : signature.params) {
                sigParamElements += getElementsCount(param.getType());
            }
            auto [startIdx, endIdx] =
                findParamTypeRange(funcInputsNoQreg, sigParamElements, operandIdx);
            ArrayRef<Type> paramsTypes =
                ArrayRef<Type>(funcInputsNoQreg).slice(startIdx, endIdx - startIdx);
            auto updatedParams = generateParams(signature.params, paramsTypes, rewriter, loc);
            for (Value param : updatedParams) {
                operands[operandIdx++] = param;
            }
        }

        if (hasQreg) {
            // As the frontend emits a single grouped base-wire operand, we
            // need to convert it to a tensor of the expected type for the decomposition function.
            operands[operandIdx] = fromTensorOrAsIs(signature.inWireIndices,
                                                    funcInputsNoQreg[operandIdx], rewriter, loc);
            operandIdx++;
            // The grouped control-wire operand is present only for a controlled rule.
            if (!signature.inCtrlWireIndices.empty()) {
                operands[operandIdx] = fromTensorOrAsIs(
                    signature.inCtrlWireIndices, funcInputsNoQreg[operandIdx], rewriter, loc);
                operandIdx++;
            }
        } else if (signature.inQubits.empty() && signature.inCtrlQubits.empty()) {
            // A rule for a gate without wires, such as `Adjoint(GlobalPhase)`, has no register
            // argument, as it is unused, but still has the grouped base-wire operand, which is
            // empty.
            if (operandIdx < static_cast<int>(funcInputsNoQreg.size()) &&
                isa<RankedTensorType>(funcInputsNoQreg[operandIdx])) {
                operands[operandIdx] = fromTensorOrAsIs(
                    ArrayRef<QubitIndex>{}, funcInputsNoQreg[operandIdx], rewriter, loc);
                operandIdx++;
            }
        } else {
            for (auto inQubit : signature.inQubits) {
                operands[operandIdx] =
                    fromTensorOrAsIs(inQubit, funcInputsNoQreg[operandIdx], rewriter, loc);
                operandIdx++;
            }

            for (auto inCtrlQubit : signature.inCtrlQubits) {
                operands[operandIdx] =
                    fromTensorOrAsIs(inCtrlQubit, funcInputsNoQreg[operandIdx], rewriter, loc);
                operandIdx++;
            }
        }

        // Pass the control values only if the rule has a slot for them
        if (!signature.inCtrlValues.empty() &&
            operandIdx < static_cast<int>(funcInputsNoQreg.size())) {
            operands[operandIdx] = fromTensorOrAsIs(signature.inCtrlValues,
                                                    funcInputsNoQreg[operandIdx], rewriter, loc);
            operandIdx++;
        }

        if (hasQreg) {
            Value reg = getRegister();
            std::move_backward(operands.begin() + qregIdx, operands.end() - 1, operands.end());
            operands[qregIdx] = reg;
        }

        return operands;
    }

  private:
    Value fromTensorOrAsIs(ValueRange values, Type type, PatternRewriter &rewriter, Location loc) {
        if (values.size() == 1 && values.front().getType() == type) {
            return values.front();
        }
        if (auto tensorType = dyn_cast<RankedTensorType>(type)) {
            if (!tensorElementCountMatches(values.size(), tensorType, loc)) {
                return values.empty() ? Value() : values.front();
            }
            return tensor::FromElementsOp::create(rewriter, loc, type, values);
        }
        return values.front();
    }

    bool tensorElementCountMatches(size_t numValues, RankedTensorType tensorType, Location loc) {
        if (static_cast<int64_t>(numValues) == tensorType.getNumElements()) {
            return true;
        }
        emitError(loc) << "cannot build a " << tensorType << " operand for a decomposition rule "
                       << "from " << numValues << " value(s): the rule signature is inconsistent "
                       << "with the operator being decomposed.";
        isValid = false;
        return false;
    }

    static size_t getElementsCount(Type type) {
        if (isa<RankedTensorType>(type)) {
            auto tensorType = cast<RankedTensorType>(type);
            return tensorType.getNumElements() > 0 ? tensorType.getNumElements() : 1;
        }
        return 1;
    }

    static std::pair<size_t, size_t>
    findParamTypeRange(ArrayRef<Type> funcInputs, size_t sigParamElements, size_t startIdx = 0) {
        size_t paramTypeCount = 0;
        size_t paramTypeEnd = startIdx;

        while (paramTypeCount < sigParamElements) {
            assert(paramTypeEnd < funcInputs.size() ||
                   (llvm::errs() << "param type end should be less than function input size, got "
                                 << paramTypeEnd << " and " << funcInputs.size()
                                 << " respectively.\n",
                    false));
            paramTypeCount += getElementsCount(funcInputs[paramTypeEnd]);
            paramTypeEnd++;
        }

        assert(paramTypeCount == sigParamElements ||
               (llvm::errs()
                    << "param element count should match the function input element count, got "
                    << paramTypeCount << " and " << sigParamElements << " respectively.\n",
                false));

        return {startIdx, paramTypeEnd};
    }

    // generate params for the decomposition function based on function type requirements
    SmallVector<Value> generateParams(ValueRange signatureParams, ArrayRef<Type> funcParamTypes,
                                      PatternRewriter &rewriter, Location loc) {
        SmallVector<Value> operands;
        size_t sigParamIdx = 0;

        for (Type funcParamType : funcParamTypes) {
            // We need to collect signature params until their element counts fill this func input:
            // Note several scalars packed into one tensor, or a single whole-tensor (e.g. matrix)
            // params.
            const size_t neededElements = getElementsCount(funcParamType);
            SmallVector<Value> tensorElements;
            size_t haveElements = 0;
            while (haveElements < neededElements && sigParamIdx < signatureParams.size()) {
                Value param = signatureParams[sigParamIdx++];
                tensorElements.push_back(param);
                haveElements += getElementsCount(param.getType());
            }
            operands.push_back(fromTensorOrAsIs(tensorElements, funcParamType, rewriter, loc));
        }

        return operands;
    }

    Value fromTensorOrAsIs(ArrayRef<QubitIndex> indices, Type type, PatternRewriter &rewriter,
                           Location loc) {
        SmallVector<Value> values;
        for (const QubitIndex &index : indices) {
            if (index.isValue()) {
                values.emplace_back(index.getValue());
            } else if (index.isAttr()) {
                auto attr = index.getAttr();
                auto constantValue = arith::ConstantOp::create(rewriter, loc, attr.getType(), attr);
                values.emplace_back(constantValue);
            }
        }

        if (auto tensorType = dyn_cast<RankedTensorType>(type)) {
            // A gate with no (control) wires still has a grouped operand slot. we need to build
            // the empty `tensor<0x...>` as it expects
            if (values.empty()) {
                return tensor::EmptyOp::create(rewriter, loc, tensorType.getShape(),
                                               tensorType.getElementType());
            }
            if (!tensorElementCountMatches(values.size(), tensorType, loc)) {
                return values.front();
            }
            return tensor::FromElementsOp::create(rewriter, loc, type, values);
        }

        assert(values.size() == 1 ||
               (llvm::errs() << "number of values should be 1 for non-tensor type, got "
                             << values.size() << ".\n",
                false));
        return values.front();
    }

    void initializeQregMode(mlir::Operation *op, bool enableQregMode) {
        if (!enableQregMode || !op) {
            return;
        }

        // input wire indices
        for (mlir::Value qubit : signature.inQubits) {
            const QubitIndex index = getQubitRefIndex(qubit);
            if (!index) {
                op->emitError("Cannot get index for input qubit");
                isValid = false;
                return;
            }
            signature.inWireIndices.emplace_back(index);
        }

        // input ctrl wire indices
        for (mlir::Value ctrlQubit : signature.inCtrlQubits) {
            const QubitIndex index = getQubitRefIndex(ctrlQubit);
            if (!index) {
                op->emitError("Cannot get index for ctrl qubit");
                isValid = false;
                return;
            }
            signature.inCtrlWireIndices.emplace_back(index);
        }

        assert((signature.inWireIndices.size() + signature.inCtrlWireIndices.size()) > 0 ||
               (llvm::errs() << "inWireIndices or inCtrlWireIndices should not be empty, got "
                             << signature.inWireIndices.size() << " and "
                             << signature.inCtrlWireIndices.size() << " respectively.\n",
                false));
    }
};

class QuantumGateSignatureAnalyzer : public BaseSignatureAnalyzer {
    static SmallVector<Value> getRuleQubits(QuantumGate op) {
        auto qubits = op.getNonCtrlQubitOperands();
        if (auto operatorOp = dyn_cast<OperatorOp>(op.getOperation())) {
            if (!operatorOp.getQreg() && !operatorOp.getQubitMap().empty()) {
                // Rule capture groups base wires by name, followed by control work wires.
                // Gather through the map so shared and permuted groups retain their wires.
                SmallVector<Value> ruleQubits;
                auto appendGroup = [&](DenseI64ArrayAttr indices) {
                    for (int64_t index : indices.asArrayRef()) {
                        ruleQubits.push_back(qubits[index]);
                    }
                };
                for (NamedAttribute group : operatorOp.getQubitMap()) {
                    if (group.getName().getValue() != catalyst::CTRL_WORK_WIRES) {
                        appendGroup(cast<DenseI64ArrayAttr>(group.getValue()));
                    }
                }
                // signature_wire_lens in the frontend appends control work wires after the rest of
                // the wire groups. Keep that order so unpack_rule_operands slices the wire tensor
                // correctly; qubit_map sorts ctrl_work_wires alphabetically among the wire groups.
                if (auto ctrlWorkWires = operatorOp.getQubitMap().get(catalyst::CTRL_WORK_WIRES)) {
                    appendGroup(cast<DenseI64ArrayAttr>(ctrlWorkWires));
                }
                return ruleQubits;
            }
        }
        return SmallVector<Value>(qubits.begin(), qubits.end());
    }

  public:
    QuantumGateSignatureAnalyzer() = delete;

    QuantumGateSignatureAnalyzer(QuantumGate op, bool enableQregMode)
        : BaseSignatureAnalyzer(op,
                                isa<ParametrizedGate>(op.getOperation())
                                    ? cast<ParametrizedGate>(op.getOperation()).getAllParams()
                                    : mlir::ValueRange{},
                                getRuleQubits(op), op.getCtrlQubitOperands(),
                                op.getCtrlValueOperands(), enableQregMode) {}
};

/// Select a signature analyzer for an Operation based on its type.
/// Currently only QuantumGates are supported; other kinds hard-fail.
inline std::unique_ptr<BaseSignatureAnalyzer> createSignatureAnalyzer(Operation *op,
                                                                      bool enableQregMode) {
    if (auto gate = dyn_cast<QuantumGate>(op)) {
        return std::make_unique<QuantumGateSignatureAnalyzer>(gate, enableQregMode);
    }
    op->emitError("decompose-lowering: no signature analyzer for this decomposable op");
    return nullptr;
}

} // namespace qref
} // namespace catalyst
