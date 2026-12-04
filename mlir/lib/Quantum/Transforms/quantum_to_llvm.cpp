// Copyright 2022-2023 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

#include "Quantum/IR/QuantumDialect.h"
#include "Quantum/IR/QuantumOps.h"
#include "Quantum/Transforms/Patterns.h"

using namespace mlir;
using namespace catalyst::quantum;

namespace catalyst {
namespace quantum {

#define GEN_PASS_DECL_QUANTUMCONVERSIONPASS
#define GEN_PASS_DEF_QUANTUMCONVERSIONPASS
#include "Quantum/Transforms/Passes.h.inc"

struct QIRTypeConverter : public LLVMTypeConverter {

    QIRTypeConverter(MLIRContext *ctx) : LLVMTypeConverter(ctx) {
        addConversion([&](QubitType type) { return convertQubitType(type); });
        addConversion([&](QuregType type) { return convertQuregType(type); });
        addConversion([&](ObservableType type) { return convertObservableType(type); });
        addConversion([&](ResultType type) { return convertResultType(type); });
    }

  private:
    Type convertQubitType(Type mlirType) {
        return LLVM::LLVMPointerType::get(
            &getContext()); // LLVM::LLVMStructType::getOpaque("Qubit", &getContext());
    }

    Type convertQuregType(Type mlirType) {
        return LLVM::LLVMPointerType::get(
            &getContext()); // LLVM::LLVMStructType::getOpaque("Array", &getContext());
    }

    Type convertObservableType(Type mlirType) {
        return this->convertType(IntegerType::get(&getContext(), 64));
    }

    Type convertResultType(Type mlirType) {
        return LLVM::LLVMPointerType::get(
            &getContext()); // LLVM::LLVMStructType::getOpaque("Result", &getContext());
    }
};

struct QuantumConversionPass : impl::QuantumConversionPassBase<QuantumConversionPass> {
    using QuantumConversionPassBase::QuantumConversionPassBase;

    void runOnOperation() final {
        MLIRContext *context = &getContext();
        QIRTypeConverter typeConverter(context);

        bool hasRelabel =
            getOperation()
                ->walk([](CustomOp op) {
                    return op.isWirePermutation() ? WalkResult::interrupt() : WalkResult::advance();
                })
                .wasInterrupted();
        if (hasRelabel) {
            // These runtime APIs read physical order. Conservatively reject their use anywhere
            // in a module containing relabels until logical ordering is available for these APIs.
            WalkResult stateResult = getOperation()->walk([](StateOp op) {
                op.emitOpError("state() is not supported with qubit relabelling in the same "
                               "compiled module; use an explicit wire measurement such as "
                               "probs(wires=...)");
                return WalkResult::interrupt();
            });
            if (stateResult.wasInterrupted()) {
                return signalPassFailure();
            }
            WalkResult implicitWiresResult = getOperation()->walk([](ComputationalBasisOp op) {
                if (!op.getQreg()) {
                    return WalkResult::advance();
                }
                op.emitOpError("measurements without explicit wires are not supported with qubit "
                               "relabelling in the same compiled module; pass wires=... to "
                               "probs(), sample(), or counts()");
                return WalkResult::interrupt();
            });
            if (implicitWiresResult.wasInterrupted()) {
                return signalPassFailure();
            }
        }

        RewritePatternSet patterns(context);
        cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);
        populateFuncToLLVMConversionPatterns(typeConverter, patterns);
        cf::populateAssertToLLVMConversionPattern(typeConverter, patterns);
        // Relabelled handles may move between allocations. Inserts must update the register
        // backing storage so later extracts and deallocations use its current qubits.
        populateQIRConversionPatterns(typeConverter, patterns,
                                      useArrayBackedRegisters || hasRelabel);

        LLVMConversionTarget target(*context);
        target.addLegalOp<ModuleOp>();

        if (failed(applyFullConversion(getOperation(), target, std::move(patterns)))) {
            signalPassFailure();
        }
    }
};

} // namespace quantum
} // namespace catalyst
