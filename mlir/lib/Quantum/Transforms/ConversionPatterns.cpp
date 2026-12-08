// Copyright 2022-2024 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstdint>
#include <string>

#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

#include "Catalyst/Utils/EnsureFunctionDeclaration.h"
#include "Catalyst/Utils/StaticAllocas.h"
#include "Quantum/IR/QuantumOps.h"
#include "Quantum/Transforms/Patterns.h"
#include "Quantum/Utils/QIRPauliRot.h"

#include "StringConstants.h"

using namespace mlir;
using namespace catalyst::quantum;

namespace catalyst {
namespace quantum {

Value getGlobalString(Location loc, OpBuilder &rewriter, StringRef key, StringRef value,
                      ModuleOp mod) {
    auto type = LLVM::LLVMArrayType::get(IntegerType::get(rewriter.getContext(), 8), value.size());
    LLVM::GlobalOp glb = mod.lookupSymbol<LLVM::GlobalOp>(key);
    if (!glb) {
        OpBuilder::InsertionGuard guard(rewriter); // to reset the insertion point
        rewriter.setInsertionPointToStart(mod.getBody());
        glb = LLVM::GlobalOp::create(rewriter, loc, type, true, LLVM::Linkage::Internal, key,
                                     rewriter.getStringAttr(value));
    }
    return LLVM::GEPOp::create(rewriter, loc, LLVM::LLVMPointerType::get(rewriter.getContext()),
                               type, LLVM::AddressOfOp::create(rewriter, loc, glb),
                               ArrayRef<LLVM::GEPArg>{0, 0}, LLVM::GEPNoWrapFlags::inbounds);
}

Value getPauliProductPtr(Location loc, OpBuilder &rewriter, ModuleOp mod, ArrayAttr pauliProduct) {
    std::string pauliWord;
    for (Attribute attr : pauliProduct) {
        pauliWord += cast<StringAttr>(attr).getValue().str();
    }
    std::string pauliWordKey = "pauli_word_" + pauliWord;
    return getGlobalString(loc, rewriter, pauliWordKey,
                           StringRef(pauliWord.c_str(), pauliWord.length() + 1), mod);
}

void createPauliRotCall(Location loc, ConversionPatternRewriter &rewriter, Operation *op,
                        Value pauliWordPtr, Value thetaValue, Value modifiersPtr, Value cond,
                        ValueRange inQubits) {
    MLIRContext *ctx = rewriter.getContext();
    StringRef qirName = "__catalyst__qis__PauliRot";
    Type ptrType = LLVM::LLVMPointerType::get(ctx);
    Type qirSignature =
        LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                    {ptrType, Float64Type::get(ctx), ptrType,
                                     IntegerType::get(ctx, 1), IntegerType::get(ctx, 64)},
                                    /*isVarArg=*/true);

    LLVM::LLVMFuncOp fnDecl =
        catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(rewriter, op, qirName, qirSignature);

    int64_t numQubits = inQubits.size();
    SmallVector<Value> args;
    args.push_back(pauliWordPtr);
    args.push_back(thetaValue);
    args.push_back(modifiersPtr);
    args.push_back(cond);
    args.push_back(LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(numQubits)));
    args.append(inQubits.begin(), inQubits.end());

    LLVM::CallOp::create(rewriter, loc, fnDecl, args);
}

} // namespace quantum
} // namespace catalyst

namespace {

constexpr int64_t UNKNOWN = ShapedType::kDynamic;
constexpr int32_t NO_POSTSELECT = -1;

/**
 * @brief Initialize and fill the  `struct Modifiers` on stack return a pointer to it.
 *
 * @param loc MLIR Location object
 * @param rewriter MLIR OpBuilder object
 * @param conv MLIR TypeConverter object
 * @param adjoint The value of adjoint flag of the resulting structure
 * @param controlledQubits list of controlled qubits
 * @param controlledValues list of controlled values
 */
Value getModifiersPtr(Location loc, RewriterBase &rewriter, const TypeConverter *conv, bool adjoint,
                      ValueRange controlledQubits, ValueRange controlledValues) {
    assert(controlledQubits.size() == controlledValues.size() &&
           "controlled qubits and controlled values have different lengths");

    MLIRContext *ctx = rewriter.getContext();

    auto boolType = IntegerType::get(ctx, 1);
    auto sizeType = IntegerType::get(ctx, 64);

    auto ptrType = LLVM::LLVMPointerType::get(ctx);

    Value nullPtr = LLVM::ZeroOp::create(rewriter, loc, ptrType);

    if (!adjoint && controlledQubits.empty() && controlledValues.empty()) {
        return nullPtr;
    }

    auto adjointVal = LLVM::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(adjoint));
    auto structType = LLVM::LLVMStructType::getLiteral(ctx, {boolType, sizeType, ptrType, ptrType});
    auto modifiersPtr = catalyst::getStaticAlloca(loc, rewriter, structType, 1).getResult();
    auto adjointPtr =
        LLVM::GEPOp::create(rewriter, loc, ptrType, structType, modifiersPtr,
                            llvm::ArrayRef<LLVM::GEPArg>{0, 0}, LLVM::GEPNoWrapFlags::inbounds);
    auto numControlledPtr =
        LLVM::GEPOp::create(rewriter, loc, ptrType, structType, modifiersPtr,
                            llvm::ArrayRef<LLVM::GEPArg>{0, 1}, LLVM::GEPNoWrapFlags::inbounds);
    auto controlledWiresPtr =
        LLVM::GEPOp::create(rewriter, loc, ptrType, structType, modifiersPtr,
                            llvm::ArrayRef<LLVM::GEPArg>{0, 2}, LLVM::GEPNoWrapFlags::inbounds);
    auto controlledValuesPtr =
        LLVM::GEPOp::create(rewriter, loc, ptrType, structType, modifiersPtr,
                            llvm::ArrayRef<LLVM::GEPArg>{0, 3}, LLVM::GEPNoWrapFlags::inbounds);

    Value ctrlPtr = nullPtr;
    Value valuePtr = nullPtr;
    if (!controlledQubits.empty()) {
        ctrlPtr =
            catalyst::getStaticAlloca(loc, rewriter, ptrType, controlledQubits.size()).getResult();
        valuePtr =
            catalyst::getStaticAlloca(loc, rewriter, boolType, controlledQubits.size()).getResult();
        for (int i = 0; static_cast<size_t>(i) < controlledQubits.size(); i++) {
            {
                auto itemPtr = LLVM::GEPOp::create(rewriter, loc, ptrType, ptrType, ctrlPtr,
                                                   llvm::ArrayRef<LLVM::GEPArg>{i},
                                                   LLVM::GEPNoWrapFlags::inbounds);
                auto qubit = controlledQubits[i];
                LLVM::StoreOp::create(rewriter, loc, qubit, itemPtr);
            }
            {
                auto itemPtr = LLVM::GEPOp::create(rewriter, loc, ptrType, boolType, valuePtr,
                                                   llvm::ArrayRef<LLVM::GEPArg>{i},
                                                   LLVM::GEPNoWrapFlags::inbounds);
                auto value = controlledValues[i];
                LLVM::StoreOp::create(rewriter, loc, value, itemPtr);
            }
        }
    }

    LLVM::StoreOp::create(rewriter, loc, adjointVal, adjointPtr);
    auto ctrlQubits = LLVM::ConstantOp::create(rewriter, loc,
                                               rewriter.getI64IntegerAttr(controlledQubits.size()));
    LLVM::StoreOp::create(rewriter, loc, ctrlQubits, numControlledPtr);
    LLVM::StoreOp::create(rewriter, loc, ctrlPtr, controlledWiresPtr);
    LLVM::StoreOp::create(rewriter, loc, valuePtr, controlledValuesPtr);

    return modifiersPtr;
}

////////////////////////
// Runtime Management //
////////////////////////

template <typename T> struct RTBasedPattern : public OpConversionPattern<T> {
    using OpConversionPattern<T>::OpConversionPattern;

    LogicalResult matchAndRewrite(T op, typename T::Adaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        MLIRContext *ctx = this->getContext();

        StringRef qirName;
        if constexpr (std::is_same_v<T, InitializeOp>) {
            qirName = "__catalyst__rt__initialize";
            Location loc = op->getLoc();
            ModuleOp mod = op->template getParentOfType<ModuleOp>();
            Type intPtrType = LLVM::LLVMPointerType::get(rewriter.getContext());
            Type qirSignature = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                                            /* seed = */ {intPtrType});
            Value seed_val;
            if (op->hasAttr("seed")) {
                IRRewriter::InsertPoint ip = rewriter.saveInsertionPoint();
                OpBuilder::InsertionGuard guard(rewriter); // to reset the insertion point
                rewriter.setInsertionPointToStart(mod.getBody());
                LLVM::GlobalOp seed_glb = LLVM::GlobalOp::create(
                    rewriter, loc, IntegerType::get(ctx, 32), true, LLVM::Linkage::Internal, "seed",
                    cast<IntegerAttr>(op->getAttr("seed")));
                rewriter.restoreInsertionPoint(ip);
                seed_val = LLVM::AddressOfOp::create(rewriter, loc, seed_glb);
            } else {
                // Set seed argument to nullptr for unseeded runs
                seed_val = LLVM::ZeroOp::create(rewriter, loc, intPtrType);
            }
            LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
                rewriter, op, qirName, qirSignature);
            SmallVector<Value> operands = {seed_val};
            rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, operands);
        } else {
            qirName = "__catalyst__rt__finalize";
            Type qirSignature = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx), {});
            LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
                rewriter, op, qirName, qirSignature);
            rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, ValueRange{});
        }

        return success();
    }
};

struct DeviceInitOpPattern : public OpConversionPattern<DeviceInitOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(DeviceInitOp op, DeviceInitOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = this->getContext();
        ModuleOp mod = op->getParentOfType<ModuleOp>();

        StringRef qirName = "__catalyst__rt__device_init"; // (int8_t *, int8_t *, int8_t *) -> void

        Type charPtrType = LLVM::LLVMPointerType::get(rewriter.getContext());
        Type int64Type = IntegerType::get(rewriter.getContext(), 64);
        Type int1Type = IntegerType::get(rewriter.getContext(), 1);
        Type qirSignature = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                                        {/* rtd_lib = */ charPtrType,
                                                         /* rtd_name = */ charPtrType,
                                                         /* rtd_kwargs = */ charPtrType,
                                                         /* shots = */ int64Type,
                                                         /*auto_qubit_management = */ int1Type});
        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        auto rtd_lib = op.getLib().str();
        auto rtd_name = op.getDeviceName().str();
        auto rtd_kwargs = op.getKwargs().str();

        auto rtd_lib_gs = getGlobalString(loc, rewriter, rtd_lib,
                                          StringRef(rtd_lib.c_str(), rtd_lib.length() + 1), mod);
        auto rtd_name_gs = getGlobalString(loc, rewriter, rtd_name,
                                           StringRef(rtd_name.c_str(), rtd_name.length() + 1), mod);
        auto rtd_kwargs_gs = getGlobalString(
            loc, rewriter, rtd_kwargs, StringRef(rtd_kwargs.c_str(), rtd_kwargs.length() + 1), mod);

        SmallVector<Value> operands = {rtd_lib_gs, rtd_name_gs, rtd_kwargs_gs};

        Value shots = op.getShots();
        if (!shots) {
            auto zeroShots = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
            operands.push_back(zeroShots);
        } else {
            operands.push_back(shots);
        }

        Value autoQubitManagement = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI1Type(),
                                                             op.getAutoQubitManagement());
        operands.push_back(autoQubitManagement);

        LLVM::CallOp::create(rewriter, loc, fnDecl, operands);

        rewriter.eraseOp(op);

        return success();
    }
};

struct DeviceReleaseOpPattern : public OpConversionPattern<DeviceReleaseOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(DeviceReleaseOp op, DeviceReleaseOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        MLIRContext *ctx = this->getContext();

        StringRef qirName = "__catalyst__rt__device_release";

        Type qirSignature = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx), {});

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, ValueRange{});

        return success();
    }
};

struct NumQubitsOpPattern : public OpConversionPattern<NumQubitsOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(NumQubitsOp op, NumQubitsOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        MLIRContext *ctx = this->getContext();

        StringRef qirName = "__catalyst__rt__num_qubits";

        Type qirSignature = LLVM::LLVMFunctionType::get(IntegerType::get(ctx, 64), {});

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, ValueRange{});

        return success();
    }
};

///////////////////////
// Memory Management //
///////////////////////

struct AllocOpPattern : public OpConversionPattern<AllocOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(AllocOp op, AllocOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        StringRef qirName = "__catalyst__rt__qubit_allocate_array";
        Type qirSignature = LLVM::LLVMFunctionType::get(conv->convertType(QuregType::get(ctx)),
                                                        IntegerType::get(ctx, 64));

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        Value nQubits = adaptor.getNqubits();
        if (!nQubits) {
            nQubits = LLVM::ConstantOp::create(rewriter, loc, op.getNqubitsAttrAttr());
        }

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, nQubits);

        return success();
    }
};

struct AllocQubitOpPattern : public OpConversionPattern<AllocQubitOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(AllocQubitOp op, AllocQubitOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        StringRef qirName = "__catalyst__rt__qubit_allocate";
        Type qirSignature = LLVM::LLVMFunctionType::get(conv->convertType(QubitType::get(ctx)), {});

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, ValueRange{});

        return success();
    }
};

struct DeallocOpPattern : public OpConversionPattern<DeallocOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(DeallocOp op, DeallocOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        StringRef qirName = "__catalyst__rt__qubit_release_array";
        Type qirSignature = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                                        conv->convertType(QuregType::get(ctx)));

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, adaptor.getOperands());

        return success();
    }
};

struct DeallocQubitOpPattern : public OpConversionPattern<DeallocQubitOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(DeallocQubitOp op, DeallocQubitOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        StringRef qirName = "__catalyst__rt__qubit_release";
        Type qirSignature = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                                        conv->convertType(QubitType::get(ctx)));

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, adaptor.getOperands());

        return success();
    }
};

struct ExtractOpPattern : public OpConversionPattern<ExtractOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(ExtractOp op, ExtractOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        StringRef qirName = "__catalyst__rt__array_get_element_ptr_1d";
        Type qirSignature = LLVM::LLVMFunctionType::get(
            LLVM::LLVMPointerType::get(rewriter.getContext()),
            {conv->convertType(QuregType::get(ctx)), IntegerType::get(ctx, 64)});

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        Value index = adaptor.getIdx();
        if (!index) {
            index = LLVM::ConstantOp::create(rewriter, loc, op.getIdxAttrAttr());
        }
        SmallVector<Value> operands = {adaptor.getQreg(), index};

        Value elemPtr = LLVM::CallOp::create(rewriter, loc, fnDecl, operands).getResult();
        rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, conv->convertType(QubitType::get(ctx)),
                                                  elemPtr);

        return success();
    }
};

struct InsertOpDefaultPattern : public OpConversionPattern<InsertOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(InsertOp op, InsertOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        // Unravel use-def chain of quantum register values, converting back to reference semantics.
        rewriter.replaceOp(op, adaptor.getInQreg());
        return success();
    }
};

struct InsertOpArrayBackedPattern : public OpConversionPattern<InsertOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(InsertOp op, InsertOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        StringRef qirName = "__catalyst__rt__array_update_element_1d";
        Type qirSignature = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                                        {conv->convertType(QuregType::get(ctx)),
                                                         IntegerType::get(ctx, 64),
                                                         conv->convertType(QubitType::get(ctx))});

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        Value index = adaptor.getIdx();
        if (!index) {
            index = LLVM::ConstantOp::create(rewriter, loc, op.getIdxAttrAttr());
        }
        SmallVector<Value> operands = {adaptor.getInQreg(), index, adaptor.getQubit()};

        LLVM::CallOp::create(rewriter, loc, fnDecl, operands);

        SmallVector<Value> values = {adaptor.getInQreg()};
        rewriter.replaceOp(op, values);

        return success();
    }
};

///////////////////
// Quantum Gates //
///////////////////

// Lowering pattern for CustomOp and OperatorOp
// Note that param_map and static_data on OperatorOp are currently ignored
// Work wires on operator op inherited from control regions (i.e. those named after
// catalyst::CTRL_WORK_WIRES in qubit_map) are also ignored.
template <typename OpTy> struct QuantumOpPattern : public OpConversionPattern<OpTy> {
    using OpConversionPattern<OpTy>::OpConversionPattern;

    LogicalResult matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        ArrayRef<int64_t> ctrlWorkWireIndices;
        if (auto operatorOp = dyn_cast<OperatorOp>(op.getOperation())) {
            if (operatorOp.getInQreg() || !operatorOp.getArrQubitIndices().empty() ||
                operatorOp.getArrCtrlIndices() || operatorOp.getArrCtrlValues() ||
                operatorOp.getUID() || !operatorOp.getForwardArgs().empty()) {
                return rewriter.notifyMatchFailure(
                    op, "register operands, UID, and forwarded arguments are not supported");
            }
            if (DictionaryAttr qubitMap = operatorOp.getQubitMap()) {
                if (auto workWires = qubitMap.getAs<DenseI64ArrayAttr>(catalyst::CTRL_WORK_WIRES)) {
                    ctrlWorkWireIndices = workWires.asArrayRef();
                }
            }
        }

        Location loc = op.getLoc();
        MLIRContext *ctx = this->getContext();

        const TypeConverter *conv = this->getTypeConverter();
        auto modifiersPtr = getModifiersPtr(loc, rewriter, conv, op.getAdjointFlag(),
                                            adaptor.getInCtrlQubits(), adaptor.getInCtrlValues());

        SmallVector<Value> params;
        for (auto [param, convertedParam] : llvm::zip(op.getParams(), adaptor.getParams())) {
            if (isa<BaseMemRefType>(param.getType())) {
                // Runtime functions take pointers to memref descriptors.
                Value descriptor =
                    catalyst::getStaticAlloca(loc, rewriter, convertedParam.getType(), 1);
                LLVM::StoreOp::create(rewriter, loc, convertedParam, descriptor);
                params.push_back(descriptor);
            } else {
                params.push_back(convertedParam);
            }
        }

        // Control work wires are only needed for decomposition, not runtime calls.
        SmallVector<Value> runtimeQubits;
        for (auto [index, qubit] : llvm::enumerate(adaptor.getInQubits())) {
            if (!llvm::is_contained(ctrlWorkWireIndices, index)) {
                runtimeQubits.push_back(qubit);
            }
        }

        const std::string gateName = op.getOperatorName();
        const bool hasVariadicInputQbits = gateName == "Identity" || gateName == "MultiRZ" ||
                                           gateName == "PCPhase" || gateName == "QubitUnitary";

        std::string qirName = "__catalyst__qis__" + gateName;
        SmallVector<Type> argTypes;
        for (Value param : params) {
            argTypes.push_back(param.getType());
        }
        if (hasVariadicInputQbits) {
            // Since input qubits would be extracted through va_list in C,
            // thus we should add an additional information for number of qubits
            argTypes.insert(argTypes.end(), modifiersPtr.getType());
            argTypes.insert(argTypes.end(), IntegerType::get(ctx, 64));
        } else {
            for (Value qubit : runtimeQubits) {
                argTypes.push_back(qubit.getType());
            }
            argTypes.insert(argTypes.end(), modifiersPtr.getType());
        }

        Type qirSignature = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx), argTypes,
                                                        /*isVarArg=*/hasVariadicInputQbits);
        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        SmallVector<Value> args(params);
        if (hasVariadicInputQbits) {
            // Get the number of runtime qubits and place them at the end of the arguments.
            int64_t numQubits = runtimeQubits.size();
            args.insert(args.end(), modifiersPtr);
            args.insert(args.end(), LLVM::ConstantOp::create(
                                        rewriter, loc, rewriter.getI64IntegerAttr(numQubits)));
            args.insert(args.end(), runtimeQubits.begin(), runtimeQubits.end());
        } else {
            args.insert(args.end(), runtimeQubits.begin(), runtimeQubits.end());
            args.insert(args.end(), modifiersPtr);
        }

        LLVM::CallOp::create(rewriter, loc, fnDecl, args);
        SmallVector<Value> values;
        values.insert(values.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        values.insert(values.end(), adaptor.getInCtrlQubits().begin(),
                      adaptor.getInCtrlQubits().end());
        rewriter.replaceOp(op, values);

        return success();
    }
};

struct GlobalPhaseOpPattern : public OpConversionPattern<GlobalPhaseOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(GlobalPhaseOp op, GlobalPhaseOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();
        auto modifiersPtr = getModifiersPtr(loc, rewriter, conv, op.getAdjointFlag(),
                                            adaptor.getInCtrlQubits(), adaptor.getInCtrlValues());

        std::string qirName = "__catalyst__qis__GlobalPhase";
        Type qirSignature = LLVM::LLVMFunctionType::get(
            LLVM::LLVMVoidType::get(ctx), {Float64Type::get(ctx), modifiersPtr.getType()});

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);
        SmallVector<Value> args;
        args.insert(args.end(), adaptor.getAngle());
        args.insert(args.end(), modifiersPtr);

        LLVM::CallOp::create(rewriter, loc, fnDecl, args);
        rewriter.eraseOp(op);

        return success();
    }
};

struct MultiRZOpPattern : public OpConversionPattern<MultiRZOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(MultiRZOp op, MultiRZOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();
        auto modifiersPtr = getModifiersPtr(loc, rewriter, conv, op.getAdjointFlag(),
                                            adaptor.getInCtrlQubits(), adaptor.getInCtrlValues());

        std::string qirName = "__catalyst__qis__MultiRZ";
        Type qirSignature = LLVM::LLVMFunctionType::get(
            LLVM::LLVMVoidType::get(ctx),
            {Float64Type::get(ctx), modifiersPtr.getType(), IntegerType::get(ctx, 64)},
            /*isVarArg=*/true);

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        int64_t numQubits = op.getOutQubits().size();
        SmallVector<Value> args;
        args.insert(args.end(), adaptor.getTheta());
        args.insert(args.end(), modifiersPtr);
        args.insert(args.end(),
                    LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(numQubits)));
        args.insert(args.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        LLVM::CallOp::create(rewriter, loc, fnDecl, args);

        SmallVector<Value> values;
        values.insert(values.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        values.insert(values.end(), adaptor.getInCtrlQubits().begin(),
                      adaptor.getInCtrlQubits().end());
        rewriter.replaceOp(op, values);

        return success();
    }
};

struct PauliRotOpPattern : public OpConversionPattern<PauliRotOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(PauliRotOp op, PauliRotOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        const TypeConverter *conv = getTypeConverter();
        ModuleOp mod = op->getParentOfType<ModuleOp>();
        auto modifiersPtr = getModifiersPtr(loc, rewriter, conv, op.getAdjointFlag(),
                                            adaptor.getInCtrlQubits(), adaptor.getInCtrlValues());

        Value pauliWordPtr = getPauliProductPtr(loc, rewriter, mod, op.getPauliProduct());
        Value thetaValue = adaptor.getAngle();
        Value cond = LLVM::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(true));

        createPauliRotCall(loc, rewriter, op.getOperation(), pauliWordPtr, thetaValue, modifiersPtr,
                           cond, adaptor.getInQubits());

        SmallVector<Value> values;
        values.insert(values.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        values.insert(values.end(), adaptor.getInCtrlQubits().begin(),
                      adaptor.getInCtrlQubits().end());
        rewriter.replaceOp(op.getOperation(), values);

        return success();
    }
};

struct PCPhaseOpPattern : public OpConversionPattern<PCPhaseOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(PCPhaseOp op, PCPhaseOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();
        auto modifiersPtr = getModifiersPtr(loc, rewriter, conv, op.getAdjointFlag(),
                                            adaptor.getInCtrlQubits(), adaptor.getInCtrlValues());

        std::string qirName = "__catalyst__qis__PCPhase";
        Type qirSignature =
            LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                        {Float64Type::get(ctx), IntegerType::get(ctx, 64),
                                         modifiersPtr.getType(), IntegerType::get(ctx, 64)},
                                        /*isVarArg=*/true);

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        int64_t numQubits = op.getOutQubits().size();
        SmallVector<Value> args;
        args.insert(args.end(), adaptor.getTheta());
        args.insert(args.end(), LLVM::ConstantOp::create(rewriter, loc,
                                                         rewriter.getI64IntegerAttr(op.getDim())));
        args.insert(args.end(), modifiersPtr);
        args.insert(args.end(),
                    LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(numQubits)));
        args.insert(args.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        LLVM::CallOp::create(rewriter, loc, fnDecl, args);

        SmallVector<Value> values;
        values.insert(values.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        values.insert(values.end(), adaptor.getInCtrlQubits().begin(),
                      adaptor.getInCtrlQubits().end());
        rewriter.replaceOp(op, values);

        return success();
    }
};

struct QubitUnitaryOpPattern : public OpConversionPattern<QubitUnitaryOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(QubitUnitaryOp op, QubitUnitaryOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();
        auto modifiersPtr = getModifiersPtr(loc, rewriter, conv, op.getAdjointFlag(),
                                            adaptor.getInCtrlQubits(), adaptor.getInCtrlValues());

        assert(isa<MemRefType>(op.getMatrix().getType()) &&
               "unitary must take in memref before lowering");

        Type matrixType = conv->convertType(
            MemRefType::get({UNKNOWN, UNKNOWN}, ComplexType::get(Float64Type::get(ctx))));

        std::string qirName = "__catalyst__qis__QubitUnitary";
        Type qirSignature =
            LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                        {LLVM::LLVMPointerType::get(rewriter.getContext()),
                                         modifiersPtr.getType(), IntegerType::get(ctx, 64)},
                                        /*isVarArg=*/true);

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        int64_t numQubits = adaptor.getInQubits().size();
        SmallVector<Value> args = adaptor.getOperands();
        args.insert(args.begin() + 1,
                    LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(numQubits)));
        args.insert(args.begin() + 1, modifiersPtr);
        // Replace the memref argument (LLVM struct) with a pointer to memref.
        args[0] = catalyst::getStaticAlloca(loc, rewriter, matrixType, 1);
        LLVM::StoreOp::create(rewriter, loc, adaptor.getMatrix(), args[0]);

        LLVM::CallOp::create(rewriter, loc, fnDecl, args);

        SmallVector<Value> values;
        values.insert(values.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        values.insert(values.end(), adaptor.getInCtrlQubits().begin(),
                      adaptor.getInCtrlQubits().end());
        rewriter.replaceOp(op, values);

        return success();
    }
};

/////////////////
// Observables //
/////////////////

struct ComputationalBasisOpPattern : public OpConversionPattern<ComputationalBasisOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(ComputationalBasisOp op, ComputationalBasisOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        // We use a temporary unrealized conversion op to send the SSA values
        // of the compbasis op to the measurement ops
        // This is because as a full dialect conversion pass, we cannot simply
        // keep the original compbasis op in the quantum dialect

        // In runtime capi, the measurement stubs can take in one of two things:
        // 1. An explicit list of qubits, for partial measurements
        // 2. No qubits, to measure all qubits on the device
        // Therefore, for the qubit case, let the unrealized cast op carry the list of qubits
        // and for qreg case, let the unrealized cast op carry no arguments

        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(
            op, conv->convertType(ObservableType::get(ctx)), adaptor.getQubits());

        return success();
    }
};

struct NamedObsOpPattern : public OpConversionPattern<NamedObsOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(NamedObsOp op, NamedObsOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        StringRef qirName = "__catalyst__qis__NamedObs";
        Type qirSignature = LLVM::LLVMFunctionType::get(
            conv->convertType(ObservableType::get(ctx)),
            {IntegerType::get(ctx, 64), conv->convertType(QubitType::get(ctx))});

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        auto obsTypeInt = static_cast<uint32_t>(op.getType());
        Value obsType =
            LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(obsTypeInt));
        SmallVector<Value> args = {obsType, adaptor.getQubit()};

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, args);

        return success();
    }
};

struct HermitianOpPattern : public OpConversionPattern<HermitianOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(HermitianOp op, HermitianOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        assert(isa<MemRefType>(op.getMatrix().getType()) &&
               "hermitian must take in memref before lowering");

        Type matrixType = conv->convertType(
            MemRefType::get({UNKNOWN, UNKNOWN}, ComplexType::get(Float64Type::get(ctx))));

        StringRef qirName = "__catalyst__qis__HermitianObs";
        Type qirSignature = LLVM::LLVMFunctionType::get(
            conv->convertType(ObservableType::get(ctx)),
            {LLVM::LLVMPointerType::get(rewriter.getContext()), IntegerType::get(ctx, 64)},
            /*isVarArg=*/true);

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        int64_t numQubits = op.getQubits().size();
        SmallVector<Value> args = adaptor.getOperands();
        args.insert(args.begin() + 1,
                    LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(numQubits)));
        // Replace the memref argument (LLVM struct) with a pointer to memref.
        args[0] = catalyst::getStaticAlloca(loc, rewriter, matrixType, 1);
        LLVM::StoreOp::create(rewriter, loc, adaptor.getMatrix(), args[0]);

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, args);

        return success();
    }
};

struct TensorOpPattern : public OpConversionPattern<TensorOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(TensorOp op, TensorOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        StringRef qirName = "__catalyst__qis__TensorObs";
        Type qirSignature =
            LLVM::LLVMFunctionType::get(conv->convertType(ObservableType::get(ctx)),
                                        IntegerType::get(ctx, 64), /*isVarArg=*/true);

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        int64_t numTerms = op.getTerms().size();
        SmallVector<Value> args = adaptor.getOperands();
        args.insert(args.begin(),
                    LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(numTerms)));

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, args);

        return success();
    }
};

struct HamiltonianOpPattern : public OpConversionPattern<HamiltonianOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(HamiltonianOp op, HamiltonianOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        assert(isa<MemRefType>(op.getCoeffs().getType()) &&
               "hamiltonian must take in memref before lowering");

        Type vectorType = conv->convertType(MemRefType::get({UNKNOWN}, Float64Type::get(ctx)));

        StringRef qirName = "__catalyst__qis__HamiltonianObs";
        Type qirSignature = LLVM::LLVMFunctionType::get(
            conv->convertType(ObservableType::get(ctx)),
            {LLVM::LLVMPointerType::get(rewriter.getContext()), IntegerType::get(ctx, 64)},
            /*isVarArg=*/true);

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        int64_t numTerms = op.getTerms().size();
        SmallVector<Value> args = adaptor.getOperands();
        args.insert(args.begin() + 1,
                    LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(numTerms)));
        // Replace the memref argument (LLVM struct) with a pointer to memref.
        args[0] = catalyst::getStaticAlloca(loc, rewriter, vectorType, 1);
        LLVM::StoreOp::create(rewriter, loc, adaptor.getCoeffs(), args[0]);

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, args);

        return success();
    }
};

//////////////////
// Measurements //
//////////////////

struct MeasurementOpPattern : public OpConversionPattern<MeasurementOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(MeasurementOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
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
        for (char pauli : pauliWord.getValue()) {
            if (pauli != 'I' && pauli != 'X' && pauli != 'Y' && pauli != 'Z') {
                return rewriter.notifyMatchFailure(op, "invalid Pauli word");
            }
        }
        // The outcome to keep, after the sign; -1 means none. The frontend represents an unset
        // value as None. A device that cannot postselect fails at run time.
        int32_t postselect = -1;
        if (auto value = staticData.get("postselect")) {
            auto none = dyn_cast<TypeAttr>(value);
            auto outcome = dyn_cast<IntegerAttr>(value);
            if (outcome && (outcome.getInt() == 0 || outcome.getInt() == 1)) {
                postselect = static_cast<int32_t>(outcome.getInt());
            } else if (!(none && isa<NoneType>(none.getValue()))) {
                return rewriter.notifyMatchFailure(op, "postselect must be 0, 1 or None");
            }
        }

        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        ModuleOp mod = op->getParentOfType<ModuleOp>();
        std::string word = pauliWord.getValue().str();
        Value pauliWordPtr = getGlobalString(loc, rewriter, "pauli_word_" + word,
                                             StringRef(word.c_str(), word.size() + 1), mod);
        Value negated = LLVM::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(false));
        Value selectSwitch = LLVM::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(true));

        Type ptrType = LLVM::LLVMPointerType::get(ctx);
        Type qirSignature = LLVM::LLVMFunctionType::get(
            getTypeConverter()->convertType(ResultType::get(ctx)),
            {ptrType, rewriter.getI1Type(), ptrType, rewriter.getI1Type(), rewriter.getI1Type(),
             rewriter.getI32Type(), rewriter.getI64Type()},
            /*isVarArg=*/true);
        auto fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, "__catalyst__qis__PauliMeasure", qirSignature);
        Value postselectValue =
            LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(postselect));
        Value numQubits = LLVM::ConstantOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(adaptor.getInQubits().size()));
        SmallVector<Value> args = {pauliWordPtr, negated,         pauliWordPtr, negated,
                                   selectSwitch, postselectValue, numQubits};
        llvm::append_range(args, adaptor.getInQubits());
        Value resultPtr = LLVM::CallOp::create(rewriter, loc, fnDecl, args).getResult();

        SmallVector<Value> replacements;
        if (!results.empty()) {
            replacements.push_back(
                LLVM::LoadOp::create(rewriter, loc, rewriter.getI1Type(), resultPtr));
        }
        llvm::append_range(replacements, adaptor.getInQubits());
        rewriter.replaceOp(op, replacements);
        return success();
    }
};

struct MeasureOpPattern : public OpConversionPattern<MeasureOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(MeasureOp op, MeasureOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        // Add postselect and qubit types to the function signature
        Type qubitTy = conv->convertType(QubitType::get(ctx));
        Type postselectTy = IntegerType::get(ctx, 32);
        SmallVector<Type> argSignatures = {qubitTy, postselectTy};

        StringRef qirName = "__catalyst__qis__Measure";
        Type qirSignature =
            LLVM::LLVMFunctionType::get(conv->convertType(ResultType::get(ctx)), argSignatures);

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        // Create the postselect value. If not given, it defaults to NO_POSTSELECT
        LLVM::ConstantOp postselect = LLVM::ConstantOp::create(
            rewriter, loc,
            op.getPostselect() ? op.getPostselectAttr()
                               : rewriter.getI32IntegerAttr(NO_POSTSELECT));

        // Add qubit and postselect values as arguments of the CallOp
        SmallVector<Value> args = {adaptor.getInQubit(), postselect};

        Value resultPtr = LLVM::CallOp::create(rewriter, loc, fnDecl, args).getResult();
        // On a delegated program the result is a handle, and is not read.
        if (isa<ResultType>(op.getMres().getType())) {
            rewriter.replaceOp(op, {resultPtr, adaptor.getInQubit()});
            return success();
        }
        Value mres = LLVM::LoadOp::create(rewriter, loc, IntegerType::get(ctx, 1), resultPtr);
        rewriter.replaceOp(op, {mres, adaptor.getInQubit()});

        return success();
    }
};

////////////////////////////////
// Delegated feed-forward     //
////////////////////////////////

/// Declare the runtime function `name` and call it.
Value callRuntime(ConversionPatternRewriter &rewriter, Operation *op, StringRef name,
                  Type resultType, ValueRange args) {
    MLIRContext *ctx = rewriter.getContext();
    Type returnType = resultType ? resultType : LLVM::LLVMVoidType::get(ctx);
    Type signature = LLVM::LLVMFunctionType::get(returnType, SmallVector<Type>(args.getTypes()));
    LLVM::LLVMFuncOp fnDecl =
        catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(rewriter, op, name, signature);
    auto call = LLVM::CallOp::create(rewriter, op->getLoc(), fnDecl, args);
    return resultType ? call.getResult() : Value{};
}

struct DelegateOpPattern : public OpConversionPattern<DelegateOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(DelegateOp op, DelegateOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        ModuleOp mod = op->getParentOfType<ModuleOp>();

        // The program fails at load on a device without the Delegated extension. The runtime
        // returns the table, which the per-op entry points look up again, so it is unused here.
        StringRef table = "Delegated";
        Value name = getGlobalString(loc, rewriter, "device_extension_Delegated",
                                     StringRef(table.data(), table.size() + 1), mod);
        Value version = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(1));
        callRuntime(rewriter, op, "__catalyst__rt__device_require",
                    LLVM::LLVMPointerType::get(rewriter.getContext()), {name, version});

        Value mode = LLVM::ConstantOp::create(
            rewriter, loc,
            rewriter.getI32IntegerAttr(static_cast<int32_t>(op.getPostselectMode())));
        callRuntime(rewriter, op, "__catalyst__qis__BeginDelegatedProgram", {}, {mode});

        rewriter.eraseOp(op);
        return success();
    }
};

template <typename OpTy> struct ResultOpPattern : public OpConversionPattern<OpTy> {
    using OpConversionPattern<OpTy>::OpConversionPattern;

    LogicalResult matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
        SmallVector<Value> args(adaptor.getOperands());
        StringRef name;
        if constexpr (std::is_same_v<OpTy, ResultConstantOp>) {
            args.push_back(LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                                    rewriter.getBoolAttr(op.getValue())));
            name = "__catalyst__qis__ResultConstant";
        } else if constexpr (std::is_same_v<OpTy, ResultXorOp>) {
            name = "__catalyst__qis__ResultXor";
        } else if constexpr (std::is_same_v<OpTy, ResultNotOp>) {
            name = "__catalyst__qis__ResultNot";
        } else if constexpr (std::is_same_v<OpTy, ResultSelectOp>) {
            name = "__catalyst__qis__ResultSelect";
        } else {
            static_assert(std::is_same_v<OpTy, ResultReleaseOp>, "unexpected result op");
            callRuntime(rewriter, op, "__catalyst__qis__ReleaseResult", {}, args);
            rewriter.eraseOp(op);
            return success();
        }
        rewriter.replaceOp(op, callRuntime(rewriter, op, name, ptrType, args));
        return success();
    }
};

struct PredicatePushOpPattern : public OpConversionPattern<PredicatePushOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(PredicatePushOp op, PredicatePushOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        callRuntime(rewriter, op, "__catalyst__qis__PushPredicate", {}, {adaptor.getCondition()});
        rewriter.eraseOp(op);
        return success();
    }
};

struct PredicatePopOpPattern : public OpConversionPattern<PredicatePopOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(PredicatePopOp op, PredicatePopOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        callRuntime(rewriter, op, "__catalyst__qis__PopPredicate", {}, {});
        rewriter.eraseOp(op);
        return success();
    }
};

template <typename T> class SampleBasedPattern : public OpConversionPattern<T> {
    using OpConversionPattern<T>::OpConversionPattern;

  protected:
    Value performRewrite(ConversionPatternRewriter &rewriter, Type structType, StringRef qirName,
                         T op, typename T::Adaptor adaptor) const {
        Location loc = op.getLoc();
        MLIRContext *ctx = this->getContext();

        Type qirSignature = LLVM::LLVMFunctionType::get(
            LLVM::LLVMVoidType::get(ctx),
            {LLVM::LLVMPointerType::get(rewriter.getContext()), IntegerType::get(ctx, 64)},
            /*isVarArg=*/true);

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        // We need to handle the C ABI convention of passing the result memref
        // as a struct pointer in the first argument to the C function.
        Value structPtr = catalyst::getStaticAlloca(loc, rewriter, structType, 1);

        // For now obtain the qubit values from an unrealized cast created by the
        // ComputationalBasisOp lowering. Improve this once the runtime interface changes to
        // accept observables for sample.
        assert(isa<UnrealizedConversionCastOp>(adaptor.getObs().getDefiningOp()));
        ValueRange qubits = adaptor.getObs().getDefiningOp()->getOperands();

        Value numQubits =
            LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(qubits.size()));
        SmallVector<Value> args = {structPtr, numQubits};
        args.insert(args.end(), qubits.begin(), qubits.end());

        if constexpr (std::is_same_v<T, SampleOp>) {
            LLVM::StoreOp::create(rewriter, loc, adaptor.getInData(), structPtr);
        } else if constexpr (std::is_same_v<T, CountsOp>) {
            auto aStruct = LLVM::UndefOp::create(rewriter, loc, structType);
            auto bStruct = LLVM::InsertValueOp::create(
                rewriter, loc, aStruct, adaptor.getInEigvals(), SmallVector<int64_t>{0});
            auto cStruct = LLVM::InsertValueOp::create(
                rewriter, loc, bStruct, adaptor.getInCounts(), SmallVector<int64_t>{1});
            LLVM::StoreOp::create(rewriter, loc, cStruct, structPtr);
        }

        LLVM::CallOp::create(rewriter, loc, fnDecl, args);

        return structPtr;
    };
};

struct SampleOpPattern : public SampleBasedPattern<SampleOp> {
    using SampleBasedPattern::SampleBasedPattern;

    LogicalResult matchAndRewrite(SampleOp op, SampleOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        if (!op.isBufferized()) {
            return op.emitOpError("op must be bufferized before lowering to LLVM");
        }

        Type matrixType =
            conv->convertType(MemRefType::get({UNKNOWN, UNKNOWN}, Float64Type::get(ctx)));

        StringRef qirName = "__catalyst__qis__Sample";
        performRewrite(rewriter, matrixType, qirName, op, adaptor);
        rewriter.eraseOp(op);

        return success();
    }
};

struct CountsOpPattern : public SampleBasedPattern<CountsOp> {
    using SampleBasedPattern::SampleBasedPattern;

    LogicalResult matchAndRewrite(CountsOp op, CountsOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        MLIRContext *ctx = getContext();
        const TypeConverter *conv = getTypeConverter();

        if (!op.isBufferized()) {
            return op.emitOpError("op must be bufferized before lowering to LLVM");
        }

        Type vector1Type = conv->convertType(MemRefType::get({UNKNOWN}, Float64Type::get(ctx)));
        Type vector2Type = conv->convertType(MemRefType::get({UNKNOWN}, IntegerType::get(ctx, 64)));
        Type structType = LLVM::LLVMStructType::getLiteral(ctx, {vector1Type, vector2Type});

        StringRef qirName = "__catalyst__qis__Counts";
        performRewrite(rewriter, structType, qirName, op, adaptor);
        rewriter.eraseOp(op);

        return success();
    }
};

template <typename T> struct StatsBasedPattern : public OpConversionPattern<T> {
    using OpConversionPattern<T>::OpConversionPattern;

    LogicalResult matchAndRewrite(T op, typename T::Adaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        MLIRContext *ctx = this->getContext();
        const TypeConverter *conv = this->getTypeConverter();

        StringRef qirName;
        if constexpr (std::is_same_v<T, ExpvalOp>) {
            qirName = "__catalyst__qis__Expval";
        } else {
            qirName = "__catalyst__qis__Variance";
        }

        Type qirSignature = LLVM::LLVMFunctionType::get(
            Float64Type::get(ctx), conv->convertType(ObservableType::get(ctx)));

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fnDecl, adaptor.getObs());

        return success();
    }
};

template <typename T> struct StateBasedPattern : public OpConversionPattern<T> {
    using OpConversionPattern<T>::OpConversionPattern;

    LogicalResult matchAndRewrite(T op, typename T::Adaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        Location loc = op.getLoc();
        MLIRContext *ctx = this->getContext();
        const TypeConverter *conv = this->getTypeConverter();

        if (!op.isBufferized()) {
            return op.emitOpError("op must be bufferized before lowering to LLVM");
        }

        Type vectorType;
        StringRef qirName;
        if constexpr (std::is_same_v<T, ProbsOp>) {
            vectorType = conv->convertType(MemRefType::get({UNKNOWN}, Float64Type::get(ctx)));
            qirName = "__catalyst__qis__Probs";
        } else {
            vectorType = conv->convertType(
                MemRefType::get({UNKNOWN}, ComplexType::get(Float64Type::get(ctx))));
            qirName = "__catalyst__qis__State";
        }

        Type qirSignature = LLVM::LLVMFunctionType::get(
            LLVM::LLVMVoidType::get(ctx),
            {LLVM::LLVMPointerType::get(rewriter.getContext()), IntegerType::get(ctx, 64)},
            /*isVarArg=*/true);

        LLVM::LLVMFuncOp fnDecl = catalyst::ensureFunctionDeclaration<LLVM::LLVMFuncOp>(
            rewriter, op, qirName, qirSignature);

        // We need to handle the C ABI convention of passing the result memref
        // as a struct pointer in the first argument to the C function.
        Value structPtr = catalyst::getStaticAlloca(loc, rewriter, vectorType, 1);
        LLVM::StoreOp::create(rewriter, loc, adaptor.getStateIn(), structPtr);

        // For now obtain the qubit values from an unrealized cast created by the
        // ComputationalBasisOp lowering. Improve this once the runtime interface changes to
        // accept observables for sample.
        assert(isa<UnrealizedConversionCastOp>(adaptor.getObs().getDefiningOp()));
        ValueRange qubits = adaptor.getObs().getDefiningOp()->getOperands();

        SmallVector<Value> args = {structPtr};
        if constexpr (std::is_same_v<T, ProbsOp>) {
            Value numQubits =
                LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(qubits.size()));
            args.push_back(numQubits);
            args.insert(args.end(), qubits.begin(), qubits.end());
        } else {
            // __catalyst__qis__State does not support individual qubit measurements yet, so it must
            // be invoked without specific specific qubits (i.e. measure the whole register).
            Value numQubits =
                LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
            args.push_back(numQubits);
        }

        LLVM::CallOp::create(rewriter, loc, fnDecl, args);
        rewriter.eraseOp(op);

        return success();
    }
};

struct SetStateOpPattern : public OpConversionPattern<SetStateOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(SetStateOp op, SetStateOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        bool isVarArg = true;
        MLIRContext *ctx = rewriter.getContext();
        auto i64 = IntegerType::get(ctx, 64);
        auto voidTy = LLVM::LLVMVoidType::get(ctx);
        auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
        ModuleOp moduleOp = op->getParentOfType<ModuleOp>();
        auto func = mlir::LLVM::lookupOrCreateFn(rewriter, moduleOp, "__catalyst__qis__SetState",
                                                 {ptrTy, i64}, voidTy, isVarArg)
                        .value();

        SmallVector<Value> args;

        auto structTy = adaptor.getInState().getType();

        Location loc = op.getLoc();

        auto allocaOp = catalyst::getStaticAlloca(loc, rewriter, structTy, 1);
        auto allocaPtr = allocaOp.getResult();

        auto size = adaptor.getInQubits().size();
        Value c = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(size));
        args.push_back(allocaPtr);
        args.push_back(c);
        args.insert(args.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        LLVM::StoreOp::create(rewriter, loc, adaptor.getInState(), allocaPtr);

        SmallVector<Value> values;
        values.insert(values.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        LLVM::CallOp::create(rewriter, loc, func, args);
        rewriter.replaceOp(op, values);
        return success();
    }
};

struct SetBasisStateOpPattern : public OpConversionPattern<SetBasisStateOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(SetBasisStateOp op, SetBasisStateOpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override {
        bool isVarArg = true;
        MLIRContext *ctx = rewriter.getContext();
        auto i64 = IntegerType::get(ctx, 64);
        auto voidTy = LLVM::LLVMVoidType::get(ctx);
        auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
        ModuleOp moduleOp = op->getParentOfType<ModuleOp>();
        auto func =
            mlir::LLVM::lookupOrCreateFn(rewriter, moduleOp, "__catalyst__qis__SetBasisState",
                                         {ptrTy, i64}, voidTy, isVarArg)
                .value();

        SmallVector<Value> args;

        auto structTy = adaptor.getBasisState().getType();

        Location loc = op.getLoc();

        auto allocaOp = catalyst::getStaticAlloca(loc, rewriter, structTy, 1);
        auto allocaPtr = allocaOp.getResult();

        auto size = adaptor.getInQubits().size();
        Value c = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(size));
        args.push_back(allocaPtr);
        args.push_back(c);
        args.insert(args.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        LLVM::StoreOp::create(rewriter, loc, adaptor.getBasisState(), allocaPtr);

        SmallVector<Value> values;
        values.insert(values.end(), adaptor.getInQubits().begin(), adaptor.getInQubits().end());
        LLVM::CallOp::create(rewriter, loc, func, args);
        rewriter.replaceOp(op, values);
        return success();
    }
};

} // namespace

namespace catalyst {
namespace quantum {

void flattenPredicatedOps(Operation *root) {
    IRRewriter rewriter(root->getContext());
    // Inner ops first, so that each region is flat when its parent is flattened.
    SmallVector<PredicatedOp> worklist;
    root->walk<WalkOrder::PostOrder>([&](PredicatedOp op) { worklist.push_back(op); });
    for (PredicatedOp op : worklist) {
        Location loc = op.getLoc();
        const size_t numQubits = op.getQubits().size();
        Value condition = op.getCondition();
        rewriter.setInsertionPoint(op);

        // Inline a region at the op, on the given qubits; returns its yielded values, and which
        // of them the region defined.
        auto inlineRegion = [&](Region &region, ValueRange qubits) {
            Block *block = &region.front();
            auto yield = cast<YieldOp>(block->getTerminator());
            SmallVector<Value> yielded(yield.getRetvals());
            SmallVector<bool> local;
            for (Value &value : yielded) {
                // A yielded block argument is replaced by its qubit when the block is inlined.
                if (auto arg = dyn_cast<BlockArgument>(value); arg && arg.getOwner() == block) {
                    value = qubits[arg.getArgNumber()];
                    local.push_back(false);
                    continue;
                }
                local.push_back(region.isAncestor(value.getParentRegion()));
            }
            rewriter.eraseOp(yield);
            rewriter.inlineBlockBefore(block, op, qubits);
            return std::pair{yielded, local};
        };
        // A region that holds no op needs no predicate.
        auto isEmpty = [](Region &region) { return region.front().getOperations().size() == 1; };

        const bool thenEmpty = isEmpty(op.getThenRegion());
        const bool elseEmpty = isEmpty(op.getElseRegion());
        if (!thenEmpty) {
            PredicatePushOp::create(rewriter, loc, condition);
        }
        SmallVector<Value> qubits(op.getQubits());
        auto [thenValues, thenLocal] = inlineRegion(op.getThenRegion(), qubits);
        if (!thenEmpty) {
            PredicatePopOp::create(rewriter, loc);
        }
        Value negated;
        if (!elseEmpty) {
            negated = ResultNotOp::create(rewriter, loc, condition.getType(), condition);
            PredicatePushOp::create(rewriter, loc, negated);
        }
        auto [elseValues, elseLocal] =
            inlineRegion(op.getElseRegion(), ValueRange(thenValues).take_front(numQubits));
        if (!elseEmpty) {
            PredicatePopOp::create(rewriter, loc);
            ResultReleaseOp::create(rewriter, loc, negated);
        }

        SmallVector<Value> results(elseValues.begin(), elseValues.begin() + numQubits);
        for (size_t i = numQubits; i < thenValues.size(); i++) {
            results.push_back(ResultSelectOp::create(rewriter, loc, thenValues[i].getType(),
                                                     condition, thenValues[i], elseValues[i]));
            // Handles a region defined are released once the op has selected between them.
            if (thenLocal[i]) {
                ResultReleaseOp::create(rewriter, loc, thenValues[i]);
            }
            if (elseLocal[i]) {
                ResultReleaseOp::create(rewriter, loc, elseValues[i]);
            }
        }
        rewriter.replaceOp(op, results);
    }
}

void populateQIRConversionPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns,
                                   bool useArrayBackedRegisters) {
    patterns.add<RTBasedPattern<InitializeOp>>(typeConverter, patterns.getContext());
    patterns.add<RTBasedPattern<FinalizeOp>>(typeConverter, patterns.getContext());
    patterns.add<DeviceInitOpPattern>(typeConverter, patterns.getContext());
    patterns.add<DeviceReleaseOpPattern>(typeConverter, patterns.getContext());
    patterns.add<NumQubitsOpPattern>(typeConverter, patterns.getContext());
    patterns.add<AllocOpPattern>(typeConverter, patterns.getContext());
    patterns.add<AllocQubitOpPattern>(typeConverter, patterns.getContext());
    patterns.add<DeallocOpPattern>(typeConverter, patterns.getContext());
    patterns.add<DeallocQubitOpPattern>(typeConverter, patterns.getContext());
    patterns.add<ExtractOpPattern>(typeConverter, patterns.getContext());
    if (useArrayBackedRegisters) {
        patterns.add<InsertOpArrayBackedPattern>(typeConverter, patterns.getContext());
    } else {
        patterns.add<InsertOpDefaultPattern>(typeConverter, patterns.getContext());
    }
    patterns.add<QuantumOpPattern<CustomOp>, QuantumOpPattern<OperatorOp>>(typeConverter,
                                                                           patterns.getContext());
    patterns.add<MultiRZOpPattern>(typeConverter, patterns.getContext());
    patterns.add<PauliRotOpPattern>(typeConverter, patterns.getContext());
    patterns.add<PCPhaseOpPattern>(typeConverter, patterns.getContext());
    patterns.add<GlobalPhaseOpPattern>(typeConverter, patterns.getContext());
    patterns.add<QubitUnitaryOpPattern>(typeConverter, patterns.getContext());
    patterns.add<MeasurementOpPattern>(typeConverter, patterns.getContext());
    patterns.add<MeasureOpPattern>(typeConverter, patterns.getContext());
    patterns.add<DelegateOpPattern>(typeConverter, patterns.getContext());
    patterns.add<ResultOpPattern<ResultConstantOp>>(typeConverter, patterns.getContext());
    patterns.add<ResultOpPattern<ResultXorOp>>(typeConverter, patterns.getContext());
    patterns.add<ResultOpPattern<ResultNotOp>>(typeConverter, patterns.getContext());
    patterns.add<ResultOpPattern<ResultSelectOp>>(typeConverter, patterns.getContext());
    patterns.add<ResultOpPattern<ResultReleaseOp>>(typeConverter, patterns.getContext());
    patterns.add<PredicatePushOpPattern>(typeConverter, patterns.getContext());
    patterns.add<PredicatePopOpPattern>(typeConverter, patterns.getContext());
    patterns.add<ComputationalBasisOpPattern>(typeConverter, patterns.getContext());
    patterns.add<NamedObsOpPattern>(typeConverter, patterns.getContext());
    patterns.add<HermitianOpPattern>(typeConverter, patterns.getContext());
    patterns.add<TensorOpPattern>(typeConverter, patterns.getContext());
    patterns.add<HamiltonianOpPattern>(typeConverter, patterns.getContext());
    patterns.add<SampleOpPattern>(typeConverter, patterns.getContext());
    patterns.add<CountsOpPattern>(typeConverter, patterns.getContext());
    patterns.add<StatsBasedPattern<ExpvalOp>>(typeConverter, patterns.getContext());
    patterns.add<StatsBasedPattern<VarianceOp>>(typeConverter, patterns.getContext());
    patterns.add<StateBasedPattern<ProbsOp>>(typeConverter, patterns.getContext());
    patterns.add<StateBasedPattern<StateOp>>(typeConverter, patterns.getContext());
    patterns.add<SetStateOpPattern>(typeConverter, patterns.getContext());
    patterns.add<SetBasisStateOpPattern>(typeConverter, patterns.getContext());
}

} // namespace quantum
} // namespace catalyst
