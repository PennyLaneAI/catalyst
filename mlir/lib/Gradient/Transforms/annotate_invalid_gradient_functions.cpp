// Copyright 2023 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "Gradient/Transforms/annotate_invalid_gradient_functions.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "Catalyst/IR/CatalystOps.h"
#include "Gradient/IR/GradientOps.h"
#include "Quantum/IR/QuantumInterfaces.h"
#include "Quantum/IR/QuantumOps.h"

using namespace mlir;
using namespace catalyst::gradient;

namespace {

bool isAnnotated(FunctionOpInterface op, const char *attr) {
    return (bool)(op->getAttrOfType<UnitAttr>(attr));
}

bool isInvalidGradientOp(Operation *o, ModuleOp mod) {
    if (isa<catalyst::quantum::MeasureOp, catalyst::CustomCallOp>(o) ||
        (isa<catalyst::quantum::MeasurementProcess>(o) &&
         !isa<catalyst::quantum::TerminalMeasurement>(o))) {
        return true;
    } else if (auto callbackCall = dyn_cast<catalyst::CallbackCallOp>(o)) {
        bool hasCustomDerivative = false;
        auto callee = callbackCall.getCalleeAttr();
        auto callback =
            SymbolTable::lookupNearestSymbolFrom<FunctionOpInterface>(callbackCall, callee);
        bool inactive = callback.getResultTypes().empty();
        if (inactive) {
            return false;
        }
        auto uses = *SymbolTable::getSymbolUses(callback, mod);
        for (SymbolTable::SymbolUse use : uses) {
            Operation *user = use.getUser();
            if (auto customGrad = dyn_cast<catalyst::gradient::CustomGradOp>(user)) {
                hasCustomDerivative |= customGrad.getCalleeAttr() == callee;
            }
            if (hasCustomDerivative) {
                break;
            }
        }
        if (!hasCustomDerivative) {
            return true;
        }
    }
    return false;
}

} // namespace

namespace catalyst {
namespace gradient {

#define GEN_PASS_DEF_ANNOTATEINVALIDGRADIENTFUNCTIONSPASS
#include "Gradient/Transforms/Passes.h.inc"

struct AnnotateInvalidGradientFunctionsPassVerified
    : public PassWrapper<AnnotateInvalidGradientFunctionsPassVerified, OperationPass<ModuleOp>> {
    void runOnOperation() final {
        ModuleOp mod = getOperation();
        SetVector<FunctionOpInterface> worklist;
        DenseMap<StringRef, SetVector<FunctionOpInterface>> map;
        SymbolTableCollection symbolTable;
        // One walk over the module: record caller -> callee edges in reverse (callee name to
        // calling functions) and seed the worklist with functions that contain an invalid op.
        mod.walk([&](Operation *o) {
            FunctionOpInterface parent = o->getParentOfType<FunctionOpInterface>();
            if (!parent) {
                return;
            }

            if (auto call = dyn_cast<CallOpInterface>(o)) {
                if (auto callee = dyn_cast_if_present<SymbolRefAttr>(call.getCallableForCallee())) {
                    map[callee.getLeafReference().getValue()].insert(parent);
                }
                // A callee whose body is unknown (an indirect call, or an external declaration
                // such as a runtime function) may contain invalid operations, so the caller is
                // conservatively treated as invalid. This matches how MLIR's CallGraph resolves
                // such calls to its unknown-callee node.
                auto callable = dyn_cast_or_null<CallableOpInterface>(
                    call.resolveCallableInTable(&symbolTable));
                if (!callable || !callable.getCallableRegion()) {
                    worklist.insert(parent);
                }
            }
            if (isInvalidGradientOp(o, mod)) {
                worklist.insert(parent);
            }
        });

        // Propagate the annotation from each annotated function to all of its callers.
        UnitAttr unit = UnitAttr::get(&getContext());
        while (!worklist.empty()) {
            FunctionOpInterface f = worklist.pop_back_val();
            f->setAttr(hasInvalidGradientOp, unit);

            auto it = map.find(f.getName());
            if (it != map.end()) {
                const SetVector<FunctionOpInterface> &callers = it->second;
                for (FunctionOpInterface caller : callers) {
                    if (!isAnnotated(caller, hasInvalidGradientOp)) {
                        worklist.insert(caller);
                    }
                }
            }
        }
    }
};

struct AnnotateInvalidGradientFunctionsPass
    : impl::AnnotateInvalidGradientFunctionsPassBase<AnnotateInvalidGradientFunctionsPass> {
    using AnnotateInvalidGradientFunctionsPassBase::AnnotateInvalidGradientFunctionsPassBase;

    void runOnOperation() final {
        MLIRContext *ctx = &getContext();
        auto pm = mlir::PassManager::on<mlir::ModuleOp>(ctx);
        pm.addPass(std::make_unique<AnnotateInvalidGradientFunctionsPassVerified>());
        pm.enableVerifier(true);
        if (failed(pm.run(getOperation()))) {
            signalPassFailure();
        }
    }
};

} // namespace gradient
} // namespace catalyst
