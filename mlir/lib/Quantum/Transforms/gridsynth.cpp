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

#define DEBUG_TYPE "gridsynth"

#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "Catalyst/IR/CatalystDialect.h"
#include "PBC/IR/PBCDialect.h"
#include "PBC/IR/PBCOps.h"
#include "QRef/IR/QRefDialect.h"
#include "QRef/Transforms/Passes.h"
#include "Quantum/IR/QuantumOps.h"
#include "Quantum/Transforms/Passes.h"
#include "Quantum/Transforms/Patterns.h"

using namespace llvm;
using namespace mlir;

namespace catalyst {
namespace quantum {

#define GEN_PASS_DEF_GRIDSYNTHPASS
#include "Quantum/Transforms/Passes.h.inc"

struct GridsynthPass : impl::GridsynthPassBase<GridsynthPass> {
    using GridsynthPassBase::GridsynthPassBase;

    void runOnOperation() final {
        LLVM_DEBUG(llvm::dbgs() << "Running GridsynthPass\n");
        mlir::Operation *module = getOperation();
        mlir::MLIRContext *context = &getContext();
        RewritePatternSet patterns(context);

        WalkResult controlledRotation = module->walk([](CustomOp op) {
            StringRef gateName = op.getGateName();
            if ((gateName == "RZ" || gateName == "PhaseShift") && !op.getInCtrlQubits().empty()) {
                op.emitError("Unsupported controlled gate for gridsynth. Only single-qubit RZ and "
                             "PhaseShift gates can be discretized.");
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        });
        if (controlledRotation.wasInterrupted()) {
            return signalPassFailure();
        }

        // The catalytic methods support epsilon down to 1e-12 and use mixed fallback synthesis
        // below.
        GridsynthMethod synthesis = method;
        if (isCatalyticGridsynthMethod(synthesis)) {
            if (epsilon >= 1e-12) {
                return runCatalytic();
            }
            synthesis = GridsynthMethod::MixedFallback;
        }

        populateGridsynthPatterns(patterns, epsilon, pprBasis, synthesis);

        if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
            signalPassFailure();
        }
    }

    /**
     * The catalysts of a qnode are shared by all its rotations, including those in subroutines.
     * The module is converted to reference semantics, where a catalyst is a single value that can
     * be passed around, and back to value semantics, which threads the catalysts through control
     * flow and calls. Each catalyst is prepared with one rotation, which uses mixed fallback
     * synthesis: its error enters once, like the error of one rotation, since the catalytic
     * rotations never mix a catalyst with its orthogonal state.
     */
    void runCatalytic() {
        auto module = dyn_cast<ModuleOp>(getOperation());
        if (!module) {
            getOperation()->emitError("Catalytic gridsynth methods must run on a module.");
            return signalPassFailure();
        }

        // Arbitrary-angle Z PPRs are RZ rotations, which have a reference-semantics form:
        // PPR(theta, Z) = exp(-i theta Z) = RZ(2 theta).
        IRRewriter rewriter(&getContext());
        module.walk([&](pbc::PPRotationArbitraryOp op) {
            if (op.getPauliProduct() != rewriter.getStrArrayAttr({"Z"}) || op.getCondition()) {
                return;
            }
            rewriter.setInsertionPoint(op);
            mlir::Value two =
                arith::ConstantOp::create(rewriter, op.getLoc(), rewriter.getF64FloatAttr(2.0));
            mlir::Value angle =
                arith::MulFOp::create(rewriter, op.getLoc(), op.getArbitraryAngle(), two);
            auto rz = CustomOp::create(rewriter, op.getLoc(),
                                       /*out_qubits=*/op.getOutQubits().getTypes(),
                                       /*out_ctrl_qubits=*/TypeRange{},
                                       /*params=*/ValueRange{angle},
                                       /*in_qubits=*/op.getInQubits(),
                                       /*gate_name=*/"RZ",
                                       /*adjoint=*/false,
                                       /*in_ctrl_qubits=*/ValueRange{},
                                       /*in_ctrl_values=*/ValueRange{});
            rewriter.replaceOp(op, rz.getOutQubits());
        });

        bool hasRotation = false;
        module.walk([&](CustomOp op) {
            if (op.getGateName() == "RZ" || op.getGateName() == "PhaseShift") {
                hasRotation = true;
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        });
        if (!hasRotation) {
            return;
        }

        // Lowering the modifier regions turns rotations in adjoint regions into adjoint rotations.
        OpPassManager toReference(module->getName().getStringRef());
        toReference.addPass(createModifiersLoweringPass());
        toReference.addPass(createReferenceSemanticsConversionPass());
        if (failed(runPipeline(toReference, module))) {
            return signalPassFailure();
        }

        if (failed(applyCatalyticGridsynth(module, epsilon, pprBasis, method))) {
            return signalPassFailure();
        }

        OpPassManager toValue(module->getName().getStringRef());
        toValue.addPass(qref::createValueSemanticsConversionPass());
        if (failed(runPipeline(toValue, module))) {
            return signalPassFailure();
        }

        // The only rotations left prepare the catalysts.
        RewritePatternSet patterns(&getContext());
        populateGridsynthPatterns(patterns, epsilon, pprBasis, GridsynthMethod::MixedFallback);
        if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
            signalPassFailure();
        }
    }
};

} // namespace quantum
} // namespace catalyst
