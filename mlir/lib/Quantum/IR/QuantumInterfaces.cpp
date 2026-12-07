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

#include "Quantum/IR/QuantumInterfaces.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Support/LLVM.h"

using namespace mlir;
using namespace catalyst::quantum;

#include "Quantum/IR/QuantumInterfaces.cpp.inc"

//===----------------------------------------------------------------------===//
// Quantum interface definitions.
//===----------------------------------------------------------------------===//

namespace catalyst {
namespace quantum {

OpSignatureAttr defaultGetSignature(Operation *op) {
    auto decomposable = cast<DecomposableOp>(op);
    MLIRContext *context = op->getContext();

    // The work wires available to the controls are modifiers. An operation spells them as a wire
    // argument and a static argument, under names that cannot collide with its own arguments.
    OpModifiers modifiers;
    WireLens wireLens = decomposable.getWireLens();
    NamedAttrList staticData(decomposable.getStaticData());
    extractControlWorkWires(wireLens, staticData, modifiers);

    // Non-modifiable operations (e.g. measurements) never carry adjoint or controls.
    if (decomposable.isModifiable()) {
        modifiers.adjoint = op->hasAttr("adjoint");
        modifiers.numCtrls = cast<QuantumGate>(op).getCtrlQubitOperands().size();
    }

    return OpSignatureAttr::get(
        context, decomposable.getOperatorName(), decomposable.getDynamicShape(), wireLens,
        staticData.getDictionary(context), decomposable.getSignatureUID(), modifiers);
}

} // namespace quantum
} // namespace catalyst
