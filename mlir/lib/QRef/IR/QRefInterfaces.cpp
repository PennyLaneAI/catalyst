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

#include "QRef/IR/QRefInterfaces.h"

#include "llvm/ADT/STLExtras.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Support/LLVM.h"

#include "StringConstants.h"

using namespace mlir;
using namespace catalyst::qref;

#include "QRef/IR/QRefInterfaces.cpp.inc"

//===----------------------------------------------------------------------===//
// QRef interface definitions.
//===----------------------------------------------------------------------===//

namespace catalyst {
namespace qref {

quantum::OpSpecializationAttr defaultGetSpecialization(Operation *op) {
    auto decomposable = cast<DecomposableOp>(op);
    MLIRContext *context = op->getContext();

    // The work wires available to the controls are modifiers. An operation spells them as a wire
    // argument and a static argument, under names that cannot collide with its own arguments.
    quantum::OpModifiers modifiers;
    WireLens wireLens = decomposable.getWireLens();
    NamedAttrList staticData(decomposable.getStaticData());
    for (const auto &[name, length] : wireLens) {
        if (name == catalyst::CTRL_WORK_WIRES) {
            modifiers.numWorkWires = length;
        }
    }
    llvm::erase_if(wireLens,
                   [](const auto &entry) { return entry.first == catalyst::CTRL_WORK_WIRES; });
    Attribute workWireType = staticData.erase(catalyst::CTRL_WORK_WIRE_TYPE);
    if (modifiers.numWorkWires > 0) {
        auto type = dyn_cast_or_null<StringAttr>(workWireType);
        modifiers.borrowedWorkWires =
            !type || type.getValue() != catalyst::CTRL_WORK_WIRE_TYPE_ZEROED;
    }

    // Non-modifiable operations (e.g. measurements) never carry adjoint or controls.
    if (decomposable.isModifiable()) {
        modifiers.adjoint = op->hasAttr("adjoint");
        modifiers.numCtrls = cast<QuantumGate>(op).getCtrlQubitOperands().size();
    }

    return quantum::OpSpecializationAttr::get(
        context, decomposable.getOperatorName(), decomposable.getDynamicShape(), wireLens,
        staticData.getDictionary(context), decomposable.getSpecializationUID(), modifiers);
}

} // namespace qref
} // namespace catalyst
