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

#ifndef QREF_OPS
#define QREF_OPS

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Dialect/Bufferization/IR/AllocationOpInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"

include "Quantum/IR/QuantumAttrDefs.td"
include "Quantum/IR/QuantumDialect.td"
include "Quantum/IR/QuantumTypes.td"
include "QRef/IR/QRefDialect.td"
include "QRef/IR/QRefInterfaces.td"
include "QRef/IR/QRefTypes.td"

//===----------------------------------------------------------------------===//
// QRef dialect operations.
//===----------------------------------------------------------------------===//

// -----

class Memory_Op<string mnemonic, list<Trait> traits = []> : QRef_Op<mnemonic, traits>;

def AllocOp : Memory_Op<"alloc", [DeclareOpInterfaceMethods<ResourceAllocQubitOpInterface>]> {
    let summary = "Allocate n qubits.";
    let description = [{
        This operation represents the allocation of some number of qubits.
    }];

    let arguments = (ins
        Optional<I64>:$nqubits,
        OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$nqubits_attr
    );

    let results = (outs
        QuregRefType:$qreg
    );

    let assemblyFormat = [{
        `(` ($nqubits^):($nqubits_attr)? `)` attr-dict `:` type(results)
    }];

    let hasCanonicalizeMethod = 1;
    let hasVerifier = 1;
}

def AllocQubitOp : Memory_Op<"alloc_qb", [DeclareOpInterfaceMethods<ResourceAllocQubitOpInterface>]> {
    let summary = "Allocate a single qubit.";
    let description = [{
        This operation represents the allocation of a single qubit.
    }];

    let results = (outs
        QubitRefType:$qubit
    );

    let assemblyFormat = [{
        attr-dict `:` type(results)
    }];

    let builders = [
        OpBuilder<(ins),[{
            AllocQubitOp::build($_builder, $_state,
            /*qubit=*/ $_builder.getType<QubitType>()
            );
        }]>,
    ];

    code extraBaseClassDeclaration = [{
        mlir::OpResult getOutQubit() {
            return getODSResults(0).front();
        }
    }];

    let extraClassDeclaration = extraBaseClassDeclaration;

    let hasCanonicalizeMethod = 1;
}

def DeallocQubitOp : Memory_Op<"dealloc_qb"> {
    let summary = "Deallocate a single qubit.";
    let description = [{
        This operation represents the deallocation of a single qubit.
    }];

    let arguments = (ins
        QubitRefType:$qubit
    );

    let assemblyFormat = [{
        $qubit attr-dict `:` type(operands)
    }];

    let hasCanonicalizeMethod = 1;
}

def DeallocOp : Memory_Op<"dealloc"> {
    let summary = "Deallocate a batch of qubits.";
    let description = [{
        This operation represents the allocation of some number of qubits.
    }];

    let arguments = (ins
        QuregRefType:$qreg
    );

    let assemblyFormat = [{
        $qreg attr-dict `:` type(operands)
    }];

    let hasCanonicalizeMethod = 1;
}

def GetOp : Memory_Op<"get", [NoMemoryEffect]> {
    let summary = "Produce a qubit reference SSA value from an allocation and an index.";
    let description = [{
        This operation produces a qubit reference SSA value from an allocation and an index.

        It is analogous to the quantum.extract operation in the value semantics quantum dialect, but
        with two crucial differences:
        1. In the value semantics dialect, an extracted qubit value represents an abstract data edge
        not a real value in memory; however here in the reference semantics dialect, a qubit value
        represents a concrete, classical qubit ID.
        2. Unlike the quantum.extract operation, the qubit values do not have to be inserted back
        into the register they come from, since the circuit topology is not represented via SSA
        dataflow.
    }];

    let arguments = (ins
        QuregRefType:$qreg,
        Optional<I64>:$idx,
        OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$idx_attr
    );

    let results = (outs
        QubitRefType:$qubit
    );

    let assemblyFormat = [{
        $qreg `[` ($idx^):($idx_attr)? `]` attr-dict `:` type(operands) `->` type(results)
    }];

    let hasFolder = 1;
}

def CastOp : Memory_Op<"cast", [Pure]> {
    let summary = "Cast a register reference between static and dynamic sizes.";
    let description = [{
        This operation converts a register reference to an equivalent type with a different
        static size information, e.g. from `!qref.reg<3>` to `!qref.reg<?>`. The result refers
        to the same register as the source. The source and result types must be compatible: their
        sizes are equal, or at least one of them is dynamic.

        Subroutines take registers of dynamic size, so call sites cast registers of static size
        to `!qref.reg<?>` before passing them. A sized register has no counterpart in value
        semantics, so the conversion to value semantics folds the casts away.

        Example:

        ```mlir
        %r = qref.alloc( 3) : !qref.reg<3>
        %dyn = qref.cast %r : !qref.reg<3> to !qref.reg<?>
        func.call @subroutine(%dyn) : (!qref.reg<?>) -> ()
        ```
    }];

    let arguments = (ins
        QuregRefType:$source
    );

    let results = (outs
        QuregRefType:$result
    );

    let assemblyFormat = [{
        $source attr-dict `:` qualified(type($source)) `to` qualified(type($result))
    }];

    let hasVerifier = 1;
    let hasFolder = 1;
}

// -----

class Gate_Op<string mnemonic, list<Trait> traits = []> :
        QRef_Op<mnemonic, traits # [QuantumOperation]> {

    code extraBaseClassDeclaration = [{
        std::vector<mlir::Value> getQubitOperands() {
            std::vector<mlir::Value> values;
            values.insert(values.end(), getQubits().begin(), getQubits().end());
            return values;
        }

        void setQubitOperands(mlir::ValueRange replacements) {
            mlir::MutableOperandRange qubits = getQubitsMutable();
            assert(qubits.size() == replacements.size() && "must provide values for all qubits");
            qubits.assign(replacements);
        }

        // Override: ResourceQuantumOpInterface
        llvm::StringRef getResourceName();

        uint64_t getResourceNumQubits() {
            return getQubitOperands().size();
        }

        uint64_t getResourceNumCtrlQubits() { return 0; }

        uint64_t getResourceNumParams() { return 0; }
    }];

    let extraClassDeclaration = extraBaseClassDeclaration;
}

class UnitaryGate_Op<string mnemonic, list<Trait> traits = []> :
        Gate_Op<mnemonic, traits # [QuantumGate, Unitary]> {

    code extraBaseClassDeclaration = [{
        std::vector<mlir::Value> getQubitOperands() {
            std::vector<mlir::Value> values;
            values.insert(values.end(), getQubits().begin(), getQubits().end());
            values.insert(values.end(), getCtrlQubits().begin(), getCtrlQubits().end());
            return values;
        }

        void setQubitOperands(mlir::ValueRange replacements) {
            mlir::MutableOperandRange qubits = getQubitsMutable();
            mlir::MutableOperandRange ctrls = getCtrlQubitsMutable();
            assert(qubits.size() + ctrls.size() == replacements.size() &&
                   "must provide values for all qubits (including controls)");

            qubits.assign(replacements.take_front(qubits.size()));
            ctrls.assign(replacements.take_back(ctrls.size()));
        }

        mlir::ValueRange getNonCtrlQubitOperands() {
            return getQubits();
        }

        void setNonCtrlQubitOperands(mlir::ValueRange replacements) {
            mlir::MutableOperandRange qubits = getQubitsMutable();
            assert(qubits.size() == replacements.size() &&
                   "must provide values for all non-ctrl qubit values");
            qubits.assign(replacements);
        }

        mlir::ValueRange getCtrlQubitOperands() {
            return getCtrlQubits();
        }

        void setCtrlQubitOperands(mlir::ValueRange replacements) {
            mlir::MutableOperandRange ctrlQubits = getCtrlQubitsMutable();
            assert(ctrlQubits.size() == replacements.size() &&
                   "must provide values for all ctrl qubit values");
            ctrlQubits.assign(replacements);
        }

        mlir::ValueRange getCtrlValueOperands() {
            return getCtrlValues();
        }

        void setCtrlValueOperands(mlir::ValueRange replacements) {
            mlir::MutableOperandRange ctrlValues = getCtrlValuesMutable();
            assert(ctrlValues.size() == replacements.size() &&
                   "must provide values for all control values");
            ctrlValues.assign(replacements);
        }

        bool getAdjointFlag() {
            return getAdjoint();
        }

        void setAdjointFlag(bool adjoint) {
            if (adjoint) {
               (*this)->setAttr("adjoint", mlir::UnitAttr::get(this->getContext()));
            } else {
               (*this)->removeAttr("adjoint");
            }
        }

        // Override: ResourceQuantumOpInterface
        llvm::StringRef getResourceName();

        uint64_t getResourceNumQubits() {
            return getQubits().size();
        }

        uint64_t getResourceNumCtrlQubits() {
            return getCtrlQubits().size();
        }

        uint64_t getResourceNumParams() {
            if (auto gate = mlir::dyn_cast<qref::ParametrizedGate>(getOperation())){
                return gate.getAllParams().size();
            }
            return 0;
        }

        bool getResourceAdjointFlag() {
            return getAdjointFlag();
        }

        // A gate is counted under the specialization it has for decomposition.
        ::catalyst::quantum::OpSpecializationAttr getResourceSpecialization() {
            return getSpecialization();
        }
    }];

    let extraClassDeclaration = extraBaseClassDeclaration;
}

def SetStateOp : Gate_Op<"set_state"> {
    let summary = "Set state to a complex vector.";
    let description = [{
        This operation is useful for simulators implementing state preparation.
        Instead of decomposing state preparation into multiple operations, this
        operation shortcuts all of that into a single operation.

        .. note::
            This op is not bufferizable at the moment, and must take in the state as a tensor
            instead of a memref. To execute reference semantics quantum dialect, please convert
            to the value semantics quantum dialect, where ops are bufferizable and lowerable to
            LLVM IR.
    }];

    let arguments = (ins
        1DTensorOf<[Complex<F64>]>:$in_state,
        Variadic<QubitRefType>:$qubits
    );

    let assemblyFormat = [{
        `(` $in_state `)` $qubits attr-dict `:` type(operands)
    }];
}


def SetBasisStateOp : Gate_Op<"set_basis_state"> {
    let summary = "Set basis state.";
    let description = [{
        This operation is useful for simulators implementing set basis state.
        Instead of decomposing basis state into multiple operations, this
        operation shortcuts all of that into a single operation.
        This signature matches the one in pennylane-lightning which expects
        only a single integer as opposed to a binary digit.

        .. note::
            This op is not bufferizable at the moment, and must take in the basis state as a tensor
            instead of a memref. To execute reference semantics quantum dialect, please convert
            to the value semantics quantum dialect, where ops are bufferizable and lowerable to
            LLVM IR.
    }];

    let arguments = (ins
        1DTensorOf<[I1]>:$basis_state,
        Variadic<QubitRefType>:$qubits
    );

    let assemblyFormat = [{
        `(` $basis_state`)` $qubits attr-dict `:` type(operands)
    }];
}


def CustomOp : UnitaryGate_Op<"custom", [ParametrizedGate, AttrSizedOperandSegments,
                                         DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "A generic quantum gate on n qubits with m floating point parameters.";
    let description = [{
        This operation represents a generic quantum gate on an arbitrary number of qubits, with
        an arbitrary number of floating point parameters.
    }];

    let arguments = (ins
        Variadic<F64>:$params,
        Variadic<QubitRefType>:$qubits,
        StrAttr:$gate_name,
        UnitAttr:$adjoint,
        Variadic<QubitRefType>:$ctrl_qubits,
        Variadic<I1>:$ctrl_values
    );

    let assemblyFormat = [{
        $gate_name `(` $params `)` $qubits (`adj` $adjoint^)? attr-dict
        ( `ctrls` `(` $ctrl_qubits^ `)` )?
        ( `ctrlvals` `(` $ctrl_values^ `)` )?
        `:` type($qubits) (`ctrls` type($ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getParams();
        }
    }];

    let hasVerifier = 1;
}

def OperatorOp : UnitaryGate_Op<"operator", [ParametrizedGate, AttrSizedOperandSegments,
                                             DeclareOpInterfaceMethods<DecomposableOp,
                                                ["getSpecializationUID"]>]> {
    let summary = "A generalized quantum operation with arbitrary input signature.";
    let description = [{
        The `qref.operator` is a generic representation for arbitrary quantum operations
        that cannot be expressed by the simpler `qref.custom` op and don't have a dedicated
        operation.
        Its purpose is to represent high-level operations from frontend languages such as
        PennyLane — in particular templates and operators parametrized by Python (or
        frontend-language) data. The signature allows for an arbitrary number of dynamic data
        arguments (of arbitrary MLIR type), as well as limited static data (e.g. Pauli-word
        strings). Frontend-level data arguments are compressed into a unique identifier, since
        in general they may not be lowerable to MLIR.

        The operation has two mutually exclusive representations:

        * **Qubit mode** (`qubits`):
          Use this when the operator acts on a statically known set of wires. Qubits are
          threaded through the op explicitly and can carry per-control values through
          `ctrl_qubits` / `ctrl_values`.

        * **Register mode** (`qreg` / `qreg` + index arrays):
          Use this when the operator acts on a dynamic number of wires. The operation receives
          one register and one or more index arrays selecting which qubits in that register
          are targeted. Controls are expressed with matching control index/value arrays.

        Besides one of the above, the operator can hold the following information:

        * `op_name` — canonical operator name
        * Operator inputs in one of several forms:
          * `params` — dynamic operator inputs
          * `static_data` — static inputs available to compiler passes
          * `UID` — non-lowerable static inputs compressed into a unique ID; It can be used for
                    equivalence checking but not much else. The decomposition rule functions
                    (if provided) will reference the UID they were generated with.
          * `forward_args` — dynamic inputs of operators that were themselves input to this
                             operator; Can only be present if `UID` is also present. Usually
                             just forwarded to decomposition functions after the params list.
        * Optional frontend-level metadata:
          * `param_map` — maps frontend argument names to the lowered `params` operand positions
          * `qubit_map` — maps frontend argument names to lowered qubit/index-array positions.
            Entries may share positions when composite arguments use the same qubits; each
            entry retains its argument's wire order and number of wire occurrences.

        Examples:

        A complex operator with one compilable static argument and an `adjoint`
        modifier acting on a single qubit:

        ```mlir
        qref.operator "MyOp"(%theta: f64) adj qubits(%q)
            static_data = {pauli_word = "XYZ", greedy = true}
        ```

        An operator with two qubit-mode controls:

        ```mlir
        qref.operator "MyOp"() qubits(%q)
            ctrls(%cq0, %cq1) ctrl_vals(%cv0, %cv1)
        ```

        An operator acting on a dynamic number of qubits, expressed in register mode,
        with explicit name-to-position maps for its parameters and wire arguments:

        ```mlir
        qref.operator "MyOp"(%state: tensor<?xcomplex<f64>>)
            quregs(%qreg) indices(%w0: tensor<?xi64>, %w1: tensor<1xi64>)
            param_map = {state_vector = [0]}
            qubit_map = {wires = [0], precision_wire = [1]}
        ```

        An operator carrying frontend-level data (summarized by `UID`), together with
        extra dynamic data forwarded into those rules via `forward(...)`:

        ```mlir
        qref.operator "MyOp"(%state: tensor<8xcomplex<f64>>) qubits(%q0, %q1, %q2)
            UID(324958) forward(%phi: f64, %delta: f64)
        ```
    }];

    let arguments = (ins
        StrAttr:$op_name,
        Variadic<AnyType>:$params,
        Variadic<AnyType>:$forward_args,

        // traditional qubit specification
        Variadic<QubitRefType>:$qubits,
        Variadic<QubitRefType>:$ctrl_qubits,
        Variadic<I1>:$ctrl_values,

        // alternative spec for acting on a dynamic number of qubits
        Optional<QuregRefType>:$qreg,
        Variadic<1DTensorOf<[I64]>>:$arr_qubit_indices,
        Optional<1DTensorOf<[I64]>>:$arr_ctrl_indices,
        Optional<1DTensorOf<[I1]>>:$arr_ctrl_values,

        // additional functionality provided by quantum.operator, being last allows the builder
        // to use default values in the signature, so that these args are truly optional
        UnitAttr:$adjoint,
        OptionalAttr<I64Attr>:$UID,
        DefaultValuedOptionalAttr<DictionaryAttr, "{}">:$static_data,
        DefaultValuedOptionalAttr<I64ArrayDictAttr, "{}">:$param_map,
        DefaultValuedOptionalAttr<I64ArrayDictAttr, "{}">:$qubit_map
    );

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        bool requiresNonOverlappingNonCtrlQubitOperands();

        mlir::ValueRange getAllParams() {
            // the ODS operands must be next to each other
            auto [start, lenParams] = getODSOperandIndexAndLength(/*params=*/0);
            auto [_, lenForwardArgs] = getODSOperandIndexAndLength(/*forward_args=*/1);
            return getOperands().slice(start, lenParams + lenForwardArgs);
        }
    }];

    let hasVerifier = 1;
    let hasCustomAssemblyFormat = 1;

    let builders = [
        // qubit mode
        OpBuilder<(ins
            "llvm::StringRef":$op_name,
            "mlir::ValueRange":$params,
            "mlir::ValueRange":$qubits,
            CArg<"mlir::ValueRange", "{}">:$ctrl_qubits,
            CArg<"mlir::ValueRange", "{}">:$ctrl_values,
            CArg<"mlir::ValueRange", "{}">:$forward_args,
            CArg<"bool", "false">:$adjoint,
            CArg<"std::optional<int64_t>", "std::nullopt">:$UID,
            CArg<"mlir::DictionaryAttr", "nullptr">:$static_data,
            CArg<"mlir::DictionaryAttr", "nullptr">:$param_map,
            CArg<"mlir::DictionaryAttr", "nullptr">:$qubit_map
        )>,
        // qureg mode
        OpBuilder<(ins
            "llvm::StringRef":$op_name,
            "mlir::ValueRange":$params,
            "mlir::Value":$qreg,
            "mlir::ValueRange":$arr_qubit_indices,
            CArg<"mlir::Value", "mlir::Value()">:$arr_ctrl_indices,
            CArg<"mlir::Value", "mlir::Value()">:$arr_ctrl_values,
            CArg<"mlir::ValueRange", "{}">:$forward_args,
            CArg<"bool", "false">:$adjoint,
            CArg<"std::optional<int64_t>", "std::nullopt">:$UID,
            CArg<"mlir::DictionaryAttr", "nullptr">:$static_data,
            CArg<"mlir::DictionaryAttr", "nullptr">:$param_map,
            CArg<"mlir::DictionaryAttr", "nullptr">:$qubit_map
        )>
    ];
}

def PauliRotOp : UnitaryGate_Op<"paulirot", [ParametrizedGate, AttrSizedOperandSegments,
                                             DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "Apply a Pauli Product Rotation";
    let description = [{
        The `qref.paulirot` operation applies a rotation around a Pauli product
        operator to the state-vector.
        The arguments are the rotation angle `angle`, a string representing the
        Pauli product operator, and a set of qubits the operation acts on.
    }];

    let arguments = (ins
        F64:$angle,
        PauliWord:$pauli_product,
        Variadic<QubitRefType>:$qubits,
        UnitAttr:$adjoint,
        Variadic<QubitRefType>:$ctrl_qubits,
        Variadic<I1>:$ctrl_values
    );

    let assemblyFormat = [{
        $pauli_product `(` $angle `)` $qubits (`adj` $adjoint^)? attr-dict
        ( `ctrls` `(` $ctrl_qubits^ `)` )?
        ( `ctrlvals` `(` $ctrl_values^ `)` )?
        `:` type($qubits) (`ctrls` type($ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getODSOperands(0);  // `angle` is the 0th operand
        }

        std::string getPauliWord() {
            std::string pauliWord;

            for (mlir::Attribute pauliChar : getPauliProduct()) {
                pauliWord += cast<mlir::StringAttr>(pauliChar).getValue();
            }
            return pauliWord;
        }
    }];

    let hasVerifier = 1;
}

def GlobalPhaseOp : UnitaryGate_Op<"gphase", [ParametrizedGate, AttrSizedOperandSegments,
                                              DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "Global Phase.";

    let description = [{
        Applies global phase to the current system.
    }];

    let arguments = (ins
        F64:$angle,
        UnitAttr:$adjoint,
        Variadic<QubitRefType>:$ctrl_qubits,
        Variadic<I1>:$ctrl_values
    );

    let assemblyFormat = [{
        `(` $angle `)` (`adj` $adjoint^)? attr-dict
        ( `ctrls` `(` $ctrl_qubits^ `)` )?
        ( `ctrlvals` `(` $ctrl_values^ `)` )?
        ( `:` `ctrls` type($ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getODSOperands(0);  // `params` is the 0-th operand
        }

        // Simulate missing operands and results for the default impl of the quantum gate interface.
        mlir::OperandRange getQubits() {
            return {getOperands().begin(), getOperands().begin()};
        }
        mlir::MutableOperandRange getQubitsMutable() {
            return mlir::MutableOperandRange(getOperation(), 0, 0);
        }
    }];
}

def MultiRZOp : UnitaryGate_Op<"multirz", [ParametrizedGate, AttrSizedOperandSegments,
                                           DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "Apply an arbitrary multi Z rotation";
    let description = [{
        The `qref.multirz` operation applies an arbitrary multi Z rotation to the state-vector.
        The arguments are the rotation angle `theta` and a set of qubits the operation acts on.

        .. note::
            This operation is one of the few quantum operations that is not applied via
            ``qref.custom``. The reason for this is that its quantum dialect counterpart
            needs to be handled in a special way during the lowering due to its C function being
            variadic on the number of qubits.
    }];

    let arguments = (ins
        F64:$theta,
        Variadic<QubitRefType>:$qubits,
        UnitAttr:$adjoint,
        Variadic<QubitRefType>:$ctrl_qubits,
        Variadic<I1>:$ctrl_values
    );

    let assemblyFormat = [{
        `(` $theta `)` $qubits (`adj` $adjoint^)? attr-dict
        ( `ctrls` `(` $ctrl_qubits^ `)` )?
        ( `ctrlvals` `(` $ctrl_values^ `)` )?
        `:` type($qubits) (`ctrls` type($ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getODSOperands(0);  // `theta` is the 0-th operand
        }
    }];

}

def PCPhaseOp : UnitaryGate_Op<"pcphase", [ParametrizedGate, AttrSizedOperandSegments,
                                           DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "Apply a projector-controlled phase gate";
    let description = [{
        This gate is built from simpler gates like `PhaseShift` and `PauliX` and acts on a group
        of qubits and takes a rotation angle.
        It also takes another number, an integer called `dim`, which defines a specific part
        of the quantum state. The gate then applies a positive phase shift to a portion of the
        state defined by `dim`. At the same time, it applies a negative phase shift to the rest
        of the state.

        .. note::
            This operation is one of the few quantum operations that is not applied via
            ``qref.custom``. The reason for this is that its quantum dialect counterpart needs
            to be handled in a special way during the lowering due to its C function being variadic
            on the number of qubits.

    }];

    let arguments = (ins
        F64:$theta,
        I64Attr:$dim,
        Variadic<QubitRefType>:$qubits,
        UnitAttr:$adjoint,
        Variadic<QubitRefType>:$ctrl_qubits,
        Variadic<I1>:$ctrl_values
    );

    let assemblyFormat = [{
        `(` $theta `,` `dim` `:` $dim `)` $qubits (`adj` $adjoint^)? attr-dict
        ( `ctrls` `(` $ctrl_qubits^ `)` )?
        ( `ctrlvals` `(` $ctrl_values^ `)` )?
        `:` type($qubits) (`ctrls` type($ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getODSOperands(0);  // `theta` is the 0-th operand
        }
    }];

}

def QubitUnitaryOp : UnitaryGate_Op<"unitary", [ParametrizedGate, AttrSizedOperandSegments,
                                                DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "Apply an arbitrary fixed unitary matrix";
    let description = [{
        The `qref.unitary` operation applies an arbitrary fixed unitary matrix to the
        state-vector. The arguments are a set of qubits and a 2-dim matrix of complex numbers
        that represents a Unitary matrix of size 2^(number of qubits) * 2^(number of qubits).

        .. note::
            This op is not bufferizable at the moment, and must take in the matrix as a tensor
            instead of a memref. To execute reference semantics quantum dialect, please convert
            to the value semantics quantum dialect, where ops are bufferizable and lowerable to
            LLVM IR.
    }];

    let arguments = (ins
        2DTensorOf<[Complex<F64>]>:$matrix,
        Variadic<QubitRefType>:$qubits,
        UnitAttr:$adjoint,
        Variadic<QubitRefType>:$ctrl_qubits,
        Variadic<I1>:$ctrl_values
    );

    let assemblyFormat = [{
        `(` $matrix `:` type($matrix) `)` $qubits (`adj` $adjoint^)? attr-dict
        ( `ctrls` `(` $ctrl_qubits^ `)` )?
        ( `ctrlvals` `(` $ctrl_values^ `)` )?
        `:` type($qubits) (`ctrls` type($ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getODSOperands(0);  // `matrix` is the first operand
        }
    }];

    let hasVerifier = 1;
}

// -----

class Region_Op<string mnemonic, list<Trait> traits = []> :
        QRef_Op<mnemonic, traits # []>;

def AdjointOp : Region_Op<"adjoint", [NoTerminator]> {
    let summary = "Calculate the adjoint of the enclosed operations";

    let regions = (region SizedRegion<1>:$region);

    let assemblyFormat = [{
        attr-dict-with-keyword $region
    }];

    let hasVerifier = 1;
}

def CtrlOp : Region_Op<"ctrl", [NoTerminator, AttrSizedOperandSegments]> {
    let summary = "Apply the enclosed operations controlled on the given control qubits.";
    let description = [{
        The `qref.ctrl` operation applies the quantum operations in its single-block region
        conditioned on a set of control qubits. Each `ctrl_values` entry selects whether the
        matching control qubit activates on the |1> (true) or |0> (false) state.

        Work qubits are optional operands available to controlled operators produced when the
        region is lowered. They are not controls and do not enter the region body.

        Measurements inside a `qref.ctrl` region are rejected.
    }];

    let regions = (region SizedRegion<1>:$region);

    let arguments = (ins
        Variadic<QubitRefType>:$ctrl_qubits,
        Variadic<I1>:$ctrl_values,
        Variadic<QubitRefType>:$work_qubits,
        DefaultValuedAttr<StrAttr, "::catalyst::CTRL_WORK_WIRE_TYPE_BORROWED">:$work_wire_type
    );

    let assemblyFormat = [{
        `(` $ctrl_qubits `)` `ctrlvals` `(` $ctrl_values `)`
        (`work_wires` `(` $work_qubits^ `)`)?
        attr-dict-with-keyword $region
    }];

    let hasVerifier = 1;
}

// -----

// Observable ops are not meaningful on their own: their purpose is to be sent into a measurement
// Hence they are Pure, i.e. removable if no users

class Observable_Op<string mnemonic, list<Trait> traits = []> :
        QRef_Op<mnemonic, traits # [Pure, Observable]>;

def ComputationalBasisOp : Observable_Op<"compbasis", [AttrSizedOperandSegments]> {
    let summary = "Define a pseudo-observable of the computational basis for use in measurements";
    let description = [{
        The `qref.compbasis` operation defines a quantum observable to be used by other
        operations such as measurement processes. The specific observable defined here is a
        "pseudo" observable to represent measurements in the computational basis.
        The only arguments are either the list of qubit references to measure, or the quantum
        register reference to measure. When the argument is a register, the measurement occurs
        on all qubits in the register.

        Example:

        ```mlir
        func.func @foo(%q0: !qref.bit, %q1: !qref.bit, %r: !qref.reg<5>)
        {
            %obs_q = qref.compbasis qubits %q0, %q1 : !quantum.obs
            %obs_r = qref.compbasis (qreg %r : !qref.reg<5>) : !quantum.obs
            func.return
        }
        ```
    }];

    let arguments = (ins
        Variadic<QubitRefType>:$qubits,
        Optional<QuregRefType>:$qreg
    );

    let results = (outs
        ObservableType:$obs
    );

    let assemblyFormat = [{
        (`qubits` $qubits^)? (`(` `qreg` $qreg `:` type($qreg)^ `)`)? attr-dict `:` type(results)
    }];

    let hasVerifier = 1;
}

def NamedObsOp : Observable_Op<"namedobs"> {
    let summary = "Define a Named observable for use in measurements";
    let description = [{
        The `qref.namedobs` operation defines a quantum observable to be used by measurement
        processes. The specific observable defined here represents one of 5 named observables
        {Identity, PauliX, PauliY, PauliZ, Hadamard} on a qubit. The arguments are a qubit to
        measure as well as an encoding operator for the qubit as an integer between 0-4.
    }];

    let arguments = (ins
        QubitRefType:$qubit,
        NamedObservableAttr:$type
    );

    let results = (outs
        ObservableType:$obs
    );

    let assemblyFormat = [{
        $qubit `[` $type `]` attr-dict  `:` type(results)
    }];
}

def HermitianOp : Observable_Op<"hermitian"> {
    let summary = "Define a Hermitian observable for use in measurements";
    let description = [{
        The `qref.hermitian` operation defines a quantum observable to be used by measurement
        processes. The specific observable defined here represents the Hermitian observable on a
        set of qubits. The arguments are a set of qubits to measure as well as a row-major flatten
        matrix of complex numbers that represents a Hermitian matrix that must be of size
        2^(number of qubits) * 2^(number of qubits).

        .. note::
            This op is not bufferizable at the moment, and must take in the Hermitian matrix as a
            tensor instead of a memref. To execute reference semantics quantum dialect, please
            convert to the value semantics quantum dialect, where ops are bufferizable and lowerable
            to LLVM IR.
    }];

    let arguments = (ins
        2DTensorOf<[Complex<F64>]>:$matrix,
        Variadic<QubitRefType>:$qubits
    );

    let results = (outs ObservableType:$obs);

    let assemblyFormat = [{
        `(` $matrix `:` type($matrix) `)` $qubits attr-dict `:` type(results)
    }];

    let hasVerifier = 1;
}

// -----

def MeasurementOp : QRef_Op<"measurement", [
        MeasurementProcess, AttrSizedOperandSegments,
        DeclareOpInterfaceMethods<DecomposableOp>,
        DeclareOpInterfaceMethods<ResourceQuantumOpInterface, ["getResourceSpecialization"]>]> {
    let summary = "A generic mid-circuit measurement with classical results.";
    let description = [{
        Represents a named measurement with arbitrary classical parameters and
        compilable static inputs in `static_data`. Parameters and classical
        results may have any non-quantum type, and either list may be empty.

        Like `qref.operator`, this operation supports explicit qubit references
        or a register reference with index tensors selecting the measured wires.
        These modes cannot be mixed, and at least one target qubit or index
        array is required. The quantum references are updated in place; only
        classical results are returned, with caller-specified types always
        written in parentheses. The operation has measurement effects even when
        its results are unused.

        Optional frontend-level metadata:
          * `param_map` — maps frontend argument names to the lowered `params` operand positions
          * `qubit_map` — maps frontend argument names to lowered qubit/index-array positions

        ```mlir
        %m = qref.measurement "MeasureInBasis"(%angle: f64)
            qubits(%q) static_data = {plane = "XY"}
            param_map = {angle = [0]} qubit_map = {wires = [0]} : (i1)

        %bits = qref.measurement "MeasureMany"()
            quregs(%reg: !qref.reg<?>) indices(%wires: tensor<?xi64>)
            : (tensor<?xi1>)

        // Note: PPM example shown below is the 1:1 lowering to the corresponding example in PPMeasurementOp.
        %result = qref.measurement "PauliMeasure"()
            qubits(%q0, %q1, %q2)
            static_data = {pauli_word = "XIZ"} : (i1)
        ```

        An empty classical result list is written `: ()` when targets are
        present. Measurement names and static data are interpreted by
        downstream lowering passes. This operation implements
        `quantum::MeasurementProcess`; terminal result extraction uses the
        observable-based `quantum::TerminalMeasurement` interface.
    }];

    let arguments = (ins
        StrAttr:$op_name,
        Variadic<AnyType>:$params,
        Variadic<QubitRefType>:$qubits,
        Optional<QuregRefType>:$qreg,
        Variadic<1DTensorOf<[I64]>>:$arr_qubit_indices,
        DefaultValuedOptionalAttr<DictionaryAttr, "{}">:$static_data,
        DefaultValuedOptionalAttr<I64ArrayDictAttr, "{}">:$param_map,
        DefaultValuedOptionalAttr<I64ArrayDictAttr, "{}">:$qubit_map
    );

    let results = (outs Variadic<AnyType>:$mres);

    let builders = [
        OpBuilder<(ins
            "mlir::TypeRange":$mres,
            "llvm::StringRef":$op_name,
            "mlir::ValueRange":$params,
            "mlir::ValueRange":$qubits,
            CArg<"mlir::DictionaryAttr", "nullptr">:$static_data,
            CArg<"mlir::DictionaryAttr", "nullptr">:$param_map,
            CArg<"mlir::DictionaryAttr", "nullptr">:$qubit_map
        )>,
        OpBuilder<(ins
            "mlir::TypeRange":$mres,
            "llvm::StringRef":$op_name,
            "mlir::ValueRange":$params,
            "mlir::Value":$qreg,
            "mlir::ValueRange":$arr_qubit_indices,
            CArg<"mlir::DictionaryAttr", "nullptr">:$static_data,
            CArg<"mlir::DictionaryAttr", "nullptr">:$param_map,
            CArg<"mlir::DictionaryAttr", "nullptr">:$qubit_map
        )>
    ];

    let hasVerifier = 1;
    let hasCustomAssemblyFormat = 1;
}

def MeasureOp : QRef_Op<"measure", [DeclareOpInterfaceMethods<ResourceQuantumOpInterface>]> {
    let summary = "A single-qubit projective measurement in the computational basis.";
    let description = [{
        This operation represents a single-qubit computational basis measurement.
        Note that in PennyLane, measurements are performed in the 0/1 convention, instead of the
        1/-1 convention.
    }];

    let arguments = (ins
        QubitRefType:$in_qubit,
        OptionalAttr<ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<1>]>>:$postselect
    );

    let results = (outs
        I1:$mres
    );

    let assemblyFormat = [{
        $in_qubit (`postselect` $postselect^)? attr-dict `:` type(results)
    }];
}

#endif // QREF_OPS
