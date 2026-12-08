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

#ifndef QUANTUM_OPS
#define QUANTUM_OPS

include "mlir/IR/OpBase.td"
include "mlir/Dialect/Bufferization/IR/AllocationOpInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"

include "Quantum/IR/QuantumAttrDefs.td"
include "Quantum/IR/QuantumDialect.td"
include "Quantum/IR/QuantumInterfaces.td"
include "Quantum/IR/QuantumTypes.td"

//===----------------------------------------------------------------------===//
// Quantum dialect operations.
//===----------------------------------------------------------------------===//

class Quantum_Op<string mnemonic, list<Trait> traits = []> : Op<QuantumDialect, mnemonic, traits>;

def InitializeOp : Quantum_Op<"init"> {
    let summary = "Initialize the quantum runtime.";

    let description = [{
        The execution of this operation corresponds to the execution of Catalyst's runtime function
        ``__catalyst__rt__initialize`` which is the first function that will be called for the duration
        of the whole compiled object.
    }];

    let assemblyFormat = [{
        attr-dict
    }];
}

def FinalizeOp : Quantum_Op<"finalize"> {
    let summary = "Teardown the quantum runtime.";

    let description = [{
        Executing this instruction concretely corresponds to executing the
        ``__catalyst__rt__finalize`` function in the runtime which is expected
        to be the very last thing executed by the library.
    }];

    let assemblyFormat = [{
        attr-dict
    }];
}

def DeviceInitOp : Quantum_Op<"device"> {
    let summary = "Initialize a quantum device.";

    let arguments = (ins
        Optional<I64>:$shots,
        UnitAttr:$auto_qubit_management,
        StrAttr:$lib,
        StrAttr:$device_name,
        StrAttr:$kwargs
    );

    let assemblyFormat = [{
      (`shots` `(` $shots^ `)`)? `[` $lib `,` $device_name `,` $kwargs `]` attr-dict
    }];

    let builders = [
        OpBuilder<
        // Convenience builder for a device not in automatic qubit management mode
        (ins
             "mlir::Value":$shots,
             "mlir::StringAttr":$lib,
             "mlir::StringAttr":$device_name,
             "mlir::StringAttr":$kwargs
        ),[{
            DeviceInitOp::build($_builder, $_state, shots, false, lib, device_name, kwargs);
        }]>,
    ];
}

def DeviceReleaseOp : Quantum_Op<"device_release"> {
    let summary = "Release the active quantum device.";

    let assemblyFormat = [{
        attr-dict
    }];
}

def NumQubitsOp : Quantum_Op<"num_qubits", [MemoryEffects<[MemRead]>]> {
    let summary = "Get the number of currently allocated qubits.";

    let results = (outs
        I64:$num_qubits
    );

    let assemblyFormat = [{
        attr-dict `:` type(results)
    }];
}

// -----

class Memory_Op<string mnemonic, list<Trait> traits = []> : Quantum_Op<mnemonic, traits>;

def AllocOp : Memory_Op<"alloc", [DeclareOpInterfaceMethods<ResourceAllocQubitOpInterface>]> {
    let summary = "Allocate n qubits into a quantum register.";
    let description = [{
    }];

    let arguments = (ins
        Optional<I64>:$nqubits,
        OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$nqubits_attr
    );

    let results = (outs
        QuregType:$qreg
    );

    let assemblyFormat = [{
        `(` ($nqubits^):($nqubits_attr)? `)` attr-dict `:` type(results)
    }];

    let hasCanonicalizeMethod = 1;
}

def AllocQubitOp : Memory_Op<"alloc_qb", [DeclareOpInterfaceMethods<ResourceAllocQubitOpInterface>]> {
    let summary = "Allocate a single qubit.";
    let description = [{
    }];

    let results = (outs
        QubitType:$qubit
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
}

def DeallocQubitOp : Memory_Op<"dealloc_qb"> {
    let summary = "Deallocate a single qubit.";
    let description = [{
    }];

    let arguments = (ins
        QubitType:$qubit
    );

    let assemblyFormat = [{
        $qubit attr-dict `:` type(operands)
    }];
}

def DeallocOp : Memory_Op<"dealloc"> {
    let summary = "Deallocate a quantum register.";
    let description = [{
    }];

    let arguments = (ins
        QuregType:$qreg
    );

    let assemblyFormat = [{
        $qreg attr-dict `:` type(operands)
    }];

    let hasCanonicalizeMethod = 1;
}

def ExtractOp : Memory_Op<"extract", [NoMemoryEffect]> {
    let summary = "Extract a qubit value from a register.";
    let description = [{
    }];

    let arguments = (ins
        QuregType:$qreg,
        Optional<I64>:$idx,
        OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$idx_attr
    );

    let results = (outs
        QubitType:$qubit
    );

    let assemblyFormat = [{
        $qreg `[` ($idx^):($idx_attr)? `]` attr-dict `:` type($qreg) `->` type(results)
    }];

    let hasCanonicalizer = 1;
    let hasVerifier = 1;
    let hasFolder = 1;
}

def InsertOp : Memory_Op<"insert", [NoMemoryEffect]> {
    let summary = "Update the qubit value of a register.";
    let description = [{
    }];

    let arguments = (ins
        QuregType:$in_qreg,
        Optional<I64>:$idx,
        OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$idx_attr,
        QubitType:$qubit
    );

    let results = (outs
        QuregType:$out_qreg
    );

    let assemblyFormat = [{
        $in_qreg `[` ($idx^):($idx_attr)? `]` `,` $qubit attr-dict `:` type($in_qreg) `,` type($qubit)
    }];

    let hasVerifier = 1;
    let hasFolder = 1;
}

// -----

class Gate_Op<string mnemonic, list<Trait> traits = []> :
        Quantum_Op<mnemonic, traits # [QuantumOperation]> {

    code extraBaseClassDeclaration = [{
        std::vector<mlir::Value> getQubitOperands() {
            std::vector<mlir::Value> values;
            values.insert(values.end(), getInQubits().begin(), getInQubits().end());
            return values;
        }

        void setQubitOperands(mlir::ValueRange replacements) {
            mlir::MutableOperandRange qubits = getInQubitsMutable();
            assert(qubits.size() == replacements.size() && "must provide values for all qubits");
            qubits.assign(replacements);
        }

        std::vector<mlir::OpResult> getQubitResults() {
            std::vector<mlir::OpResult> values;
            values.insert(values.end(), getOutQubits().begin(), getOutQubits().end());
            return values;
        }

        // Override: ResourceQuantumOpInterface
        llvm::StringRef getResourceName();

        uint64_t getResourceNumQubits() {
            return getInQubits().size();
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
            values.insert(values.end(), getInQubits().begin(), getInQubits().end());
            values.insert(values.end(), getInCtrlQubits().begin(), getInCtrlQubits().end());
            return values;
        }

        void setQubitOperands(mlir::ValueRange replacements) {
            mlir::MutableOperandRange qubits = getInQubitsMutable();
            mlir::MutableOperandRange ctrls = getInCtrlQubitsMutable();
            assert(qubits.size() + ctrls.size() == replacements.size() &&
                   "must provide values for all qubits (including controls)");

            qubits.assign(replacements.take_front(qubits.size()));
            ctrls.assign(replacements.take_back(ctrls.size()));
        }

        std::vector<mlir::OpResult> getQubitResults() {
            std::vector<mlir::OpResult> values;
            values.insert(values.end(), getOutQubits().begin(), getOutQubits().end());
            values.insert(values.end(), getOutCtrlQubits().begin(), getOutCtrlQubits().end());
            return values;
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
        };

        mlir::ValueRange getCtrlValueOperands() {
            return getInCtrlValues();
        }
        void setCtrlValueOperands(mlir::ValueRange replacements) {
            mlir::MutableOperandRange ctrlValues = getInCtrlValuesMutable();
            assert(ctrlValues.size() == replacements.size() &&
                   "must provide values for all control values");
            ctrlValues.assign(replacements);
        }
        mlir::ValueRange getNonCtrlQubitOperands() {
            return getInQubits();
        }
        void setNonCtrlQubitOperands(mlir::ValueRange replacements) {
            mlir::MutableOperandRange qubits = getInQubitsMutable();
            assert(qubits.size() == replacements.size() &&
                   "must provide values for all qubit values");
            qubits.assign(replacements);
        }
        mlir::ValueRange getCtrlQubitOperands() {
            return getInCtrlQubits();
        }
        void setCtrlQubitOperands(mlir::ValueRange replacements) {
            mlir::MutableOperandRange ctrls = getInCtrlQubitsMutable();
            assert(ctrls.size() == replacements.size() &&
                   "must provide values for all control qubit values");
            ctrls.assign(replacements);
        }
        mlir::ResultRange getNonCtrlQubitResults() {
            return getOutQubits();
        }
        mlir::ResultRange getCtrlQubitResults() {
            return getOutCtrlQubits();
        }

        // Override: ResourceQuantumOpInterface
        llvm::StringRef getResourceName();

        uint64_t getResourceNumQubits() {
            return getInQubits().size();
        }

        uint64_t getResourceNumCtrlQubits() {
            return getInCtrlQubits().size();
        }

        uint64_t getResourceNumParams() {
            if (auto gate = mlir::dyn_cast<quantum::ParametrizedGate>(getOperation())){
                return gate.getAllParams().size();
            }
            return 0;
        }

        bool getResourceAdjointFlag() {
            return getAdjointFlag();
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
    }];

    let arguments = (ins
        AnyTypeOf<[
            1DTensorOf<[Complex<F64>]>, MemRefRankOf<[Complex<F64>], [1]>
        ]>:$in_state,
        Variadic<QubitType>:$in_qubits
    );

    let results = (outs
        Variadic<QubitType>:$out_qubits
    );

    let assemblyFormat = [{
        `(` $in_state `)` $in_qubits attr-dict `:` functional-type(operands, results)
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        bool isBufferized() {
            return mlir::isa<mlir::MemRefType>(getInState().getType());
        }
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
    }];

    let arguments = (ins
        AnyTypeOf<[
            1DTensorOf<[I1]>, MemRefRankOf<[I1], [1]>
        ]>:$basis_state,
        Variadic<QubitType>:$in_qubits
    );

    let results = (outs
        Variadic<QubitType>:$out_qubits
    );

    let assemblyFormat = [{
        `(` $basis_state`)` $in_qubits attr-dict `:` functional-type(operands, results)
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        bool isBufferized() {
            return mlir::isa<mlir::MemRefType>(getBasisState().getType());
        }
    }];
}

def CustomOp : UnitaryGate_Op<"custom", [DifferentiableGate, NoMemoryEffect,
                                         AttrSizedOperandSegments, AttrSizedResultSegments,
                                         DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "A generic quantum gate on n qubits with m floating point parameters.";
    let description = [{
    }];

    let arguments = (ins
        Variadic<F64>:$params,
        Variadic<QubitType>:$in_qubits,
        StrAttr:$gate_name,
        UnitAttr:$adjoint,
        Variadic<QubitType>:$in_ctrl_qubits,
        Variadic<I1>:$in_ctrl_values
    );

    let results = (outs
        Variadic<QubitType>:$out_qubits,
        Variadic<QubitType>:$out_ctrl_qubits
    );

    let builders = [
        OpBuilder<
        // Convenience builder for a gate with parameters and controls
        // Note that number of out_qubits = number of in_qubits,
        // and number of out_ctrl_qubits = number of in_ctrl_qubits
        (ins
             "llvm::StringRef":$gate,
             "mlir::ValueRange":$in_qubits,
             "mlir::ValueRange":$in_ctrl_qubits,
             "mlir::ValueRange":$in_ctrl_values,
             "mlir::ValueRange":$params,
             CArg<"bool", "false">:$adjoint
        ),[{
            CustomOp::build($_builder, $_state,
            /*out_qubits=*/ mlir::TypeRange(in_qubits),
            /*out_ctrl_qubits=*/ mlir::TypeRange(in_ctrl_qubits),
            /*params=*/ params,
            /*in_qubits=*/ in_qubits,
            /*gate_name=*/ $_builder.getStringAttr(gate),
            /*(optional) adjoint=*/ nullptr,
            /*in_ctrl_qubits=*/ in_ctrl_qubits,
            /*in_ctrl_values=*/ in_ctrl_values
            );

            if (adjoint){
                $_state.addAttribute("adjoint", $_builder.getUnitAttr());
            }
        }]>,

        OpBuilder<
        // Convenience builder for a gate with parameters and no controls
        (ins
             "llvm::StringRef":$gate,
             "mlir::ValueRange":$in_qubits,
             "mlir::ValueRange":$params,
             CArg<"bool", "false">:$adjoint
        ),[{
            CustomOp::build($_builder, $_state,
            gate, in_qubits, mlir::ValueRange(), mlir::ValueRange(),
            params, adjoint);
        }]>,

        OpBuilder<
        // Convenience builder for a gate with controls and no parameters
        (ins
             "llvm::StringRef":$gate,
             "mlir::ValueRange":$in_qubits,
             "mlir::ValueRange":$in_ctrl_qubits,
             "mlir::ValueRange":$in_ctrl_values,
             CArg<"bool", "false">:$adjoint
        ),[{
            CustomOp::build($_builder, $_state,
            gate, in_qubits, in_ctrl_qubits, in_ctrl_values,
            mlir::ValueRange(), adjoint);
        }]>,

        OpBuilder<
        // Convenience builder for a gate with no parameters and no controls
        (ins
             "llvm::StringRef":$gate,
             "mlir::ValueRange":$in_qubits,
             CArg<"bool", "false">:$adjoint
        ),[{
            CustomOp::build($_builder, $_state,
            gate, in_qubits, mlir::ValueRange(), adjoint);
        }]>,
    ];

    let assemblyFormat = [{
        $gate_name `(` $params `)` $in_qubits (`adj` $adjoint^)? attr-dict ( `ctrls` `(` $in_ctrl_qubits^ `)` )?  ( `ctrlvals` `(` $in_ctrl_values^ `)` )? `:` type($out_qubits) (`ctrls` type($out_ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getParams();
        }

        bool isStatic() {
            for (mlir::Value param : getParams()) {
                if (!param.getDefiningOp() || !param.getDefiningOp()->hasTrait<mlir::OpTrait::ConstantLike>()) {
                    return false;
                }
            }
            return true;
        }

        std::vector<double> getStaticParams() {
            std::vector<double> staticValues;
            if (!isStatic()) {
                return staticValues;
            }

            for (mlir::Value param : getParams()) {
                auto constOp = param.getDefiningOp();
                if (auto floatAttr = constOp->getAttrOfType<mlir::FloatAttr>("value")) {
                    staticValues.push_back(floatAttr.getValueAsDouble());
                }
            }
            return staticValues;
        }
    }];
    let hasVerifier = 1;
}

def OperatorOp : UnitaryGate_Op<"operator", [ParametrizedGate, NoMemoryEffect,
                                             AttrSizedOperandSegments, AttrSizedResultSegments,
                                             DeclareOpInterfaceMethods<DecomposableOp,
                                                ["getExtraData"]>]> {
    let summary = "A generalized quantum operation with arbitrary input signature.";
    let description = [{
        The `quantum.operator` is a generic representation for arbitrary quantum operations
        that cannot be expressed by the simpler `quantum.custom` op and don't have a dedicated
        operation.
        Its purpose is to represent high-level operations from frontend languages such as
        PennyLane — in particular templates and operators parametrized by Python (or
        frontend-language) data. The signature allows for an arbitrary number of dynamic data
        arguments (of arbitrary MLIR type), as well as limited static data (e.g. Pauli-word
        strings). Frontend-level data arguments are compressed into a unique identifier, since
        in general they may not be lowerable to MLIR.

        The operation has two mutually exclusive representations:

        * **Qubit mode** (`in_qubits` / `out_qubits`):
          Use this when the operator acts on a statically known set of wires. Qubits are
          threaded through the op explicitly and can carry per-control values through
          `in_ctrl_qubits` / `in_ctrl_values` (with matching `out_ctrl_qubits`).

        * **Register mode** (`in_qreg` / `out_qreg` + index arrays):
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
        %out = quantum.operator "MyOp"(%theta: f64) adj qubits(%q)
            static_data = {pauli_word = "XYZ", greedy = true}
        ```

        An operator with two qubit-mode controls:

        ```mlir
        %oq, %ocq:2 = quantum.operator "MyOp"() qubits(%q)
            ctrls(%cq0, %cq1) ctrl_vals(%cv0, %cv1)
        ```

        An operator acting on a dynamic number of qubits, expressed in register mode,
        with explicit name-to-position maps for its parameters and wire arguments:

        ```mlir
        %out_qreg = quantum.operator "MyOp"(%state: tensor<?xcomplex<f64>>)
            quregs(%qreg) indices(%w0: tensor<?xi64>, %w1: tensor<1xi64>)
            param_map = {state_vector = [0]}
            qubit_map = {wires = [0], precision_wire = [1]}
        ```

        An operator carrying frontend-level data (summarized by `UID`), together with
        extra dynamic data forwarded into those rules via `forward(...)`:

        ```mlir
        %out:3 = quantum.operator "MyOp"(%state: tensor<8xcomplex<f64>>) qubits(%q0, %q1, %q2)
            UID(324958) forward(%phi: f64, %delta: f64)
        ```
    }];

    let arguments = (ins
        StrAttr:$op_name,
        Variadic<AnyType>:$params,
        Variadic<AnyType>:$forward_args,

        // traditional qubit specification
        Variadic<QubitType>:$in_qubits,
        Variadic<QubitType>:$in_ctrl_qubits,
        Variadic<I1>:$in_ctrl_values,

        // alternative spec for acting on a dynamic number of qubits
        Optional<QuregType>:$in_qreg,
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

    let results = (outs
        Variadic<QubitType>:$out_qubits,
        Variadic<QubitType>:$out_ctrl_qubits,
        Optional<QuregType>:$out_qreg
    );

    let extraClassDeclaration = extraBaseClassDeclaration # [{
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
            "mlir::ValueRange":$in_qubits,
            CArg<"mlir::ValueRange", "{}">:$in_ctrl_qubits,
            CArg<"mlir::ValueRange", "{}">:$in_ctrl_values,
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
            "mlir::Value":$in_qreg,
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

def PauliRotOp : UnitaryGate_Op<"paulirot", [DifferentiableGate, NoMemoryEffect,
                                         AttrSizedOperandSegments, AttrSizedResultSegments,
                                         DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "Apply a Pauli Product Rotation";
    let description = [{
        The `quantum.paulirot` operation applies a rotation around a Pauli product
        operator to the state-vector.
        The arguments are the rotation angle `angle`, a string representing the
        Pauli product operator, and a set of qubits the operation acts on.
    }];

    let arguments = (ins
        F64:$angle,
        PauliWord:$pauli_product,
        Variadic<QubitType>:$in_qubits,
        UnitAttr:$adjoint,
        Variadic<QubitType>:$in_ctrl_qubits,
        Variadic<I1>:$in_ctrl_values
    );

    let results = (outs
        Variadic<QubitType>:$out_qubits,
        Variadic<QubitType>:$out_ctrl_qubits
    );

    let assemblyFormat = [{
        $pauli_product `(` $angle `)` $in_qubits (`adj` $adjoint^)? attr-dict ( `ctrls` `(` $in_ctrl_qubits^ `)` )?  ( `ctrlvals` `(` $in_ctrl_values^ `)` )? `:` type($out_qubits) (`ctrls` type($out_ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getODSOperands(getParamOperandIdx());
        }

        std::string getPauliWord()
        {
            std::string pauliWord;

            for (mlir::Attribute pauliChar : getPauliProduct()) {
                pauliWord += cast<mlir::StringAttr>(pauliChar).getValue();
            }
            return pauliWord;
        }
    }];

    let hasVerifier = 1;
}

def GlobalPhaseOp : UnitaryGate_Op<"gphase", [DifferentiableGate, AttrSizedOperandSegments,
                                              DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "Global Phase.";

    let description = [{
    	Applies global phase to the current system.
    }];

    let arguments = (ins
        F64:$angle,
        UnitAttr:$adjoint,
        Variadic<QubitType>:$in_ctrl_qubits,
        Variadic<I1>:$in_ctrl_values
    );

    let results = (outs
        Variadic<QubitType>:$out_ctrl_qubits
    );

    let builders = [
        // convenience builder with no controls or adjoint
        OpBuilder<(ins
             "mlir::Value":$angle,
             CArg<"mlir::ValueRange", "{}">:$in_ctrl_qubits,
             CArg<"mlir::ValueRange", "{}">:$in_ctrl_values,
             CArg<"bool", "false">:$adjoint
        ),[{
            GlobalPhaseOp::build($_builder, $_state,
               mlir::TypeRange(in_ctrl_qubits), angle, adjoint, in_ctrl_qubits, in_ctrl_values
            );
        }]>
    ];

    let assemblyFormat = [{
        `(` $angle `)` (`adj` $adjoint^)? attr-dict ( `ctrls` `(` $in_ctrl_qubits^ `)` )?  ( `ctrlvals` `(` $in_ctrl_values^ `)` )? ( `:` `ctrls` type($out_ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getODSOperands(getParamOperandIdx());
        }

        // Simulate missing operands and results for the default impl of the quantum gate interface.
        mlir::OperandRange getInQubits() {
            return {getOperands().begin(), getOperands().begin()};
        }
        mlir::MutableOperandRange getInQubitsMutable() {
            return mlir::MutableOperandRange(getOperation(), 0, 0);
        }
        mlir::ResultRange getOutQubits() {
            return {getResults().begin(), getResults().begin()};
        }
    }];
}

def MultiRZOp : UnitaryGate_Op<"multirz", [DifferentiableGate, NoMemoryEffect,
                                           AttrSizedOperandSegments, AttrSizedResultSegments,
                                           DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "Apply an arbitrary multi Z rotation";
    let description = [{
        The `quantum.multirz` operation applies an arbitrary multi Z rotation to the state-vector.
        The arguments are the rotation angle `theta` and a set of qubits the operation acts on.

        .. note::
            This operation is one of the few quantum operations that is not applied via
            ``quantum.custom``. The reason for this is that it needs to be handled in a special
            way during the lowering due to its C function being variadic on the number of qubits.
    }];

    let arguments = (ins
        F64:$theta,
        Variadic<QubitType>:$in_qubits,
        UnitAttr:$adjoint,
        Variadic<QubitType>:$in_ctrl_qubits,
        Variadic<I1>:$in_ctrl_values
    );

    let results = (outs
        Variadic<QubitType>:$out_qubits,
        Variadic<QubitType>:$out_ctrl_qubits
    );

    let assemblyFormat = [{
        `(` $theta `)` $in_qubits (`adj` $adjoint^)? attr-dict ( `ctrls` `(` $in_ctrl_qubits^ `)` )?  ( `ctrlvals` `(` $in_ctrl_values^ `)` )? `:` type($out_qubits) (`ctrls` type($out_ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getODSOperands(getParamOperandIdx());
        }
    }];

}

def PCPhaseOp : UnitaryGate_Op<"pcphase", [DifferentiableGate, NoMemoryEffect,
                                           AttrSizedOperandSegments, AttrSizedResultSegments,
                                           DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "Apply a projector-controlled phase gate";
    let description = [{
        This gate is built from simpler gates like `PhaseShift` and `PauliX` and acts on a group
        of wires and takes a rotation angle.
        It also takes another number, an integer called `dim`, which defines a specific part
        of the quantum state. The gate then applies a positive phase shift to a portion of the
        state defined by `dim`. At the same time, it applies a negative phase shift to the rest
        of the state.

        .. note::
            This operation is one of the few quantum operations that is not applied via
            ``quantum.custom``. The reason for this is that it needs to be handled in a special
            way during the lowering due to its C function being variadic on the number of qubits.

    }];

    let arguments = (ins
        F64:$theta,
        I64Attr:$dim,
        Variadic<QubitType>:$in_qubits,
        UnitAttr:$adjoint,
        Variadic<QubitType>:$in_ctrl_qubits,
        Variadic<I1>:$in_ctrl_values
    );

    let results = (outs
        Variadic<QubitType>:$out_qubits,
        Variadic<QubitType>:$out_ctrl_qubits
    );

    let assemblyFormat = [{
        `(` $theta `,` `dim` `:` $dim `)` $in_qubits (`adj` $adjoint^)? attr-dict
        ( `ctrls` `(` $in_ctrl_qubits^ `)` )?
        ( `ctrlvals` `(` $in_ctrl_values^ `)` )?
        `:` type($out_qubits) (`ctrls` type($out_ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getODSOperands(getParamOperandIdx());
        }
    }];

}


def QubitUnitaryOp : UnitaryGate_Op<"unitary", [ParametrizedGate, NoMemoryEffect,
                                                AttrSizedOperandSegments, AttrSizedResultSegments,
                                                DeclareOpInterfaceMethods<DecomposableOp>]> {
    let summary = "Apply an arbitrary fixed unitary matrix";
    let description = [{
        The `quantum.unitary` operation applies an arbitrary fixed unitary matrix to the
        state-vector. The arguments are a set of qubits and a 2-dim matrix of complex numbers
        that represents a Unitary matrix of size 2^(number of qubits) * 2^(number of qubits).
    }];

    let arguments = (ins
        AnyTypeOf<[
            2DTensorOf<[Complex<F64>]>, MemRefRankOf<[Complex<F64>], [2]>
        ]>:$matrix,
        Variadic<QubitType>:$in_qubits,
        UnitAttr:$adjoint,
        Variadic<QubitType>:$in_ctrl_qubits,
        Variadic<I1>:$in_ctrl_values
    );

    let results = (outs
        Variadic<QubitType>:$out_qubits,
        Variadic<QubitType>:$out_ctrl_qubits
    );

    let assemblyFormat = [{
        `(` $matrix `:` type($matrix) `)` $in_qubits (`adj` $adjoint^)? attr-dict ( `ctrls` `(` $in_ctrl_qubits^ `)` )?  ( `ctrlvals` `(` $in_ctrl_values^ `)` )? `:` type($out_qubits) (`ctrls` type($out_ctrl_qubits)^ )?
    }];

    let extraClassDeclaration = extraBaseClassDeclaration # [{
        mlir::ValueRange getAllParams() {
            return getODSOperands(getParamOperandIdx());
        }
    }];

    let hasVerifier = 1;
}

// -----

class Region_Op<string mnemonic, list<Trait> traits = []> :
        Quantum_Op<mnemonic, traits # [NoMemoryEffect]>;

def AdjointOp : Region_Op<"adjoint", [SingleBlockImplicitTerminator<"YieldOp">, AllTypesMatch<["args", "results"]>]> {
    let summary = "Calculate the adjoint of the enclosed operations";

    let regions = (region SizedRegion<1>:$region);

    let arguments = (ins
        Variadic<AnyTypeOf<[QuregType, QubitType]>>:$args
    );

    let results = (outs
        Variadic<AnyTypeOf<[QuregType, QubitType]>>:$results
    );

    let assemblyFormat = [{
        `(` $args `)` (`:` type($results)^)? $region attr-dict
    }];

    let hasVerifier = 1;
}

def CtrlOp : Region_Op<"ctrl", [SingleBlockImplicitTerminator<"YieldOp">,
                                AttrSizedOperandSegments, AttrSizedResultSegments,
                                AllTypesMatch<["in_ctrl_qubits", "out_ctrl_qubits"]>,
                                AllTypesMatch<["in_work_qubits", "out_work_qubits"]>,
                                AllTypesMatch<["args", "results"]>]> {
    let summary = "Apply the enclosed operations controlled on the given control qubits.";
    let description = [{
        The `quantum.ctrl` operation applies the quantum operations in its single-block region
        conditioned on a set of control qubits. Each `in_ctrl_values` entry selects whether the
        matching control qubit activates on the |1> (true) or |0> (false) state.

        The `ctrl-lowering` pass distributes the controls over the region: every gate in the
        region gains the control qubits/values (appended to any controls it already carries),
        and the control and work qubits are threaded through the region. Work qubits become a
        distinct `ctrl_work_wires` register on each controlled operator. Structural ops (extract,
        insert, alloc, dealloc) are passed through unchanged, and a nested `quantum.ctrl` region
        has its controls and work qubits merged. Measurements inside a `quantum.ctrl` region are
        rejected.
    }];

    let regions = (region SizedRegion<1>:$region);

    let arguments = (ins
        Variadic<QubitType>:$in_ctrl_qubits,
        Variadic<I1>:$in_ctrl_values,
        Variadic<QubitType>:$in_work_qubits,
        DefaultValuedAttr<StrAttr, "::catalyst::CTRL_WORK_WIRE_TYPE_BORROWED">:$work_wire_type,
        Variadic<AnyTypeOf<[QuregType, QubitType]>>:$args
    );

    let results = (outs
        Variadic<QubitType>:$out_ctrl_qubits,
        Variadic<QubitType>:$out_work_qubits,
        Variadic<AnyTypeOf<[QuregType, QubitType]>>:$results
    );

    let assemblyFormat = [{
        `(` $in_ctrl_qubits `)` `ctrlvals` `(` $in_ctrl_values `)`
        (`work_wires` `(` $in_work_qubits^ `)`)? `(` $args `)`
        attr-dict `:` type($out_ctrl_qubits)
        (`work_wires` type($out_work_qubits)^)? (`->` type($results)^)? $region
    }];

    let hasVerifier = 1;
}

def YieldOp : Quantum_Op<"yield", [Pure, ReturnLike, Terminator,
                                    ParentOneOf<["AdjointOp", "CtrlOp", "PredicatedOp"]>]> {
    let summary = "Return results from quantum program regions";

    let arguments = (ins
        Variadic<AnyTypeOf<[QuregType, QubitType, ResultType]>>:$retvals
    );

    let assemblyFormat = [{
        attr-dict ($retvals ^ `:` type($retvals))?
    }];

    let builders = [
        OpBuilder<(ins), [{ /* nothing to do */ }]>
    ];
}

// -----

class Observable_Op<string mnemonic, list<Trait> traits = []> :
        Quantum_Op<mnemonic, traits # [Pure, Observable]>;

def ComputationalBasisOp : Observable_Op<"compbasis", [AttrSizedOperandSegments]> {
    let summary = "Define a pseudo-observable of the computational basis for use in measurements";
    let description = [{
        The `quantum.compbasis` operation defines a quantum observable to be used by other
        operations such as measurement processes. The specific observable defined here is a
        "pseudo" observable to represent measurements in the computational basis.
        The only arguments are either the list of qubits to measure, or the quantum register
        to measure. When the argument is a register, the measurement occurs on all qubits in
        the register.

        Example:

        ```mlir
        func.func @foo(%q0: !quantum.bit, %q1: !quantum.bit, %r: !quantum.reg)
        {
            %obs_q = quantum.compbasis qubits %q0, %q1 : !quantum.obs
            %obs_r = quantum.compbasis qreg %r : !quantum.obs
            func.return
        }
        ```
    }];

    let arguments = (ins
        Variadic<QubitType>:$qubits,
        Optional<QuregType>:$qreg
    );

    let results = (outs
        ObservableType:$obs
    );

    let assemblyFormat = [{
        (`qubits` $qubits^)? (`qreg` $qreg^)? attr-dict `:` type(results)
    }];

    let hasVerifier = 1;
}

def NamedObsOp : Observable_Op<"namedobs"> {
    let summary = "Define a Named observable for use in measurements";
    let description = [{
        The `quantum.namedobs` operation defines a quantum observable to be used by measurement
        processes. The specific observable defined here represents one of 5 named observables
        {Identity, PauliX, PauliY, PauliZ, Hadamard} on a qubit. The arguments are a qubit to
        measure as well as an encoding operator for the qubit as an integer between 0-4.

        Example:

        ```mlir
        func.func @foo(%q: !quantum.bit)
        {
            %res = quantum.namedobs %q[4] : !quantum.obs
            func.return
        }
        ```
    }];

    let arguments = (ins
        QubitType:$qubit,
        NamedObservableAttr:$type
    );

    let results = (outs
        ObservableType:$obs
    );

    let assemblyFormat = [{
        $qubit `[` $type `]` attr-dict  `:` type(results)
    }];
}

def MCMObsOp : Observable_Op<"mcmobs"> {
    let summary = "Define a pseudo-observable of mid-circuit measurements for use in measurement processes";
    let description = [{
        The `quantum.mcmobs` operation defines a quantum observable from mid-circuit measurements,
        to be used by other operations such as measurement processes.

        The only argument is a sequence of boolean result values of mid-circuit measurements.

        Example:

        ```mlir
        func.func @foo(%mcm: i1)
        {
            %obs = quantum.mcmobs %mcm : !quantum.obs
            func.return
        }
        ```
    }];

    let arguments = (ins
        Variadic<I1>:$mcms
    );

    let results = (outs
        ObservableType:$obs
    );

    let assemblyFormat = [{
        $mcms attr-dict `:` type(results)
    }];
}

def HermitianOp : Observable_Op<"hermitian"> {
    let summary = "Define a Hermitian observable for use in measurements";
    let description = [{
        The `quantum.hermitian` operation defines a quantum observable to be used by measurement
        processes. The specific observable defined here represents the Hermitian observable on a
        set of qubits. The arguments are a set of qubits to measure as well as a row-major flatten
        matrix of complex numbers that represents a Hermitian matrix that must be of size
        2^(number of qubits) * 2^(number of qubits).
    }];

    let arguments = (ins
        AnyTypeOf<[
            2DTensorOf<[Complex<F64>]>, MemRefRankOf<[Complex<F64>], [2]>
        ]>:$matrix,
        Variadic<QubitType>:$qubits
    );

    let results = (outs ObservableType:$obs);

    let assemblyFormat = [{
        `(` $matrix `:` type($matrix) `)` $qubits attr-dict `:` type(results)
    }];

    let hasVerifier = 1;
}

def TensorOp : Observable_Op<"tensor"> {
    let summary = "Define a tensor product of observables for use in measurements";
    let description = [{
        The `quantum.tensor` operation defines a quantum observable to be used by other
        operations such as measurement processes. The specific observable defined here represents
        the tensor product of observables on a set of qubits. The arguments are a set of
        `quantum.Observable` generated by `quantum.namedobs` and `quantum.hermitian`.

        Example:

        ```mlir
        func.func @foo(%q0: !quantum.bit, %q1: !quantum.bit, %m: tensor<2x2xcomplex<f64>>)
        {
            %obs1 = quantum.namedobs %q0[4] : !quantum.obs
            %obs2 = quantum.hermitian(%m: tensor<2x2xcomplex<f64>>) %q1 : !quantum.obs
            %res = quantum.tensorprod %obs1, %obs2 : !quantum.obs
            func.return
        }
        ```
    }];

    let arguments = (ins
        Variadic<ObservableType>:$terms
    );

    let results = (outs
        ObservableType:$obs
    );

    let assemblyFormat = [{
        $terms attr-dict `:` type(results)
    }];
}

def HamiltonianOp : Observable_Op<"hamiltonian"> {
    let summary = "Define a Hamiltonian observable for use in measurements";
    let description = [{
        The `quantum.hamiltonian` operation defines a quantum observable to be used by other
        operations such as measurement processes. The specific observable defined here represents
        the hamiltonian of observables. The arguments are a set of coefficients and a set of
        `quantum.Observable` generated by `quantum.namedobs`, `quantum.hermitian`,
        or `quantum.tensorobs`.

        Example:

        ```mlir
        func.func @foo(%q0: !quantum.bit, %q1: !quantum.bit, %c: tensor<2xf64>) {
            %obs1 = quantum.namedobs %q0[4] : !quantum.obs
            %obs2 = quantum.namedobs %q1[2] : !quantum.obs
            %res = quantum.hamiltonian(%c: tensor<2xf64>) %obs1, %obs2 : !quantum.obs
            func.return
        }
        ```
    }];

    let arguments = (ins
        AnyTypeOf<[
            1DTensorOf<[F64]>, MemRefRankOf<[F64], [1]>
        ]>:$coeffs,
        Variadic<ObservableType>:$terms
    );

    let results = (outs
        ObservableType:$obs
    );

    let assemblyFormat = [{
        `(` $coeffs `:` type($coeffs) `)` $terms attr-dict `:` type(results)
    }];
}

// -----

class Measurement_Op<string mnemonic, list<Trait> traits = []> :
        Quantum_Op<mnemonic, traits # [TerminalMeasurement,
                                        DeclareOpInterfaceMethods<ResourceMeasurementOpInterface>]>;

def MeasurementOp : Quantum_Op<"measurement", [
        MeasurementProcess, AttrSizedOperandSegments, AttrSizedResultSegments,
        DeclareOpInterfaceMethods<DecomposableOp>,
        DeclareOpInterfaceMethods<ResourceQuantumOpInterface>]> {
    let summary = "A generic mid-circuit measurement with classical results.";
    let description = [{
        Represents a named measurement with arbitrary classical parameters and
        compilable static inputs in `static_data`. Parameters and classical
        results may have any non-quantum type, and either list may be empty.

        Like `quantum.operator`, this operation supports explicit qubits or a
        register with index tensors selecting the measured wires. These modes
        cannot be mixed, and at least one target qubit or index array is
        required. Classical results precede the updated qubits (in input order)
        or the updated register. Their types are supplied by the caller and are
        always written in parentheses. The operation has measurement effects
        even when its results are unused.

        Optional frontend-level metadata:
          * `param_map` — maps frontend argument names to the lowered `params` operand positions
          * `qubit_map` — maps frontend argument names to lowered qubit/index-array positions

        ```mlir
        %m, %out = quantum.measurement "MeasureInBasis"(%angle: f64)
            qubits(%q) static_data = {plane = "XY"}
            param_map = {angle = [0]} qubit_map = {wires = [0]}
            : (i1, !quantum.bit)

        %bits, %out_reg = quantum.measurement "MeasureMany"()
            quregs(%reg) indices(%wires: tensor<?xi64>)
            : (tensor<?xi1>, !quantum.reg)

        // Note: PPM example shown below is the 1:1 lowering to the corresponding example in PPMeasurementOp.
        %result, %out:3 = quantum.measurement "PauliMeasure"()
            qubits(%q0, %q1, %q2)
            static_data = {pauli_word = "XIZ"}
            : (i1, !quantum.bit, !quantum.bit, !quantum.bit)
        ```

        Empty classical results are allowed when targets are present, e.g.
        `: (!quantum.bit)`. Measurement names and static data are interpreted
        by downstream lowering passes. This operation implements
        `MeasurementProcess`; terminal result extraction uses the
        observable-based `TerminalMeasurement` interface.
    }];

    let arguments = (ins
        StrAttr:$op_name,
        Variadic<AnyType>:$params,
        Variadic<QubitType>:$in_qubits,
        Optional<QuregType>:$in_qreg,
        Variadic<1DTensorOf<[I64]>>:$arr_qubit_indices,
        DefaultValuedOptionalAttr<DictionaryAttr, "{}">:$static_data,
        DefaultValuedOptionalAttr<I64ArrayDictAttr, "{}">:$param_map,
        DefaultValuedOptionalAttr<I64ArrayDictAttr, "{}">:$qubit_map
    );

    let results = (outs
        Variadic<AnyType>:$mres,
        Variadic<QubitType>:$out_qubits,
        Optional<QuregType>:$out_qreg
    );

    let builders = [
        OpBuilder<(ins
            "mlir::TypeRange":$mres,
            "llvm::StringRef":$op_name,
            "mlir::ValueRange":$params,
            "mlir::ValueRange":$in_qubits,
            CArg<"mlir::DictionaryAttr", "nullptr">:$static_data,
            CArg<"mlir::DictionaryAttr", "nullptr">:$param_map,
            CArg<"mlir::DictionaryAttr", "nullptr">:$qubit_map
        )>,
        OpBuilder<(ins
            "mlir::TypeRange":$mres,
            "llvm::StringRef":$op_name,
            "mlir::ValueRange":$params,
            "mlir::Value":$in_qreg,
            "mlir::ValueRange":$arr_qubit_indices,
            CArg<"mlir::DictionaryAttr", "nullptr">:$static_data,
            CArg<"mlir::DictionaryAttr", "nullptr">:$param_map,
            CArg<"mlir::DictionaryAttr", "nullptr">:$qubit_map
        )>
    ];

    let hasVerifier = 1;
    let hasCustomAssemblyFormat = 1;
}

def MeasureOp : Quantum_Op<"measure", [DeclareOpInterfaceMethods<ResourceQuantumOpInterface>]> {
    let summary = "A single-qubit projective measurement in the computational basis.";
    let description = [{
    }];

    let arguments = (ins
        QubitType:$in_qubit,
        OptionalAttr<ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<1>]>>:$postselect
    );

    let results = (outs
        // An i1 bit, or a result handle on a delegated program.
        AnyTypeOf<[I1, ResultType]>:$mres,
        QubitType:$out_qubit
    );

    let assemblyFormat = [{
        $in_qubit (`postselect` $postselect^)? attr-dict `:` type(results)
    }];
}

// -----

//===----------------------------------------------------------------------===//
// Delegated feed-forward
//===----------------------------------------------------------------------===//

def DelegateOp : Quantum_Op<"delegate"> {
    let summary = "Hand the program's feed-forward to the device as data.";
    let description = [{
        Marks the start of a delegated program, right after the device is initialized. From here
        on, measurements return `!quantum.res` result handles: device-owned references to an
        outcome in every shot, which compiled code never reads as a bit. Conditions travel as
        handles too, through `quantum.predicated` and the `quantum.result.*` ops, so the program
        runs once for all shots. The device may defer simulation until an output is requested.

        Emitted by the `delegate-feedforward` pass. The program needs the device's "Delegated"
        extension, and fails at load on a device without it.

        Example:
        ```mlir
        quantum.device shots(%shots) ["librtd_null_qubit.so", "NullQubit", "{}"]
        quantum.delegate fill_shots
        ```
    }];

    let arguments = (ins
        PostselectModeAttr:$postselect_mode
    );

    let assemblyFormat = [{
        $postselect_mode attr-dict
    }];
}

// Each op allocates a new handle on the device, which `quantum.result.release` frees. They are not
// `Pure`: CSE would merge two handles that are each released.
class Result_Op<string mnemonic, list<Trait> traits = []> :
        Quantum_Op<"result." # mnemonic, traits # [MemoryEffects<[MemAlloc]>]>;

def ResultConstantOp : Result_Op<"constant"> {
    let summary = "A result handle that holds the same value in every shot.";

    let arguments = (ins BoolAttr:$value);
    let results = (outs ResultType:$result);

    let assemblyFormat = [{
        $value attr-dict
    }];
}

def ResultXorOp : Result_Op<"xor", [Commutative]> {
    let summary = "The per-shot XOR of two result handles.";

    let arguments = (ins ResultType:$lhs, ResultType:$rhs);
    let results = (outs ResultType:$result);

    let assemblyFormat = [{
        $lhs `,` $rhs attr-dict
    }];
}

def ResultNotOp : Result_Op<"not"> {
    let summary = "The per-shot negation of a result handle.";

    let arguments = (ins ResultType:$operand);
    let results = (outs ResultType:$result);

    let assemblyFormat = [{
        $operand attr-dict
    }];
}

def ResultSelectOp : Result_Op<"select"> {
    let summary = "Per shot, `true_value` where `condition` holds and `false_value` elsewhere.";

    let arguments = (ins ResultType:$condition, ResultType:$true_value, ResultType:$false_value);
    let results = (outs ResultType:$result);

    let assemblyFormat = [{
        $condition `,` $true_value `,` $false_value attr-dict
    }];
}

def ResultReleaseOp : Quantum_Op<"result.release"> {
    let summary = "Tell the device that compiled code no longer holds a result handle.";
    let description = [{
        Lets a device free a measurement record once no reader is left. Emitted after the last
        use of each handle.
    }];

    let arguments = (ins ResultType:$result);

    let assemblyFormat = [{
        $result attr-dict
    }];
}

def PredicatePushOp : Quantum_Op<"predicate_push"> {
    let summary = "Open a predicate scope (internal to the LLVM lowering).";
    let description = [{
        `convert-quantum-to-llvm` flattens each `quantum.predicated` into its regions' ops between
        `quantum.predicate_push` and `quantum.predicate_pop`, then lowers both to runtime calls.
        These ops do not appear outside that pass.
    }];

    let arguments = (ins ResultType:$condition);

    let assemblyFormat = [{
        $condition attr-dict
    }];
}

def PredicatePopOp : Quantum_Op<"predicate_pop"> {
    let summary = "Close the innermost predicate scope (internal to the LLVM lowering).";

    let assemblyFormat = [{
        attr-dict
    }];
}

def PredicatedOp : Quantum_Op<"predicated", [RecursiveMemoryEffects,
        DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getEntrySuccessorOperands"]>]> {
    let summary = "Apply quantum operations only on the shots where a result handle holds.";
    let description = [{
        The delegated form of `scf.if`. The ops of `then_region` apply on the shots where
        `condition` is true, and the ops of `else_region` on the others. A measurement under a
        false condition does not collapse the state and yields 0. Allocation and release ignore
        the condition, so qubits are the same in every shot.

        Qubits are threaded explicitly: each region's block arguments are the `qubits` operands,
        and the region yields one qubit per operand, in order, followed by any result handles.
        The op's results are the qubits, then `quantum.result.select` of the yielded handles. A
        region may use values from above, but no qubit or register.

        Example:
        ```mlir
        %q1, %r = quantum.predicated %m (%q0) : (!quantum.bit) -> (!quantum.bit, !quantum.res) {
        ^bb0(%arg0: !quantum.bit):
            %m1, %out = pbc.ppm ["X"] %arg0 : !quantum.res, !quantum.bit
            quantum.yield %out, %m1 : !quantum.bit, !quantum.res
        } else {
        ^bb0(%arg0: !quantum.bit):
            %false = quantum.result.constant false
            quantum.yield %arg0, %false : !quantum.bit, !quantum.res
        }
        ```
    }];

    let arguments = (ins
        ResultType:$condition,
        Variadic<QubitType>:$qubits
    );

    let results = (outs
        Variadic<AnyTypeOf<[QubitType, ResultType]>>:$results
    );

    let regions = (region SizedRegion<1>:$then_region, SizedRegion<1>:$else_region);

    let assemblyFormat = [{
        $condition `(` $qubits `)` attr-dict `:` `(` type($qubits) `)` `->` `(` type($results) `)`
        $then_region `else` $else_region
    }];

    let hasVerifier = 1;

    let extraClassDeclaration = [{
        /// The result handles the regions yield after their qubits.
        mlir::ResultRange getResultHandles() {
            return getResults().drop_front(getQubits().size());
        }
        /// The qubits the op returns, one per qubit operand.
        mlir::ResultRange getOutQubits() {
            return getResults().take_front(getQubits().size());
        }
    }];
}

def SampleOp : Measurement_Op<"sample", [AttrSizedOperandSegments]> {
    let summary = "Sample eigenvalues from the given observable for the current state";
    let description = [{
        The `quantum.sample` operation represents the measurement process of sampling eigenvalues
        from an observable on the current quantum state.
        The only SSA argument is an observable that must be defined by an operation in the local scope.
        from an observable on the current quantum state.
        The number of samples to draw is determined by the device shots argument in the device initialization operation in the local scope.


        Note that the return value type depends on the type of observable provided. Computational
        basis samples are returned as a 2D array of shape (shot number, number of qubits), with all
        other observables the output is a 1D array of length equal to the shot number.

        Example:

        ```mlir
        func.func @foo(%q0: !quantum.bit, %q1: !quantum.bit, %shots: i64)
        {
            quantum.device shots(%shots) ["rtd_lightning.so", "lightning.qubit", "{my_attr: my_attr_value}"]
            %obs1 = quantum.compbasis %q0, %q1 : !quantum.obs
            %samples = quantum.sample %obs1 : tensor<?xf64>

            %obs2 = quantum.pauli %q0[3], %q1[1] : !quantum.obs
            %samples2 = quantum.sample %obs2 : tensor<?x2xf64>

            func.return
        }
        ```

        .. note::

            The return value type depends on the type of observable provided. Computational
            basis samples are returned as a 2D array of shape (shot number, number of qubits), with all
            other observables the output is a 1D array of length equal to the shot number.

        .. note::

            The ``in_data`` field is needed only after bufferization. It is an implementation detail that
            transform writers are unlikely to be worried about.
    }];

    let arguments = (ins
        ObservableType:$obs,
        Variadic<I64>:$dynamic_shape,
        Optional<
           AnyTypeOf<[
            MemRefRankOf<[F64], [1]>,
            MemRefRankOf<[F64], [2]>
           ]>
        >:$in_data
    );

    let results = (outs
        Optional<
            AnyTypeOf<[
                1DTensorOf<[F64]>,
                2DTensorOf<[F64]>
            ]>
        >:$samples
    );

    let assemblyFormat = [{
        $obs ( `shape` $dynamic_shape^ )?
        ( `in` `(` $in_data^ `:` type($in_data) `)` )?
        attr-dict ( `:` type($samples)^ )?
    }];

    let extraClassDeclaration = [{
        bool isBufferized() {
            return getResultTypes().empty();
        }
    }];

    let hasVerifier = 1;
}

def CountsOp : Measurement_Op<"counts", [AttrSizedOperandSegments, SameVariadicResultSize]> {
    let summary = "Compute sample counts for the given observable for the current state";
    let description = [{
        The `quantum.counts` operation represents the measurement process of sampling eigenvalues
        from an observable on the current quantum state and counting the frequency of each
        eigenvalue.
        The only SSA argument is an observable that must be defined by an operation in the local scope.
        from an observable on the current quantum state.
        The number of samples to draw is determined by the device shots argument in the device initialization operation in the local scope.

        Note that the "counts dictionary" is returned as two separate arrays of the same length, one
        array for the eigenvalues, and one for count of each eigenvalue. When operating in the
        computational basis, the "eigenvalues" are the possible bitstrings one could measure on the
        given qubits, encoded as (floating-point) integers.

        Example:

        ```mlir
        func.func @foo(%q0: !quantum.bit, %q1: !quantum.bit, %shots: i64)
        {
            quantum.device shots(%shots) ["rtd_lightning.so", "lightning.qubit", "{my_attr: my_attr_value}"]
            %obs = quantum.compbasis %q0, %q1 : !quantum.obs
            %counts = quantum.counts %obs : tensor<4xf64>, tensor<4xi64>

            %obs2 = quantum.pauli %q0[3], %q1[1] : !quantum.obs
            %counts2 = quantum.counts %obs2 : tensor<2xf64>, tensor<2xi64>

            func.return
        }
        ```
    }];

    let arguments = (ins
        ObservableType:$obs,
        Optional<I64>:$dynamic_shape,
        Optional<MemRefRankOf<[F64], [1]>>:$in_eigvals,
        Optional<MemRefRankOf<[I64], [1]>>:$in_counts
    );

    let results = (outs
        Optional<1DTensorOf<[F64]>>:$eigvals,
        Optional<1DTensorOf<[I64]>>:$counts
    );

    let assemblyFormat = [{
        $obs ( `shape` $dynamic_shape^ )?
        ( `in` `(` $in_eigvals^ `:` type($in_eigvals) `,` $in_counts `:` type($in_counts) `)` )?
        attr-dict ( `:` type($eigvals)^ `,` type($counts) )?
    }];

    let extraClassDeclaration = [{
        bool isBufferized() {
            return getResultTypes().empty();
        }
    }];

    let hasVerifier = 1;
}

def ExpvalOp : Measurement_Op<"expval"> {
    let summary = "Compute the expectation value of the given observable for the current state";
    let description = [{
        The `quantum.expval` operation represents the measurement process of computing the
        expectation value of an observable on the current quantum state. While this quantity can
        be computed analytically on simulators, for hardware execution or shot noise
        simulation, the shots attached to the device
        in the local scope is used.
        The only SSA argument is an observable that must be defined by an operation in the local
        scope.

        Example:

        ```mlir
        func.func @foo(%q: !quantum.bit)
        {
            %obs = quantum.namedobs %q[4] : !quantum.obs
            %expval = quantum.expval %obs : f64

            func.return
        }
        ```
    }];

    let arguments = (ins
        ObservableType:$obs
    );

    let results = (outs
        F64:$expval
    );

    let assemblyFormat = [{
        $obs attr-dict `:` type(results)
    }];

    let hasVerifier = 1;
}

def VarianceOp : Measurement_Op<"var"> {
    let summary = "Compute the variance of the given observable for the current state";
    let description = [{
        The `quantum.var` operation represents the measurement process of computing the variance of
        an observable on the current quantum state. While this quantity can be computed analytically on simulators, for hardware execution or shot noise
        simulation, the shots attached to the device
        in the local scope is used.
        The only SSA argument is an observable that must be defined by an operation in the local
        scope.

        Example:

        ```mlir
        func.func @foo(%q: !quantum.bit)
        {
            %obs = quantum.namedobs %q[4] : !quantum.obs
            %var = quantum.var %obs : f64

            func.return
        }
        ```
    }];

    let arguments = (ins
        ObservableType:$obs
    );

    let results = (outs
        F64:$variance
    );

    let assemblyFormat = [{
        $obs attr-dict `:` type(results)
    }];

    let hasVerifier = 1;
}

def ProbsOp : Measurement_Op<"probs", [AttrSizedOperandSegments]> {
    let summary = "Compute computational basis probabilities for the current state";
    let description = [{
        The `quantum.probs` operation represents the measurement process of computing probabilities
        for measurement outcomes in the computational basis for a set of qubits.
        Marginal probabilities are supported, that is the provided qubits do not need to make up the
        entire statevector.
        The result array contains one element for each possible bitstring, i.e. 2^n where n is the
        number of qubits.

        Example:

        ```mlir
        func.func @foo(%q0: !quantum.bit, %q1: !quantum.bit)
        {
            %probs = quantum.probs %q0, %q1 : tensor<4xf64>
            func.return
        }
        ```

        .. note::

            The optional operand ``state_in`` is only used after bufferization.
    }];

    let arguments = (ins
        ObservableType:$obs,
        Optional<I64>:$dynamic_shape,
        Optional<MemRefRankOf<[F64], [1]>>:$state_in
    );

    let results = (outs
        Optional<1DTensorOf<[F64]>>:$probabilities
    );

    let assemblyFormat = [{
        $obs ( `shape` $dynamic_shape^ )?
        ( `in` `(` $state_in^ `:` type($state_in) `)` )?
        attr-dict ( `:` type($probabilities)^ )?
    }];

    let extraClassDeclaration = [{
        bool isBufferized() {
            return getResultTypes().empty();
        }
    }];

    let hasVerifier = 1;
}

def StateOp : Measurement_Op<"state", [AttrSizedOperandSegments]> {
    let summary = "Return the current statevector";
    let description = [{
        The `quantum.state` operation represents the measurement process of returning the current
        statevector in the computational basis. Typically reserved for simulator devices, although
        in principle also achievable on hardware via tomography techniques.
        While marginal states are supported, the operation is only well-defined if the provided
        qubits are not entangled with the rest of the quantum state.
        The result array contains one (complex) element for each possible bitstring, i.e. 2^n where
        n is the number of qubits.

        Example:

        ```mlir
        func.func @foo(%q0: !quantum.bit, %q1: !quantum.bit)
        {
            %obs = quantum.compbasis qubits %q0, %q1 : !quantum.obs
            %state = quantum.state %obs : tensor<4xcomplex<f64>>
            func.return
        }
        ```
    }];

    let arguments = (ins
        ObservableType:$obs,
        Optional<I64>:$dynamic_shape,
        Optional<MemRefRankOf<[Complex<F64>], [1]>>:$state_in
    );

    let results = (outs
        Optional<1DTensorOf<[Complex<F64>]>> :$state
    );

    let extraClassDeclaration = [{
        bool isBufferized() {
            return getResultTypes().empty();
        }
    }];

    let assemblyFormat = [{
        $obs ( `shape` $dynamic_shape^ )?
        ( `in` `(` $state_in^ `:` type($state_in) `)` )?
        attr-dict ( `:` type($state)^ )?
    }];

    let hasVerifier = 1;
}


#endif // QUANTUM_OPS
