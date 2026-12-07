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

#ifndef QUANTUM_ATTR_DEFS
#define QUANTUM_ATTR_DEFS

include "mlir/IR/EnumAttr.td"

include "Quantum/IR/QuantumDialect.td"

//===----------------------------------------------------------------------===//
// Quantum dialect enums and attributes.
//===----------------------------------------------------------------------===//

def NamedObservable : I32EnumAttr<"NamedObservable",
    "Known named observables",
    [
        I32EnumAttrCase<"Identity", 0>,
        I32EnumAttrCase<"PauliX",   1>,
        I32EnumAttrCase<"PauliY",   2>,
        I32EnumAttrCase<"PauliZ",   3>,
        I32EnumAttrCase<"Hadamard", 4>,
    ]> {
    let cppNamespace = "catalyst::quantum";
    let genSpecializedAttr = 0;
}

def NamedObservableAttr : EnumAttr<QuantumDialect, NamedObservable, "named_observable">;

def PauliWord : TypedArrayAttrBase<StrAttr, "A product of Pauli operators, aka a Pauli word.">;

class DictValuesOfType<string attrCppType> : AttrConstraint<
    CPred<"::llvm::all_of("
            "::llvm::cast<::mlir::DictionaryAttr>($_self),"
            "[](::mlir::NamedAttribute na) {"
              "return ::llvm::isa<::mlir::" # attrCppType # ">(na.getValue());"
            "}"
          ")">,
    "dictionary with " # attrCppType # " values"
>;

def I64ArrayDictAttr : ConfinedAttr<DictionaryAttr, [DictValuesOfType<"DenseI64ArrayAttr">]>;

//===----------------------------------------------------------------------===//
// Operator signatures.
//===----------------------------------------------------------------------===//

def OpSignatureAttr : AttrDef<QuantumDialect, "OpSignature"> {
    let mnemonic = "op_signature";
    let summary = "The identity of an operator: its name and the abstract types of its arguments";
    let description = [{
        An operator signature names a frontend operator and the abstract types of its arguments:
        the types of its dynamic parameters, the number of wires in each wire argument, the values
        of its static arguments, and the modifiers applied to it. It is the compiler's form of a
        PennyLane signature, a fully abstract operator instance. Two operators have the same
        decomposition rules exactly when they have the same signature.

        Parameters keep their operand order, which is the order the operator's decomposition rules
        take them in. Wire arguments are kept in name order, which is the order rules take them in.
        A parameter may have several types, one for each leaf of a hybrid argument.

        Modifiers are part of the signature: `adjoint`, the number of control wires, and the number
        and type of the work wires available to the controls.

        The graph op id, the string identity used by the decomposition graph, is printed from the
        signature by `getGraphOpId`.

        Examples:

        ```mlir
        #quantum.op_signature<"RX", params = [0: f64], wires = [wires: 1]>
        #quantum.op_signature<"PauliRot", params = [theta: f64], wires = [wires: 3],
                              static = {pauli_word = "XYZ"}>
        #quantum.op_signature<"RX", params = [0: f64], wires = [wires: 1], adjoint, ctrls = 2,
                              zeroed_work_wires = 1>
        #quantum.op_signature<"MyOp", params = [angles: (f64, f64)], wires = [a: 1, b: 2], uid = 42>
        ```
    }];

    // `params` holds one array per parameter: its name followed by its types.
    // `wires` maps wire argument names to their number of wires.
    let parameters = (ins
        "mlir::StringAttr":$name,
        "mlir::ArrayAttr":$params,
        "mlir::DictionaryAttr":$wires,
        "mlir::DictionaryAttr":$staticData,
        "std::optional<uint64_t>":$uid,
        "bool":$adjoint,
        "unsigned":$numCtrls,
        "unsigned":$numWorkWires,
        "bool":$borrowedWorkWires
    );

    let builders = [
        AttrBuilder<(ins
            "llvm::StringRef":$name,
            "const ::catalyst::quantum::DynamicShape &":$params,
            "const ::catalyst::quantum::WireLens &":$wires,
            CArg<"mlir::DictionaryAttr", "{}">:$staticData,
            CArg<"std::optional<uint64_t>", "std::nullopt">:$uid,
            CArg<"::catalyst::quantum::OpModifiers", "{}">:$modifiers)>
    ];

    let hasCustomAssemblyFormat = 1;
    let genVerifyDecl = 1;

    let extraClassDeclaration = [{
        /// The parameters with their types, in operand order.
        ::catalyst::quantum::DynamicShape getDynamicShape() const;

        /// The wire arguments with their number of wires, in name order. Control wires and their
        /// work wires are modifiers, not wire arguments.
        ::catalyst::quantum::WireLens getWireLens() const;

        /// The total number of wires in the wire arguments.
        size_t getNumBaseWires() const;

        /// The modifiers applied to the operator.
        ::catalyst::quantum::OpModifiers getModifiers() const;

        /// This signature with `modifiers` in place of its own.
        OpSignatureAttr withModifiers(const ::catalyst::quantum::OpModifiers &modifiers) const;

        /// The signature of the unmodified operator.
        OpSignatureAttr getBase() const { return withModifiers({}); }

        /// The name with its modifiers, e.g. `2C(Adjoint(RX))`.
        std::string getModifiedName() const;

        /// The graph op id: the modified name, then the parameters, wire arguments and static data
        /// each sorted by name, then the UID, e.g. `2C(Adjoint(RX)){0:[f64]}{wires:1}{}`.
        std::string getGraphOpId() const;

        /// Parse a graph op id, or a gate name alone. The id keeps no operand order, so the
        /// parameters come out in name order. Returns null if `id` is malformed.
        static OpSignatureAttr parseGraphOpId(mlir::MLIRContext *context, llvm::StringRef id);
    }];
}

#endif // QUANTUM_ATTR_DEFS
