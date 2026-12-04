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

// RUN: quantum-opt --convert-quantum-to-llvm --split-input-file --verify-diagnostics %s | FileCheck %s --implicit-check-not=__catalyst__qis__SWAP

// Enable mutable inserts automatically. Release the old data handle with the temporary
// register, then continue using its former handle through the surviving data register.
// CHECK-LABEL: llvm.func @transfer_allocation
func.func @transfer_allocation(%data: !quantum.reg, %ancilla: !quantum.reg) {
    // CHECK: [[DATA_PTR:%.*]] = llvm.call @__catalyst__rt__array_get_element_ptr_1d(%arg0,
    // CHECK: [[DATA:%.*]] = llvm.load [[DATA_PTR]]
    %a = quantum.extract %data[0] : !quantum.reg -> !quantum.bit
    // CHECK: [[ANC_PTR:%.*]] = llvm.call @__catalyst__rt__array_get_element_ptr_1d(%arg1,
    // CHECK: [[ANC:%.*]] = llvm.load [[ANC_PTR]]
    %b = quantum.extract %ancilla[0] : !quantum.reg -> !quantum.bit
    %swap:2 = quantum.custom "SWAP"() %a, %b {catalyst.free_swap} : !quantum.bit, !quantum.bit
    // CHECK: llvm.call @__catalyst__rt__array_update_element_1d(%arg0, {{%.*}}, [[ANC]])
    %new_data = quantum.insert %data[0], %swap#0 : !quantum.reg, !quantum.bit
    // CHECK: llvm.call @__catalyst__rt__array_update_element_1d(%arg1, {{%.*}}, [[DATA]])
    %new_ancilla = quantum.insert %ancilla[0], %swap#1 : !quantum.reg, !quantum.bit
    // CHECK: llvm.call @__catalyst__rt__qubit_release_array(%arg1)
    quantum.dealloc %new_ancilla : !quantum.reg
    // CHECK: llvm.call @__catalyst__qis__PauliX([[ANC]],
    %out = quantum.custom "PauliX"() %swap#0 : !quantum.bit
    %final_data = quantum.insert %new_data[0], %out : !quantum.reg, !quantum.bit
    // CHECK: llvm.call @__catalyst__rt__qubit_release_array(%arg0)
    quantum.dealloc %final_data : !quantum.reg
    return
}

// -----

// CHECK-LABEL: llvm.func @individual_qubits
func.func @individual_qubits(%a: !quantum.bit, %b: !quantum.bit) -> !quantum.bit {
    %swap:2 = quantum.custom "SWAP"() %a, %b {catalyst.free_swap} : !quantum.bit, !quantum.bit
    // CHECK: llvm.call @__catalyst__rt__qubit_release(%arg0)
    quantum.dealloc_qb %swap#1 : !quantum.bit
    // CHECK: llvm.return %arg1
    return %swap#0 : !quantum.bit
}

// -----

// Ordinary modules retain the existing insert lowering.
// CHECK-LABEL: llvm.func @unchanged_register
func.func @unchanged_register(%reg: !quantum.reg, %q: !quantum.bit) -> !quantum.reg {
    // CHECK-NOT: array_update_element_1d
    %new_reg = quantum.insert %reg[0], %q : !quantum.reg, !quantum.bit
    // CHECK: llvm.return %arg0
    return %new_reg : !quantum.reg
}

// -----

// A sibling function can change physical order: guards must cover the whole module.
func.func @relabelled(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %swap:2 = quantum.custom "SWAP"() %lhs, %rhs {catalyst.free_swap} : !quantum.bit, !quantum.bit
    return %swap#0, %swap#1 : !quantum.bit, !quantum.bit
}
func.func @implicit_sibling(%reg: !quantum.reg, %out: memref<4xf64>) {
    // expected-error @+1 {{measurements without explicit wires are not supported with qubit relabelling in the same compiled module}}
    %obs = quantum.compbasis qreg %reg : !quantum.obs
    quantum.probs %obs in(%out : memref<4xf64>)
    return
}

// -----

// State uses physical order even when its observable lists explicit qubits.
func.func @relabelled(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %swap:2 = quantum.custom "SWAP"() %lhs, %rhs {catalyst.free_swap} : !quantum.bit, !quantum.bit
    return %swap#0, %swap#1 : !quantum.bit, !quantum.bit
}
func.func @state_sibling(%lhs: !quantum.bit, %rhs: !quantum.bit, %out: memref<4xcomplex<f64>>) {
    %obs = quantum.compbasis qubits %lhs, %rhs : !quantum.obs
    // expected-error @+1 {{state() is not supported with qubit relabelling in the same compiled module}}
    quantum.state %obs in(%out : memref<4xcomplex<f64>>)
    return
}
