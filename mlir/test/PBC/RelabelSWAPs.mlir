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

// RUN: split-file %s %t
// RUN: quantum-opt --to-ppr --split-input-file %t/conversion.mlir | FileCheck %s --check-prefix=CONVERT
// RUN: quantum-opt --ppm-compilation --split-input-file %t/conversion.mlir | FileCheck %s --check-prefix=CONVERT
// RUN: quantum-opt --partition-layers --split-input-file %t/layers.mlir | FileCheck %s --check-prefix=LAYER
// RUN: quantum-opt --partition-layers=disjoint-qubit --split-input-file %t/layers.mlir | FileCheck %s --check-prefix=LAYER
// RUN: quantum-opt --resource-analysis=output-json --split-input-file %t/layers.mlir | FileCheck %s --check-prefixes=DEPTH,IR
// RUN: quantum-opt --resource-analysis=output-json %t/resource_controls.mlir -o /dev/null | FileCheck %s --check-prefix=CONTROL

//--- conversion.mlir
// Keep logical outputs through PBC conversion and release the temporary register.
// CONVERT-LABEL: @allocated_exchange
func.func @allocated_exchange() -> i1 {
    // CONVERT: [[DATA:%.+]] = quantum.alloc( 2)
    %data = quantum.alloc(2) : !quantum.reg
    %q0 = quantum.extract %data[0] : !quantum.reg -> !quantum.bit
    %q1 = quantum.extract %data[1] : !quantum.reg -> !quantum.bit
    // CONVERT: [[AUX:%.+]] = quantum.alloc( 1)
    %aux = quantum.alloc(1) : !quantum.reg
    %a = quantum.extract %aux[0] : !quantum.reg -> !quantum.bit
    // CONVERT: [[M:%.+]], [[POST:%.+]]:2 = pbc.ppm ["X", "Z"]
    %m, %post:2 = pbc.ppm ["X", "Z"] %q0, %a : i1, !quantum.bit, !quantum.bit
    // CONVERT: [[SWAP:%.+]]:2 = quantum.custom "SWAP"() [[POST]]#1, [[POST]]#0 {catalyst.free_swap}
    %swap:2 = quantum.custom "SWAP"() %post#1, %post#0 : !quantum.bit, !quantum.bit
    // CONVERT: [[RELEASE:%.+]] = quantum.insert [[AUX]][ 0], [[SWAP]]#0
    %release = quantum.insert %aux[0], %swap#0 : !quantum.reg, !quantum.bit
    // CONVERT: quantum.dealloc [[RELEASE]]
    quantum.dealloc %release : !quantum.reg
    // CONVERT: [[RESULT:%.+]], [[Q0:%.+]] = pbc.ppm ["Z"] [[SWAP]]#1
    %result, %q0out = quantum.measure %swap#1 : i1, !quantum.bit
    // CONVERT: quantum.insert [[DATA]][ 0], [[Q0]]
    %data0 = quantum.insert %data[0], %q0out : !quantum.reg, !quantum.bit
    %data1 = quantum.insert %data0[1], %q1 : !quantum.reg, !quantum.bit
    quantum.dealloc %data1 : !quantum.reg
    // CONVERT: return [[RESULT]]
    return %result : i1
}

// -----

// Conversion also marks a self-adjoint SWAP inside dynamic control flow.
// CONVERT-LABEL: @loop_exchange
func.func @loop_exchange(%q0: !quantum.bit, %q1: !quantum.bit, %n: index) -> (!quantum.bit, !quantum.bit) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %out:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %q0, %b = %q1) -> (!quantum.bit, !quantum.bit) {
        // CONVERT: [[SWAP:%.+]]:2 = quantum.custom "SWAP"() {{.*}} adj {catalyst.free_swap}
        %swap:2 = quantum.custom "SWAP"() %a, %b adj : !quantum.bit, !quantum.bit
        // CONVERT: scf.yield [[SWAP]]#0, [[SWAP]]#1
        scf.yield %swap#0, %swap#1 : !quantum.bit, !quantum.bit
    }
    return %out#0, %out#1 : !quantum.bit, !quantum.bit
}

//--- layers.mlir
// Layer construction preserves SSA dependencies; depth analysis follows the crossed resources.
// LAYER-LABEL: @disjoint_after_relabel
// LAYER: [[FIRST:%[^ ]+]] = pbc.layer
// LAYER: pbc.ppr ["X"]
// LAYER: [[SWAP:%.+]]:2 = quantum.custom "SWAP"() [[FIRST]], %arg1 {catalyst.free_swap}
// LAYER: [[SECOND:%[^ ]+]] = pbc.layer({{.*}} = [[SWAP]]#0)
// LAYER: pbc.ppr ["Z"]
// LAYER: return [[SECOND]], [[SWAP]]#1
// DEPTH-LABEL: "disjoint_after_relabel"
// DEPTH: "any_commuting_depth": 1
// DEPTH: "qubit_disjoint_depth": 1
// DEPTH: "PPR-pi/4": 2
// Analysis must not resolve the exchange in the original IR.
// IR-LABEL: @disjoint_after_relabel
// IR: quantum.custom "SWAP"() {{.*}} {catalyst.free_swap}
func.func @disjoint_after_relabel(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %x = pbc.ppr ["X"](4) %lhs : !quantum.bit
    %swap:2 = quantum.custom "SWAP"() %x, %rhs {catalyst.free_swap} : !quantum.bit, !quantum.bit
    %z = pbc.ppr ["Z"](4) %swap#0 : !quantum.bit
    return %z, %swap#1 : !quantum.bit, !quantum.bit
}

// -----

// Noncommuting rotations on the same resource require two layers after relabelling.
// DEPTH-LABEL: "same_qubit_after_relabel"
// DEPTH: "any_commuting_depth": 2
// DEPTH: "qubit_disjoint_depth": 2
// DEPTH: "PPR-pi/4": 2
func.func @same_qubit_after_relabel(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %x = pbc.ppr ["X"](4) %lhs : !quantum.bit
    %swap:2 = quantum.custom "SWAP"() %x, %rhs {catalyst.free_swap} : !quantum.bit, !quantum.bit
    %z = pbc.ppr ["Z"](4) %swap#1 : !quantum.bit
    return %swap#0, %z : !quantum.bit, !quantum.bit
}

// -----

// Commuting rotations may share a commuting layer but require two disjoint layers.
// DEPTH-LABEL: "commuting_after_relabel"
// DEPTH: "any_commuting_depth": 1
// DEPTH: "qubit_disjoint_depth": 2
// DEPTH: "PPR-pi/4": 2
func.func @commuting_after_relabel(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %z0 = pbc.ppr ["Z"](4) %lhs : !quantum.bit
    %swap:2 = quantum.custom "SWAP"() %z0, %rhs {catalyst.free_swap} : !quantum.bit, !quantum.bit
    %z1 = pbc.ppr ["Z"](4) %swap#1 : !quantum.bit
    return %swap#0, %z1 : !quantum.bit, !quantum.bit
}

// -----

// An unrelated rotation must not move the first layer past a SWAP consuming its output.
// LAYER-LABEL: @unrelated_after_relabel
// LAYER: [[FIRST:%[^ ]+]] = pbc.layer
// LAYER: pbc.ppr ["X"]
// LAYER: [[SWAP:%.+]]:2 = quantum.custom "SWAP"() [[FIRST]], %arg1 {catalyst.free_swap}
// LAYER: [[SECOND:%[^ ]+]] = pbc.layer({{.*}} = %arg2)
// LAYER: pbc.ppr ["Z"]
// LAYER: return [[SWAP]]#0, [[SWAP]]#1, [[SECOND]]
func.func @unrelated_after_relabel(%lhs: !quantum.bit, %rhs: !quantum.bit, %third: !quantum.bit)
    -> (!quantum.bit, !quantum.bit, !quantum.bit) {
    %x = pbc.ppr ["X"](4) %lhs : !quantum.bit
    %swap:2 = quantum.custom "SWAP"() %x, %rhs {catalyst.free_swap} : !quantum.bit, !quantum.bit
    %z = pbc.ppr ["Z"](4) %third : !quantum.bit
    return %swap#0, %swap#1, %z : !quantum.bit, !quantum.bit, !quantum.bit
}

// -----

// A trailing SWAP flushes the pending layer without creating an empty layer.
// LAYER-LABEL: @trailing_relabel
// LAYER: [[FIRST:%[^ ]+]] = pbc.layer
// LAYER: [[SWAP:%.+]]:2 = quantum.custom "SWAP"() [[FIRST]], %arg1 {catalyst.free_swap}
// LAYER-NOT: pbc.layer
// LAYER: return [[SWAP]]#0, [[SWAP]]#1
func.func @trailing_relabel(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %x = pbc.ppr ["X"](4) %lhs : !quantum.bit
    %swap:2 = quantum.custom "SWAP"() %x, %rhs {catalyst.free_swap} : !quantum.bit, !quantum.bit
    return %swap#0, %swap#1 : !quantum.bit, !quantum.bit
}

//--- resource_controls.mlir
// A shared marked helper is free only in its unconditional call context.
// CONTROL-LABEL: "1C_exchange": {
// CONTROL: "quantum_operations": {
// CONTROL-NEXT: "3": {
// CONTROL-NEXT: "1C(SWAP)": 1
// CONTROL-LABEL: "exchange": {
// CONTROL: "quantum_operations": {}
func.func @controlled_call(%lhs: !quantum.bit, %rhs: !quantum.bit, %ctrl: !quantum.bit)
    -> (!quantum.bit, !quantum.bit, !quantum.bit) attributes {quantum.node} {
    %plain:2 = func.call @exchange(%lhs, %rhs) : (!quantum.bit, !quantum.bit) -> (!quantum.bit, !quantum.bit)
    %true = arith.constant true
    %out_ctrl, %out:2 = quantum.ctrl(%ctrl) ctrlvals(%true) (%plain#0, %plain#1) : !quantum.bit -> !quantum.bit, !quantum.bit {
    ^bb0(%a: !quantum.bit, %b: !quantum.bit):
        %swap:2 = func.call @exchange(%a, %b) : (!quantum.bit, !quantum.bit) -> (!quantum.bit, !quantum.bit)
        quantum.yield %swap#0, %swap#1 : !quantum.bit, !quantum.bit
    }
    return %out#0, %out#1, %out_ctrl : !quantum.bit, !quantum.bit, !quantum.bit
}
func.func private @exchange(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %swap:2 = quantum.custom "SWAP"() %lhs, %rhs {catalyst.free_swap} : !quantum.bit, !quantum.bit
    return %swap#0, %swap#1 : !quantum.bit, !quantum.bit
}
