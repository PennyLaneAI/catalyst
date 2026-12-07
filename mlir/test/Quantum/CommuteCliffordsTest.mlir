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

// RUN: quantum-opt --pass-pipeline="builtin.module(commute-cliffords)" --split-input-file -verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: @hadamard_rz
func.func @hadamard_rz(%q: !quantum.bit, %t: f64) -> !quantum.bit {
    // CHECK: [[rx:%.+]] = quantum.custom "RX"(%arg1) %arg0
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() [[rx]]
    // CHECK: return [[h]]
    %0 = quantum.custom "Hadamard"() %q : !quantum.bit
    %1 = quantum.custom "RZ"(%t) %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// CHECK-LABEL: @s_rx
func.func @s_rx(%q: !quantum.bit, %t: f64) -> !quantum.bit {
    // S^† X S = -Y
    // CHECK: [[neg:%.+]] = arith.negf %arg1
    // CHECK: [[ry:%.+]] = quantum.custom "RY"([[neg]]) %arg0
    // CHECK: [[s:%.+]] = quantum.custom "S"() [[ry]]
    // CHECK: return [[s]]
    %0 = quantum.custom "S"() %q : !quantum.bit
    %1 = quantum.custom "RX"(%t) %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// CHECK-LABEL: @s_adj_rx
func.func @s_adj_rx(%q: !quantum.bit, %t: f64) -> !quantum.bit {
    // S X S^† = Y
    // CHECK-NOT: arith.negf
    // CHECK: [[ry:%.+]] = quantum.custom "RY"(%arg1) %arg0
    // CHECK: [[s:%.+]] = quantum.custom "S"() [[ry]] adj
    // CHECK: return [[s]]
    %0 = quantum.custom "S"() %q adj : !quantum.bit
    %1 = quantum.custom "RX"(%t) %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// CHECK-LABEL: @paulix_rz_adjoint
func.func @paulix_rz_adjoint(%q: !quantum.bit, %t: f64) -> !quantum.bit {
    // CHECK: [[neg:%.+]] = arith.negf %arg1
    // CHECK: [[rz:%.+]] = quantum.custom "RZ"([[neg]]) %arg0 adj
    // CHECK: [[x:%.+]] = quantum.custom "PauliX"() [[rz]]
    // CHECK: return [[x]]
    %0 = quantum.custom "PauliX"() %q : !quantum.bit
    %1 = quantum.custom "RZ"(%t) %0 adj : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// CHECK-LABEL: @sx_rz
func.func @sx_rz(%q: !quantum.bit, %t: f64) -> !quantum.bit {
    // SX^† Z SX = Y
    // CHECK: [[ry:%.+]] = quantum.custom "RY"(%arg1) %arg0
    // CHECK: [[sx:%.+]] = quantum.custom "SX"() [[ry]]
    // CHECK: return [[sx]]
    %0 = quantum.custom "SX"() %q : !quantum.bit
    %1 = quantum.custom "RZ"(%t) %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// CHECK-LABEL: @chain_of_cliffords
func.func @chain_of_cliffords(%q: !quantum.bit, %t: f64) -> !quantum.bit {
    // The S is pushed first, after which the Hadamard can follow.
    // CHECK: [[rx:%.+]] = quantum.custom "RX"(%arg1) %arg0
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() [[rx]]
    // CHECK: [[s:%.+]] = quantum.custom "S"() [[h]]
    // CHECK: return [[s]]
    %0 = quantum.custom "Hadamard"() %q : !quantum.bit
    %1 = quantum.custom "S"() %0 : !quantum.bit
    %2 = quantum.custom "RZ"(%t) %1 : !quantum.bit
    return %2 : !quantum.bit
}

// -----

// CHECK-LABEL: @through_several_rotations
func.func @through_several_rotations(%q: !quantum.bit, %a: f64, %b: f64) -> !quantum.bit {
    // CHECK: [[rx:%.+]] = quantum.custom "RX"(%arg1) %arg0
    // CHECK: [[rz:%.+]] = quantum.custom "RZ"(%arg2) [[rx]]
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() [[rz]]
    // CHECK: return [[h]]
    %0 = quantum.custom "Hadamard"() %q : !quantum.bit
    %1 = quantum.custom "RZ"(%a) %0 : !quantum.bit
    %2 = quantum.custom "RX"(%b) %1 : !quantum.bit
    return %2 : !quantum.bit
}

// -----

// CHECK-LABEL: @hadamard_cnot_target
func.func @hadamard_cnot_target(%c: !quantum.bit, %t: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    // CHECK: [[cz:%.+]]:2 = quantum.custom "CZ"() %arg0, %arg1
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() [[cz]]#1
    // CHECK: return [[cz]]#0, [[h]]
    %0 = quantum.custom "Hadamard"() %t : !quantum.bit
    %1:2 = quantum.custom "CNOT"() %c, %0 : !quantum.bit, !quantum.bit
    return %1#0, %1#1 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @hadamard_cz_first_wire
func.func @hadamard_cz_first_wire(%a: !quantum.bit, %b: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    // The CNOT targets the Hadamard wire, so its operands are swapped.
    // CHECK: [[cnot:%.+]]:2 = quantum.custom "CNOT"() %arg1, %arg0
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() [[cnot]]#1
    // CHECK: return [[h]], [[cnot]]#0
    %0 = quantum.custom "Hadamard"() %a : !quantum.bit
    %1:2 = quantum.custom "CZ"() %0, %b : !quantum.bit, !quantum.bit
    return %1#0, %1#1 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @s_adj_cnot_target
func.func @s_adj_cnot_target(%c: !quantum.bit, %t: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    // CHECK: [[cy:%.+]]:2 = quantum.custom "CY"() %arg0, %arg1
    // CHECK: [[s:%.+]] = quantum.custom "S"() [[cy]]#1 adj
    // CHECK: return [[cy]]#0, [[s]]
    %0 = quantum.custom "S"() %t adj : !quantum.bit
    %1:2 = quantum.custom "CNOT"() %c, %0 : !quantum.bit, !quantum.bit
    return %1#0, %1#1 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @commute_through_cnot
func.func @commute_through_cnot(%c: !quantum.bit, %t: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    // CHECK: [[cnot:%.+]]:2 = quantum.custom "CNOT"() %arg0, %arg1
    // CHECK-DAG: [[s:%.+]] = quantum.custom "S"() [[cnot]]#0
    // CHECK-DAG: [[x:%.+]] = quantum.custom "PauliX"() [[cnot]]#1
    // CHECK: return [[s]], [[x]]
    %0 = quantum.custom "S"() %c : !quantum.bit
    %1 = quantum.custom "PauliX"() %t : !quantum.bit
    %2:2 = quantum.custom "CNOT"() %0, %1 : !quantum.bit, !quantum.bit
    return %2#0, %2#1 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @blocked_by_cnot_control
func.func @blocked_by_cnot_control(%c: !quantum.bit, %t: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    // Pushing X or H past a CNOT control would spawn gates on the target.
    // CHECK: [[x:%.+]] = quantum.custom "PauliX"() %arg0
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() [[x]]
    // CHECK: quantum.custom "CNOT"() [[h]], %arg1
    %0 = quantum.custom "PauliX"() %c : !quantum.bit
    %1 = quantum.custom "Hadamard"() %0 : !quantum.bit
    %2:2 = quantum.custom "CNOT"() %1, %t : !quantum.bit, !quantum.bit
    return %2#0, %2#1 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @swap
func.func @swap(%a: !quantum.bit, %b: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    // CHECK: [[swap:%.+]]:2 = quantum.custom "SWAP"() %arg0, %arg1
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() [[swap]]#1
    // CHECK: return [[swap]]#0, [[h]]
    %0 = quantum.custom "Hadamard"() %a : !quantum.bit
    %1:2 = quantum.custom "SWAP"() %0, %b : !quantum.bit, !quantum.bit
    return %1#0, %1#1 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @paulix_t
func.func @paulix_t(%q: !quantum.bit) -> !quantum.bit {
    // X T X = exp(i pi/4) T^†
    // CHECK: [[phase:%.+]] = arith.constant -0.78539816{{[0-9]*}} : f64
    // CHECK: quantum.gphase([[phase]])
    // CHECK: [[t:%.+]] = quantum.custom "T"() %arg0 adj
    // CHECK: [[x:%.+]] = quantum.custom "PauliX"() [[t]]
    // CHECK: return [[x]]
    %0 = quantum.custom "PauliX"() %q : !quantum.bit
    %1 = quantum.custom "T"() %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// CHECK-LABEL: @pauliy_phaseshift
func.func @pauliy_phaseshift(%q: !quantum.bit, %phi: f64) -> !quantum.bit {
    // Y P(phi) Y = exp(i phi) P(-phi)
    // CHECK: [[neg:%.+]] = arith.negf %arg1
    // CHECK: [[phase:%.+]] = arith.negf %arg1
    // CHECK: quantum.gphase([[phase]])
    // CHECK: [[p:%.+]] = quantum.custom "PhaseShift"([[neg]]) %arg0
    // CHECK: [[y:%.+]] = quantum.custom "PauliY"() [[p]]
    // CHECK: return [[y]]
    %0 = quantum.custom "PauliY"() %q : !quantum.bit
    %1 = quantum.custom "PhaseShift"(%phi) %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// CHECK-LABEL: @blocked_by_hadamard_t
func.func @blocked_by_hadamard_t(%q: !quantum.bit) -> !quantum.bit {
    // H T H is not a T gate, so the Hadamard stays.
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() %arg0
    // CHECK: quantum.custom "T"() [[h]]
    %0 = quantum.custom "Hadamard"() %q : !quantum.bit
    %1 = quantum.custom "T"() %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// CHECK-LABEL: @controlled_rotation
func.func @controlled_rotation(%c: !quantum.bit, %t: !quantum.bit, %theta: f64, %cv: i1) -> (!quantum.bit, !quantum.bit) {
    // A Z on a control commutes, a Hadamard on the target changes the axis.
    // CHECK: [[rx:%.+]], [[ctrl:%.+]] = quantum.custom "RX"(%arg2) %arg1 ctrls(%arg0) ctrlvals(%arg3)
    // CHECK-DAG: [[h:%.+]] = quantum.custom "Hadamard"() [[rx]]
    // CHECK-DAG: [[z:%.+]] = quantum.custom "PauliZ"() [[ctrl]]
    // CHECK: return [[z]], [[h]]
    %0 = quantum.custom "PauliZ"() %c : !quantum.bit
    %1 = quantum.custom "Hadamard"() %t : !quantum.bit
    %2:2 = quantum.custom "RZ"(%theta) %1 ctrls(%0) ctrlvals(%cv) : !quantum.bit ctrls !quantum.bit
    return %2#1, %2#0 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @multirz
func.func @multirz(%a: !quantum.bit, %b: !quantum.bit, %theta: f64) -> (!quantum.bit, !quantum.bit) {
    // CHECK: [[neg:%.+]] = arith.negf %arg2
    // CHECK: [[mrz:%.+]]:2 = quantum.multirz([[neg]]) %arg0, %arg1
    // CHECK: [[x:%.+]] = quantum.custom "PauliX"() [[mrz]]#1
    // CHECK: return [[mrz]]#0, [[x]]
    %0 = quantum.custom "PauliX"() %b : !quantum.bit
    %1:2 = quantum.multirz(%theta) %a, %0 : !quantum.bit, !quantum.bit
    return %1#0, %1#1 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @paulirot
func.func @paulirot(%a: !quantum.bit, %b: !quantum.bit, %theta: f64) -> (!quantum.bit, !quantum.bit) {
    // CHECK: [[pr:%.+]]:2 = quantum.paulirot ["Z", "Z"](%arg2) %arg0, %arg1
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() [[pr]]#0
    // CHECK: return [[h]], [[pr]]#1
    %0 = quantum.custom "Hadamard"() %a : !quantum.bit
    %1:2 = quantum.paulirot ["X", "Z"](%theta) %0, %b : !quantum.bit, !quantum.bit
    return %1#0, %1#1 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @stops_at_measurement
func.func @stops_at_measurement(%q: !quantum.bit) -> (i1, !quantum.bit) {
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() %arg0
    // CHECK: quantum.measure [[h]]
    %0 = quantum.custom "Hadamard"() %q : !quantum.bit
    %m, %1 = quantum.measure %0 : i1, !quantum.bit
    return %m, %1 : i1, !quantum.bit
}

// -----

// CHECK-LABEL: @stops_at_region_boundary
func.func @stops_at_region_boundary(%q: !quantum.bit, %t: f64) -> !quantum.bit {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    // CHECK: [[h:%.+]] = quantum.custom "Hadamard"() %arg0
    // CHECK: scf.for {{.*}} iter_args({{%.+}} = [[h]])
    // CHECK:   quantum.custom "RZ"
    %0 = quantum.custom "Hadamard"() %q : !quantum.bit
    %1 = scf.for %i = %c0 to %c4 step %c1 iter_args(%arg = %0) -> !quantum.bit {
        %2 = quantum.custom "RZ"(%t) %arg : !quantum.bit
        scf.yield %2 : !quantum.bit
    }
    return %1 : !quantum.bit
}
