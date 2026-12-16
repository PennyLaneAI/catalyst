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

// RUN: quantum-opt --to-ppr --split-input-file -verify-diagnostics %s | FileCheck %s

func.func @test_clifford_t_to_ppr(%q1 : !quantum.bit, %q2 : !quantum.bit){
    // pi / 4 = 0.78539816
    // pi / 8 = 826990
    // CHECK-NOT: quantum.custom
    // CHECK: ([[q1:%.+]]: !quantum.bit, [[q2:%.+]]: !quantum.bit)
    // CHECK: [[C2:%.+]] = arith.constant 0.785
    // CHECK: [[C:%.+]] = arith.constant -0.392
    // CHECK: [[C0:%.+]] = arith.constant -0.785
    // CHECK: [[C1:%.+]] = arith.constant -1.570
    // CHECK: quantum.gphase([[C1]])
    // CHECK: [[q1_0_0:%.+]] = pbc.ppr ["Y"](4) [[q1]]
    // CHECK: [[q1_0_1:%.+]] = pbc.ppr ["X"](2) [[q1_0_0]]
    // CHECK: quantum.gphase([[C0]])
    // CHECK: [[q1_1:%.+]] = pbc.ppr ["Z"](4) [[q1_0_1]]
    // CHECK: quantum.gphase([[C]])
    // CHECK: [[q1_2:%.+]] = pbc.ppr ["Z"](8) [[q1_1]]
    // CHECK: quantum.gphase([[C2]])
    // CHECK: [[q1_3:%.+]]:2 = pbc.ppr ["Z", "X"](4) [[q1_2]], [[q2]]
    %q1_0 = quantum.custom "H"() %q1 : !quantum.bit
    %q1_1 = quantum.custom "S"() %q1_0 : !quantum.bit
    %q1_2 = quantum.custom "T"() %q1_1 : !quantum.bit
    %q1_3:2 = quantum.custom "CNOT"() %q1_2, %q2 : !quantum.bit, !quantum.bit
    // CHECK: [[q1_4:%.+]] = pbc.ppr ["Z"](-4) [[q1_3]]#0
    // CHECK: [[q1_5:%.+]] = pbc.ppr ["X"](-4) [[q1_3]]#1
    // CHECK-NOT: quantum.custom
    // CHECK: return
    func.return
}

// -----

func.func @test_cz_to_ppr(%q1 : !quantum.bit, %q2 : !quantum.bit){
    // CHECK-NOT: quantum.custom
    // CHECK: quantum.gphase
    // CHECK: [[q1_3:%.+]]:2 = pbc.ppr ["Z", "Z"](4) [[q1:%.+]], [[q2:%.+]]
    %q1_3:2 = quantum.custom "CZ"() %q1, %q2 : !quantum.bit, !quantum.bit
    // CHECK: [[q1_4:%.+]] = pbc.ppr ["Z"](-4) [[q1_3]]#0
    // CHECK: [[q1_5:%.+]] = pbc.ppr ["Z"](-4) [[q1_3]]#1
    // CHECK-NOT: quantum.custom
    // CHECK: return
    func.return
}

// -----

func.func @test_cy_to_ppr(%q1 : !quantum.bit, %q2 : !quantum.bit){
    // CHECK-NOT: quantum.custom
    // CHECK: [[PHASE:%.+]] = arith.constant 0.785
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[q1_3:%.+]]:2 = pbc.ppr ["Z", "Y"](4) [[q1:%.+]], [[q2:%.+]]
    %q1_3:2 = quantum.custom "CY"() %q1, %q2 : !quantum.bit, !quantum.bit
    // CHECK: [[q1_4:%.+]] = pbc.ppr ["Z"](-4) [[q1_3]]#0
    // CHECK: [[q1_5:%.+]] = pbc.ppr ["Y"](-4) [[q1_3]]#1
    // CHECK-NOT: quantum.custom
    // CHECK: return
    func.return
}

// -----

func.func public @test_clifford_t_to_ppr_1() -> (tensor<i1>, tensor<i1>) {
    // CHECK: [[C2:%.+]] = arith.constant 0.785
    // CHECK: [[C:%.+]] = arith.constant -0.392
    // CHECK: [[C0:%.+]] = arith.constant -1.570
    // CHECK: [[C1:%.+]] = arith.constant -0.785
    // CHECK: [[q0:%.+]] = quantum.alloc( 2) : !quantum.reg
    %0 = quantum.alloc( 2) : !quantum.reg
    // CHECK: [[q1_0:%.+]] = quantum.extract [[q0]][ 1]
    %1 = quantum.extract %0[ 1] : !quantum.reg -> !quantum.bit
    // CHECK: quantum.gphase([[C1]])
    // CHECK: [[q1_1:%.+]] = pbc.ppr ["Z"](4) [[q1_0]]
    %out_qubits = quantum.custom "S"() %1 : !quantum.bit
    // CHECK: [[q0_0:%.+]] = quantum.extract [[q0]][ 0]
    %2 = quantum.extract %0[ 0] : !quantum.reg -> !quantum.bit
    // CHECK: quantum.gphase([[C0]])
    // CHECK: [[q0_1_0:%.+]] = pbc.ppr ["Y"](4) [[q0_0]]
    // CHECK: [[q0_1_1:%.+]] = pbc.ppr ["X"](2) [[q0_1_0]]
    %out_qubits_0 = quantum.custom "Hadamard"() %2 : !quantum.bit
    // CHECK: quantum.gphase([[C]])
    // CHECK: [[q0_2:%.+]] = pbc.ppr ["Z"](8) [[q0_1_1]]
    %out_qubits_1 = quantum.custom "T"() %out_qubits_0 : !quantum.bit
    // CHECK: quantum.gphase([[C2]])
    // CHECK: [[q_3:%.+]]:2 = pbc.ppr ["Z", "X"](4) [[q0_2]], [[q1_1]]
    // CHECK: [[q_4:%.+]] = pbc.ppr ["Z"](-4) [[q_3]]#0
    // CHECK: [[q_5:%.+]] = pbc.ppr ["X"](-4) [[q_3]]#1
    %out_qubits_2:2 = quantum.custom "CNOT"() %out_qubits_1, %out_qubits : !quantum.bit, !quantum.bit

    // CHECK: [[mres_0:%.+]], [[q0_4:%.+]] = pbc.ppm ["Z"] [[q_4]]
    // CHECK: [[tensor_0:%.+]] = tensor.from_elements [[mres_0]] : tensor<i1>
    %mres_0, %out_qubit_0 = quantum.measure %out_qubits_2#0 : i1, !quantum.bit
    %from_elements_0 = tensor.from_elements %mres_0 : tensor<i1>

    // CHECK: [[mres_1:%.+]], [[q0_5:%.+]] = pbc.ppm ["Z"] [[q_5]]
    // CHECK: [[tensor_1:%.+]] = tensor.from_elements [[mres_1]] : tensor<i1>
    %mres_1, %out_qubit_1 = quantum.measure %out_qubits_2#1 : i1, !quantum.bit
    %from_elements_1 = tensor.from_elements %mres_1 : tensor<i1>

    %3 = quantum.insert %0[ 0], %out_qubit_0 : !quantum.reg, !quantum.bit
    %4 = quantum.insert %3[ 1], %out_qubit_1 : !quantum.reg, !quantum.bit
    quantum.dealloc %4 : !quantum.reg
    // CHECK: return [[tensor_0]], [[tensor_1]] : tensor<i1>, tensor<i1>
    return %from_elements_0, %from_elements_1 : tensor<i1>, tensor<i1>
}

// -----

func.func @test_clifford_t_to_ppr_2(%q1 : !quantum.bit, %q2 : !quantum.bit) {
    // expected-error @+1 {{failed to legalize operation 'quantum.custom' that was explicitly marked illegal}}
    %0 = quantum.custom "SOME_UNKNOWN_GATE"() %q1 : !quantum.bit // expected-error @+0 {{Unsupported gate for PBC conversion. Supported gates: }}
    %1 = quantum.custom "S"() %0 : !quantum.bit
    %2 = quantum.custom "T"() %1 : !quantum.bit
    %3:2 = quantum.custom "CNOT"() %2, %q2 : !quantum.bit, !quantum.bit
    func.return
}

// -----

func.func @test_controlled_gate_to_ppr_unsupported(%q0 : !quantum.bit, %q1 : !quantum.bit,
                                                   %ctrlval : i1) {
    %theta_t = stablehlo.constant dense<0.42> : tensor<f64>
    %theta = tensor.extract %theta_t[] : tensor<f64>
    // expected-error @+1 {{failed to legalize operation 'quantum.custom' that was explicitly marked illegal}}
    %out_q, %out_ctrl = quantum.custom "RX"(%theta) %q0 ctrls (%q1) ctrlvals (%ctrlval) : !quantum.bit ctrls !quantum.bit // expected-error @+0 {{Unsupported controlled gate. Supported gates: }}
    func.return
}

// -----

func.func @test_unsupported_operation_to_ppr(%q : !quantum.bit,
                                            %u : memref<2x2xcomplex<f64>>) {
    // expected-error @+1 {{failed to legalize operation 'quantum.unitary' that was explicitly marked illegal}}
    %out = quantum.unitary(%u : memref<2x2xcomplex<f64>>) %q : !quantum.bit // expected-error @+0 {{Unsupported operation for PBC conversion. Supported gates: }}
    func.return
}

// -----

func.func @test_clifford_t_to_ppr_3(%q1 : !quantum.bit, %q2 : !quantum.bit) {
    %0 = quantum.custom "PauliX"() %q1 : !quantum.bit
    %1 = quantum.custom "PauliY"() %0 : !quantum.bit
    %2 = quantum.custom "PauliZ"() %1 : !quantum.bit
    %3 = quantum.custom "S"() %2 {adjoint} : !quantum.bit
    %4 = quantum.custom "T"() %3 adj : !quantum.bit

    // CHECK: pbc.ppr ["X"](2)
    // CHECK: pbc.ppr ["Y"](2)
    // CHECK: pbc.ppr ["Z"](2)
    // CHECK: pbc.ppr ["Z"](-4)
    // CHECK: pbc.ppr ["Z"](-8)
    func.return
}

// -----

// The global phase of an adjoint gate is the negation of the non-adjoint phase.

// CHECK-LABEL: func.func @test_adjoint_s_global_phase
func.func @test_adjoint_s_global_phase(%q0 : !quantum.bit) {
    // CHECK: [[PHASE:%.+]] = arith.constant 0.785
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: pbc.ppr ["Z"](-4)
    %0 = quantum.custom "S"() %q0 adj : !quantum.bit
    func.return
}

// CHECK-LABEL: func.func @test_sx
func.func @test_sx(%q0 : !quantum.bit) -> !quantum.bit {
    // CHECK: [[PHASE:%.+]] = arith.constant -0.785
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[Q1:%.+]] = pbc.ppr ["X"](4) %arg0
    // CHECK: return [[Q1]]
    %0 = quantum.custom "SX"() %q0 : !quantum.bit
    func.return %0 : !quantum.bit
}

// CHECK-LABEL: func.func @test_adjoint_sx
func.func @test_adjoint_sx(%q0 : !quantum.bit) -> !quantum.bit {
    // CHECK: [[PHASE:%.+]] = arith.constant 0.785
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[Q1:%.+]] = pbc.ppr ["X"](-4) %arg0
    // CHECK: return [[Q1]]
    %0 = quantum.custom "SX"() %q0 adj : !quantum.bit
    func.return %0 : !quantum.bit
}

// CHECK-LABEL: func.func @test_adjoint_cnot_global_phase
func.func @test_adjoint_cnot_global_phase(%q0 : !quantum.bit, %q1 : !quantum.bit) {
    // CHECK: [[PHASE:%.+]] = arith.constant -0.785
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: pbc.ppr ["Z", "X"](-4)
    %0:2 = quantum.custom "CNOT"() %q0, %q1 adj : !quantum.bit, !quantum.bit
    func.return
}

// The PPRs of an adjoint gate are applied in reverse order.

// CHECK-LABEL: func.func @test_adjoint_hadamard
func.func @test_adjoint_hadamard(%q0 : !quantum.bit) -> !quantum.bit {
    // CHECK: [[PHASE:%.+]] = arith.constant 1.570
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[Q1:%.+]] = pbc.ppr ["X"](-2) %arg0
    // CHECK: [[Q2:%.+]] = pbc.ppr ["Y"](-4) [[Q1]]
    // CHECK: return [[Q2]]
    %0 = quantum.custom "Hadamard"() %q0 adj : !quantum.bit
    func.return %0 : !quantum.bit
}

// -----

func.func @test_standard_pauli_rot_to_ppr(%q1 : !quantum.bit){
    %cst = stablehlo.constant dense<3.1415926535897931> : tensor<f64>
    %extracted = tensor.extract %cst[] : tensor<f64>
    %out_qubits = quantum.paulirot ["Z"](%extracted) %q1 : !quantum.bit
    func.return
    // CHECK-NOT: quantum.gphase
    // CHECK: pbc.ppr ["Z"](2)
}

// -----

func.func @test_arbitrary_pauli_rot_to_ppr(%q1 : !quantum.bit){
    %cst = stablehlo.constant dense<0.42> : tensor<f64>
    %extracted = tensor.extract %cst[] : tensor<f64>
    %out_qubits = quantum.paulirot ["Z"](%extracted) %q1 : !quantum.bit
    func.return

    // CHECK: [[div:%.+]] = arith.constant 2.100000e-01 : f64
    // CHECK: [[q0:%.+]] = pbc.ppr.arbitrary ["Z"]([[div]])
}

// -----

func.func @test_dynamic_pauli_rot_to_ppr(%q1 : !quantum.bit, %arg0 : tensor<f64>){
    %extracted = tensor.extract %arg0[] : tensor<f64>
    %out_qubits_4 = quantum.paulirot ["Z"](%extracted) %q1 : !quantum.bit
    func.return

    // CHECK: [[cst:%.+]] = arith.constant 2.000000e+00 : f64
    // CHECK: [[extracted:%.+]] = tensor.extract
    // CHECK: [[div:%.+]] = arith.divf [[extracted]], [[cst]] : f64
    // CHECK: [[q0:%.+]] = pbc.ppr.arbitrary ["Z"]([[div]])
}

// -----

func.func @test_arbitrary_pauli_rot_to_ppr_2(%q1 : !quantum.bit, %q2 : !quantum.bit){
    %cst = stablehlo.constant dense<0.42> : tensor<f64>
    %extracted = tensor.extract %cst[] : tensor<f64>
    %out_qubits:2 = quantum.paulirot ["I", "I"](%extracted) %q1, %q2: !quantum.bit, !quantum.bit
    // CHECK-NOT: quantum.paulirot
    // CHECK-NOT: pbc.ppr.arbitrary
    func.return
}

// -----

// CHECK-LABEL: @test_identity_to_ppr
func.func @test_identity_to_ppr(%q1 : !quantum.bit) -> !quantum.bit {
    // CHECK-NOT: pbc.ppr
    // CHECK-NOT: quantum.gphase
    %0 = quantum.custom "Identity"() %q1 : !quantum.bit
    func.return %0 : !quantum.bit
}

// -----

func.func @test_parametrized_gate_fixed_angles_to_ppr(%q0 : !quantum.bit, %q1 : !quantum.bit,%q2 : !quantum.bit) -> (!quantum.bit, !quantum.bit, !quantum.bit) {
    %cst = stablehlo.constant dense<3.1415926535897931> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    %rx = quantum.custom "RX"(%theta) %q0 : !quantum.bit
    %ry = quantum.custom "RY"(%theta) %rx : !quantum.bit
    %rz = quantum.custom "RZ"(%theta) %ry : !quantum.bit
    %xx:2 = quantum.custom "IsingXX"(%theta) %rz, %q1 : !quantum.bit, !quantum.bit
    %yy:2 = quantum.custom "IsingYY"(%theta) %xx#0, %xx#1 : !quantum.bit, !quantum.bit
    %zz:2 = quantum.custom "IsingZZ"(%theta) %yy#0, %yy#1 : !quantum.bit, !quantum.bit
    %mrz:3 = quantum.multirz(%theta) %zz#0, %zz#1, %q2 : !quantum.bit, !quantum.bit, !quantum.bit
    func.return %mrz#0, %mrz#1, %mrz#2 : !quantum.bit, !quantum.bit, !quantum.bit

    // CHECK-NOT: quantum.custom
    // CHECK: [[RX:%.+]] = pbc.ppr ["X"](2) [[q0:%.+]]
    // CHECK: [[RY:%.+]] = pbc.ppr ["Y"](2) [[RX]]
    // CHECK: [[RZ:%.+]] = pbc.ppr ["Z"](2) [[RY]]
    // CHECK: [[XX:%.+]]:2 = pbc.ppr ["X", "X"](2) [[RZ]], [[q1:%.+]]
    // CHECK: [[YY:%.+]]:2 = pbc.ppr ["Y", "Y"](2) [[XX]]#0, [[XX]]#1
    // CHECK: [[ZZ:%.+]]:2 = pbc.ppr ["Z", "Z"](2) [[YY]]#0, [[YY]]#1
    // CHECK: [[MRZ:%.+]]:3 = pbc.ppr ["Z", "Z", "Z"](2) [[ZZ]]#0, [[ZZ]]#1, [[q2:%.+]]
}

// -----

func.func @test_parametrized_gate_arbitrary_angles_to_ppr(%q0 : !quantum.bit, %q1 : !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %cst = stablehlo.constant dense<0.42> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    %rx = quantum.custom "RX"(%theta) %q0 {adjoint} : !quantum.bit
    %ry = quantum.custom "RY"(%theta) %rx : !quantum.bit
    %rz = quantum.custom "RZ"(%theta) %ry : !quantum.bit
    %xx:2 = quantum.custom "IsingXX"(%theta) %rz, %q1 : !quantum.bit, !quantum.bit
    %yy:2 = quantum.custom "IsingYY"(%theta) %xx#0, %xx#1 : !quantum.bit, !quantum.bit
    %zz:2 = quantum.custom "IsingZZ"(%theta) %yy#0, %yy#1 : !quantum.bit, !quantum.bit
    %mrz:2 = quantum.multirz(%theta) %zz#0, %zz#1 : !quantum.bit, !quantum.bit
    func.return %mrz#0, %mrz#1 : !quantum.bit, !quantum.bit

    // CHECK-DAG: [[NEG:%.+]] = arith.constant -2.100000e-01 : f64
    // CHECK-DAG: [[POS:%.+]] = arith.constant 2.100000e-01 : f64
    // CHECK: [[RX:%.+]] = pbc.ppr.arbitrary ["X"]([[NEG]]) [[q0:%.+]]
    // CHECK: [[RY:%.+]] = pbc.ppr.arbitrary ["Y"]([[POS]]) [[RX]]
    // CHECK: [[RZ:%.+]] = pbc.ppr.arbitrary ["Z"]([[POS]]) [[RY]]
    // CHECK: [[XX:%.+]]:2 = pbc.ppr.arbitrary ["X", "X"]([[POS]]) [[RZ]], [[q1:%.+]]
    // CHECK: [[YY:%.+]]:2 = pbc.ppr.arbitrary ["Y", "Y"]([[POS]]) [[XX]]#0, [[XX]]#1
    // CHECK: [[ZZ:%.+]]:2 = pbc.ppr.arbitrary ["Z", "Z"]([[POS]]) [[YY]]#0, [[YY]]#1
    // CHECK: [[MRZ:%.+]]:2 = pbc.ppr.arbitrary ["Z", "Z"]([[POS]]) [[ZZ]]#0, [[ZZ]]#1
}

// -----

func.func @test_parametrized_gate_identity_angle_elision_to_ppr(%q0 : !quantum.bit, %q1 : !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %cst = stablehlo.constant dense<0.0> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    %rx = quantum.custom "RX"(%theta) %q0 : !quantum.bit
    %ry = quantum.custom "RY"(%theta) %rx : !quantum.bit
    %rz = quantum.custom "RZ"(%theta) %ry : !quantum.bit
    %xx:2 = quantum.custom "IsingXX"(%theta) %rz, %q1 : !quantum.bit, !quantum.bit
    %yy:2 = quantum.custom "IsingYY"(%theta) %xx#0, %xx#1 : !quantum.bit, !quantum.bit
    %zz:2 = quantum.custom "IsingZZ"(%theta) %yy#0, %yy#1 : !quantum.bit, !quantum.bit
    %mrz:2 = quantum.multirz(%theta) %zz#0, %zz#1 : !quantum.bit, !quantum.bit
    func.return %mrz#0, %mrz#1 : !quantum.bit, !quantum.bit

    // CHECK-NOT: quantum.custom
    // CHECK-NOT: quantum.multirz
    // CHECK-NOT: pbc.ppr
    // CHECK: return
}

// -----

// Reducing a rotation angle by an odd multiple of 2π flips the sign of the gate.

// CHECK-LABEL: func.func @test_rotation_two_pi_global_phase
func.func @test_rotation_two_pi_global_phase(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<6.2831853071795862> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK: [[PHASE:%.+]] = arith.constant 3.14159
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK-NOT: pbc.ppr
    %rx = quantum.custom "RX"(%theta) %q0 : !quantum.bit
    func.return %rx : !quantum.bit
}

// CHECK-LABEL: func.func @test_adjoint_rotation_three_pi_global_phase
func.func @test_adjoint_rotation_three_pi_global_phase(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<9.4247779607693793> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK: [[PHASE:%.+]] = arith.constant 3.14159
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: pbc.ppr ["X"](-2)
    %rx = quantum.custom "RX"(%theta) %q0 adj : !quantum.bit
    func.return %rx : !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_four_pi_no_global_phase
func.func @test_rotation_four_pi_no_global_phase(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<12.566370614359172> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK-NOT: quantum.gphase
    // CHECK-NOT: pbc.ppr
    // CHECK: return
    %rx = quantum.custom "RX"(%theta) %q0 : !quantum.bit
    func.return %rx : !quantum.bit
}

// -----

// Rotation gates whose PPR angle (half the gate angle) is a multiple of π/8 are converted to PPRs
// with π/8, π/4 and π/2 rotations, where a PPR angle of 3π/8 = π/2 - π/8 and PPR angles outside
// [-π/2, π/2] are shifted by multiples of π, with a global phase for odd multiples.

// CHECK-LABEL: func.func @test_rotation_three_pi_over_eight
func.func @test_rotation_three_pi_over_eight(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<2.356194490192345> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK-NOT: quantum.gphase
    // CHECK-NOT: pbc.ppr.arbitrary
    // CHECK: [[Q1:%.+]] = pbc.ppr ["Z"](-8) %arg0
    // CHECK: [[Q2:%.+]] = pbc.ppr ["Z"](2) [[Q1]]
    // CHECK: return [[Q2]]
    %rz = quantum.custom "RZ"(%theta) %q0 : !quantum.bit
    func.return %rz : !quantum.bit
}

// CHECK-LABEL: func.func @test_adjoint_rotation_three_pi_over_eight
func.func @test_adjoint_rotation_three_pi_over_eight(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<2.356194490192345> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK-NOT: quantum.gphase
    // CHECK: [[Q1:%.+]] = pbc.ppr ["X"](8) %arg0
    // CHECK: [[Q2:%.+]] = pbc.ppr ["X"](-2) [[Q1]]
    // CHECK: return [[Q2]]
    %rx = quantum.custom "RX"(%theta) %q0 adj : !quantum.bit
    func.return %rx : !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_five_pi_over_eight
func.func @test_rotation_five_pi_over_eight(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<3.9269908169872414> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK: [[PHASE:%.+]] = arith.constant 3.14159
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[Q1:%.+]] = pbc.ppr ["Y"](8) %arg0
    // CHECK: [[Q2:%.+]] = pbc.ppr ["Y"](-2) [[Q1]]
    // CHECK: return [[Q2]]
    %ry = quantum.custom "RY"(%theta) %q0 : !quantum.bit
    func.return %ry : !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_minus_five_pi_over_eight
func.func @test_rotation_minus_five_pi_over_eight(%q0 : !quantum.bit, %q1 : !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %cst = stablehlo.constant dense<-3.9269908169872414> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK: [[PHASE:%.+]] = arith.constant 3.14159
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[Q1:%.+]]:2 = pbc.ppr ["Z", "Z"](-8) %arg0, %arg1
    // CHECK: [[Q2:%.+]]:2 = pbc.ppr ["Z", "Z"](2) [[Q1]]#0, [[Q1]]#1
    // CHECK: return [[Q2]]#0, [[Q2]]#1
    %zz:2 = quantum.custom "IsingZZ"(%theta) %q0, %q1 : !quantum.bit, !quantum.bit
    func.return %zz#0, %zz#1 : !quantum.bit, !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_three_pi_over_four
func.func @test_rotation_three_pi_over_four(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<4.71238898038469> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK: [[PHASE:%.+]] = arith.constant 3.14159
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[Q1:%.+]] = pbc.ppr ["Z"](-4) %arg0
    // CHECK-NOT: pbc.ppr
    // CHECK: return [[Q1]]
    %rz = quantum.custom "RZ"(%theta) %q0 : !quantum.bit
    func.return %rz : !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_nine_pi_over_eight
func.func @test_rotation_nine_pi_over_eight(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<7.0685834705770345> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK: [[PHASE:%.+]] = arith.constant 3.14159
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[Q1:%.+]] = pbc.ppr ["Z"](8) %arg0
    // CHECK-NOT: pbc.ppr
    // CHECK: return [[Q1]]
    %rz = quantum.custom "RZ"(%theta) %q0 : !quantum.bit
    func.return %rz : !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_seven_pi_over_eight
func.func @test_rotation_seven_pi_over_eight(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<5.497787143782138> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK: [[PHASE:%.+]] = arith.constant 3.14159
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[Q1:%.+]] = pbc.ppr ["Z"](-8) %arg0
    // CHECK-NOT: pbc.ppr
    // CHECK: return [[Q1]]
    %rz = quantum.paulirot ["Z"](%theta) %q0 : !quantum.bit
    func.return %rz : !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_minus_pi_over_eight
func.func @test_rotation_minus_pi_over_eight(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<-0.78539816339744828> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK-NOT: quantum.gphase
    // CHECK: [[Q1:%.+]] = pbc.ppr ["Z"](-8) %arg0
    // CHECK-NOT: pbc.ppr
    // CHECK: return [[Q1]]
    %rz = quantum.custom "RZ"(%theta) %q0 : !quantum.bit
    func.return %rz : !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_minus_pi_over_four
func.func @test_rotation_minus_pi_over_four(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<-1.5707963267948966> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK-NOT: quantum.gphase
    // CHECK: [[Q1:%.+]] = pbc.ppr ["X"](-4) %arg0
    // CHECK-NOT: pbc.ppr
    // CHECK: return [[Q1]]
    %rx = quantum.custom "RX"(%theta) %q0 : !quantum.bit
    func.return %rx : !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_minus_three_pi_over_eight
func.func @test_rotation_minus_three_pi_over_eight(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<-2.356194490192345> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK-NOT: quantum.gphase
    // CHECK: [[Q1:%.+]] = pbc.ppr ["Y"](8) %arg0
    // CHECK: [[Q2:%.+]] = pbc.ppr ["Y"](-2) [[Q1]]
    // CHECK: return [[Q2]]
    %ry = quantum.custom "RY"(%theta) %q0 : !quantum.bit
    func.return %ry : !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_minus_pi_over_two
func.func @test_rotation_minus_pi_over_two(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<-3.1415926535897931> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK-NOT: quantum.gphase
    // CHECK: [[Q1:%.+]] = pbc.ppr ["Z"](-2) %arg0
    // CHECK-NOT: pbc.ppr
    // CHECK: return [[Q1]]
    %rz = quantum.custom "RZ"(%theta) %q0 : !quantum.bit
    func.return %rz : !quantum.bit
}

// CHECK-LABEL: func.func @test_adjoint_rotation_minus_three_pi_over_four
func.func @test_adjoint_rotation_minus_three_pi_over_four(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<-4.71238898038469> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK: [[PHASE:%.+]] = arith.constant 3.14159
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[Q1:%.+]] = pbc.ppr ["Z"](-4) %arg0
    // CHECK-NOT: pbc.ppr
    // CHECK: return [[Q1]]
    %rz = quantum.custom "RZ"(%theta) %q0 adj : !quantum.bit
    func.return %rz : !quantum.bit
}

// CHECK-LABEL: func.func @test_rotation_minus_seven_pi_over_eight
func.func @test_rotation_minus_seven_pi_over_eight(%q0 : !quantum.bit) -> !quantum.bit {
    %cst = stablehlo.constant dense<-5.497787143782138> : tensor<f64>
    %theta = tensor.extract %cst[] : tensor<f64>
    // CHECK: [[PHASE:%.+]] = arith.constant 3.14159
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK: [[Q1:%.+]] = pbc.ppr ["X"](8) %arg0
    // CHECK-NOT: pbc.ppr
    // CHECK: return [[Q1]]
    %rx = quantum.custom "RX"(%theta) %q0 : !quantum.bit
    func.return %rx : !quantum.bit
}

// -----

func.func @test_dce_rules(%q1 : !quantum.bit) -> !quantum.bit {
    // CHECK-NOT: quantum.custom
    // CHECK: quantum.gphase
    // CHECK: pbc.ppr ["Y"](4)
    // CHECK: pbc.ppr ["X"](2)
    %q1_0 = quantum.custom "H"() %q1 : !quantum.bit
    func.return %q1_0 : !quantum.bit
}

// CHECK-NOT: func.func private @"some_decomp_rule"
func.func private @"some_decomp_rule"(%arg0: tensor<1xf64>, %arg1: tensor<1xi64>, %arg2: !quantum.reg) -> !quantum.reg attributes {resources = {operations = {"some_gate" = 1 : i64}}, target_gate = "Hadamard{}{wires:1}{}"} {
    %0 = stablehlo.slice %arg1 [0:1] : (tensor<1xi64>) -> tensor<1xi64>
    %1 = stablehlo.reshape %0 : (tensor<1xi64>) -> tensor<i64>
    %extracted = tensor.extract %1[] : tensor<i64>
    %2 = quantum.extract %arg2[%extracted] : !quantum.reg -> !quantum.bit
    %out_qubits = quantum.operator "some_gate"(%arg0: tensor<1xf64>) qubits(%2)
      static_data = {}
      param_map = {phi = [0]} qubit_map = {wires = [0]}
    %3 = quantum.insert %arg2[%extracted], %out_qubits : !quantum.reg, !quantum.bit
    return %3 : !quantum.reg
}

// -----

// CHECK-LABEL: func.func @test_ppr_operators_to_ppr
func.func @test_ppr_operators_to_ppr(%q0 : !quantum.bit, %q1 : !quantum.bit) {
    // CHECK-NOT: quantum.operator
    // CHECK: [[q_0:%.+]]:2 = pbc.ppr ["X", "Y"](2) [[q0:%.+]], [[q1:%.+]]
    %0:2 = quantum.operator "PPR_2"() qubits(%q0, %q1)
        static_data = {sign = 1 : i64, pauli_word = "XY"}
    // CHECK: [[q_1:%.+]]:2 = pbc.ppr ["Z", "X"](4) [[q_0]]#0, [[q_0]]#1
    %1:2 = quantum.operator "PPR_4"() qubits(%0#0, %0#1)
        static_data = {sign = 1 : i64, pauli_word = "ZX"}
    // CHECK: pbc.ppr ["Y", "Z"](8) [[q_1]]#0, [[q_1]]#1
    %2:2 = quantum.operator "PPR_8"() qubits(%1#0, %1#1)
        static_data = {sign = 1 : i64, pauli_word = "YZ"}
    // CHECK-NOT: quantum.operator
    // CHECK: return
    func.return
}

// -----

// CHECK-LABEL: func.func @test_negative_and_adjoint_ppr_operators
func.func @test_negative_and_adjoint_ppr_operators(%q0 : !quantum.bit) {
    // CHECK-NOT: quantum.operator
    // CHECK: [[q0_0:%.+]] = pbc.ppr ["Z"](-2) [[q0:%.+]]
    %0 = quantum.operator "PPR_2"() qubits(%q0)
        static_data = {sign = -1 : si64, pauli_word = "Z"} // use si64 to verify signed cast
    // The second PPR consumes the first PPR's output, not the original input qubit.
    // CHECK: [[q0_1:%.+]] = pbc.ppr ["X"](-8) [[q0_0]]
    %1 = quantum.operator "PPR_8"() adj qubits(%0)
        static_data = {sign = 1 : i64, pauli_word = "X"}
    // A negative sign and an adjoint cancel out.
    // CHECK: pbc.ppr ["Y"](4) [[q0_1]]
    %2 = quantum.operator "PPR_4"() adj qubits(%1)
        static_data = {sign = -1 : si64, pauli_word = "Y"}
    // CHECK-NOT: quantum.operator
    // CHECK: return
    func.return
}

// -----

func.func @test_ppr_operator_missing_sign(%q0 : !quantum.bit) {
    // expected-error @+2 {{failed to legalize operation 'quantum.operator' that was explicitly marked illegal}}
    // expected-error @+1 {{PPR operators require static_data with a string 'pauli_word' and an integer 'sign'}}
    %0 = quantum.operator "PPR_4"() qubits(%q0)
        static_data = {pauli_word = "Z"}
    func.return
}

// -----

func.func @test_ppr_operator_bool_sign(%q0 : !quantum.bit) {
    // expected-error @+2 {{failed to legalize operation 'quantum.operator' that was explicitly marked illegal}}
    // expected-error @+1 {{PPR operators require static_data with a string 'pauli_word' and an integer 'sign'}}
    %0 = quantum.operator "PPR_4"() qubits(%q0)
        static_data = {sign = true, pauli_word = "Z"}
    func.return
}

// -----

func.func @test_ppr_operator_float_sign(%q0 : !quantum.bit) {
    // expected-error @+2 {{failed to legalize operation 'quantum.operator' that was explicitly marked illegal}}
    // expected-error @+1 {{PPR operators require static_data with a string 'pauli_word' and an integer 'sign'}}
    %0 = quantum.operator "PPR_8"() qubits(%q0)
        static_data = {sign = 1.0 : f64, pauli_word = "Z"}
    func.return
}

// -----

func.func @test_ppr_operator_invalid_sign(%q0 : !quantum.bit) {
    // expected-error @+2 {{failed to legalize operation 'quantum.operator' that was explicitly marked illegal}}
    // expected-error @+1 {{PPR operators require a sign of 1 or -1, but got 2}}
    %0 = quantum.operator "PPR_2"() qubits(%q0)
        static_data = {sign = 2 : i64, pauli_word = "Z"}
    func.return
}

// -----

func.func @test_ppr_operator_dynamic_params(%q0 : !quantum.bit, %p : f64) {
    // expected-error @+2 {{failed to legalize operation 'quantum.operator' that was explicitly marked illegal}}
    // expected-error @+1 {{PPR operators do not support dynamic parameters}}
    %0 = quantum.operator "PPR_4"(%p: f64) qubits(%q0)
        static_data = {sign = 1 : i64, pauli_word = "Z"}
    func.return
}

// -----

func.func @test_ppr_operator_missing_pauli_word(%q0 : !quantum.bit) {
    // expected-error @+2 {{failed to legalize operation 'quantum.operator' that was explicitly marked illegal}}
    // expected-error @+1 {{PPR operators require static_data with a string 'pauli_word' and an integer 'sign'}}
    %0 = quantum.operator "PPR_4"() qubits(%q0)
        static_data = {sign = 1 : i64}
    func.return
}

// -----

func.func @test_ppr_operator_missing_static_data(%q0 : !quantum.bit) {
    // expected-error @+1 {{failed to legalize operation 'quantum.operator' that was explicitly marked illegal}}
    %0 = quantum.operator "PPR_8"() qubits(%q0) // expected-error @+0 {{PPR operators require static_data with a string 'pauli_word' and an integer 'sign'}}
    func.return
}
