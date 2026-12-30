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

// RUN: quantum-opt --split-input-file -verify-diagnostics --canonicalize %s | FileCheck %s

// CHECK-LABEL: @test_ppr_canonicalize_single_identity
func.func @test_ppr_canonicalize_single_identity(%q1 : !quantum.bit, %q2 : !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    // CHECK-DAG: [[PI4:%.+]] = arith.constant 0.78539816339744828 : f64
    // CHECK-DAG: [[MPI2:%.+]] = arith.constant -1.5707963267948966 : f64
    // CHECK: quantum.gphase([[PI4]])
    // CHECK: quantum.gphase([[MPI2]])
    // CHECK-NOT: pbc.ppr
    %0 = pbc.ppr ["I"](4) %q1 : !quantum.bit
    %1 = pbc.ppr ["I"](-2) %q2 : !quantum.bit
    return %0, %1 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @test_ppr_canonicalize_multiple_identity
func.func @test_ppr_canonicalize_multiple_identity(%q1 : !quantum.bit, %q2 : !quantum.bit, %q3 : !quantum.bit) -> (!quantum.bit, !quantum.bit, !quantum.bit) {
    // CHECK: [[PI8:%.+]] = arith.constant 0.39269908169872414 : f64
    // CHECK: quantum.gphase([[PI8]])
    // CHECK-NOT: pbc.ppr
    %out_qubits:3 = pbc.ppr ["I", "I", "I"](8) %q1, %q2, %q3: !quantum.bit, !quantum.bit, !quantum.bit
    return %out_qubits#0, %out_qubits#1, %out_qubits#2 : !quantum.bit, !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @test_ppr_arbitrary_canonicalize_identity
// CHECK-SAME: [[ANGLE:%[a-z0-9]+]]: f64
func.func @test_ppr_arbitrary_canonicalize_identity(%q1 : !quantum.bit, %q2 : !quantum.bit, %angle : f64) -> (!quantum.bit, !quantum.bit) {
    // CHECK: quantum.gphase([[ANGLE]])
    // CHECK-NOT: pbc.ppr.arbitrary
    %out_qubits:2 = pbc.ppr.arbitrary ["I", "I"](%angle) %q1, %q2 : !quantum.bit, !quantum.bit
    return %out_qubits#0, %out_qubits#1 : !quantum.bit, !quantum.bit
}

// -----

// CHECK-LABEL: @test_ppr_canonicalize_conditional_identity
// CHECK-SAME: [[COND:%[a-z0-9]+]]: i1
func.func @test_ppr_canonicalize_conditional_identity(%q1 : !quantum.bit, %c : i1) -> !quantum.bit {
    // CHECK-DAG: [[PI4:%.+]] = arith.constant 0.78539816339744828 : f64
    // CHECK-DAG: [[ZERO:%.+]] = arith.constant 0.000000e+00 : f64
    // CHECK: [[PHASE:%.+]] = arith.select [[COND]], [[PI4]], [[ZERO]] : f64
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK-NOT: pbc.ppr
    %0 = pbc.ppr ["I"](4) %q1 cond(%c) : !quantum.bit
    return %0 : !quantum.bit
}

// -----

// CHECK-LABEL: @test_ppr_arbitrary_canonicalize_conditional_identity
// CHECK-SAME: [[ANGLE:%[a-z0-9]+]]: f64, [[COND:%[a-z0-9]+]]: i1
func.func @test_ppr_arbitrary_canonicalize_conditional_identity(%q1 : !quantum.bit, %angle : f64, %c : i1) -> !quantum.bit {
    // CHECK: [[ZERO:%.+]] = arith.constant 0.000000e+00 : f64
    // CHECK: [[PHASE:%.+]] = arith.select [[COND]], [[ANGLE]], [[ZERO]] : f64
    // CHECK: quantum.gphase([[PHASE]])
    // CHECK-NOT: pbc.ppr.arbitrary
    %0 = pbc.ppr.arbitrary ["I"](%angle) %q1 cond(%c) : !quantum.bit
    return %0 : !quantum.bit
}

// -----

// CHECK-LABEL: @test_ref_ppr_canonicalize_conditional_identity
// CHECK-SAME: [[COND:%[a-z0-9]+]]: i1
func.func @test_ref_ppr_canonicalize_conditional_identity(%q1 : !qref.bit, %c : i1) {
    // CHECK-DAG: [[PI2:%.+]] = arith.constant 1.5707963267948966 : f64
    // CHECK-DAG: [[ZERO:%.+]] = arith.constant 0.000000e+00 : f64
    // CHECK: [[PHASE:%.+]] = arith.select [[COND]], [[PI2]], [[ZERO]] : f64
    // CHECK: qref.gphase([[PHASE]])
    // CHECK-NOT: pbc.ref.ppr
    pbc.ref.ppr ["I"](2) %q1 cond(%c)
    return
}

// -----

// CHECK-LABEL: @test_ref_ppr_canonicalize_single_identity
func.func @test_ref_ppr_canonicalize_single_identity(%q1 : !qref.bit, %q2 : !qref.bit) {
    // CHECK: [[PI4:%.+]] = arith.constant 0.78539816339744828 : f64
    // CHECK: qref.gphase([[PI4]])
    // CHECK: qref.gphase([[PI4]])
    // CHECK-NOT: pbc.ref.ppr
    pbc.ref.ppr ["I"](4) %q1
    pbc.ref.ppr ["I"](4) %q2
    return
}

// -----

// CHECK-LABEL: @test_ref_ppr_canonicalize_multiple_identity
func.func @test_ref_ppr_canonicalize_multiple_identity(%q1 : !qref.bit, %q2 : !qref.bit, %q3 : !qref.bit) {
    // CHECK: [[MPI8:%.+]] = arith.constant -0.39269908169872414 : f64
    // CHECK: qref.gphase([[MPI8]])
    // CHECK-NOT: pbc.ref.ppr
    pbc.ref.ppr ["I", "I", "I"](-8) %q1, %q2, %q3
    return
}
