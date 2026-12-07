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

// RUN: quantum-opt --push-single-qubit-cliffords --split-input-file -verify-diagnostics %s | FileCheck %s

// A Pauli (pi/2) X flips the sign of a Z rotation.

// CHECK-LABEL: @pauli_past_ppr
func.func @pauli_past_ppr(%q0: !quantum.bit) -> !quantum.bit {
    // CHECK: [[t:%.+]] = pbc.ppr ["Z"](-8) %arg0
    // CHECK: [[x:%.+]] = pbc.ppr ["X"](2) [[t]]
    // CHECK: return [[x]]
    %0 = pbc.ppr ["X"](2) %q0 : !quantum.bit
    %1 = pbc.ppr ["Z"](8) %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// A Clifford (pi/4) Z maps X -> -Y; commuting letters are untouched.

// CHECK-LABEL: @clifford_past_ppr
func.func @clifford_past_ppr(%q0: !quantum.bit) -> !quantum.bit {
    // CHECK: [[a:%.+]] = pbc.ppr ["Y"](-8) %arg0
    // CHECK: [[b:%.+]] = pbc.ppr ["Z"](8) [[a]]
    // CHECK: [[s:%.+]] = pbc.ppr ["Z"](4) [[b]]
    // CHECK: return [[s]]
    %0 = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %1 = pbc.ppr ["X"](8) %0 : !quantum.bit
    %2 = pbc.ppr ["Z"](8) %1 : !quantum.bit
    return %2 : !quantum.bit
}

// -----

// Pushing a Hadamard (Z4 X4 Z4) through a T gate, a multi-qubit Clifford acting
// on its wire (H on the control of a CNOT piece), and a measurement. The support
// of every passed operation is unchanged. The Hadamard is fused at the end.

// CHECK-LABEL: @hadamard_through_everything
func.func @hadamard_through_everything(%q0: !quantum.bit, %q1: !quantum.bit) -> (!quantum.bit, !quantum.bit, i1) {
    // CHECK: [[t:%.+]] = pbc.ppr ["X"](8) %arg0
    // CHECK: [[c:%.+]]:2 = pbc.ppr ["X", "X"](4) [[t]], %arg1
    // CHECK: [[m:%.+]], [[o:%.+]] = pbc.ppm ["X"] [[c]]#0
    // CHECK: [[h0:%.+]] = pbc.ppr ["Z"](2) [[o]]
    // CHECK: [[h1:%.+]] = pbc.ppr ["Y"](4) [[h0]]
    // CHECK: return [[h1]], [[c]]#1, [[m]]
    %0 = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %1 = pbc.ppr ["X"](4) %0 : !quantum.bit
    %2 = pbc.ppr ["Z"](4) %1 : !quantum.bit
    %3 = pbc.ppr ["Z"](8) %2 : !quantum.bit
    %4:2 = pbc.ppr ["Z", "X"](4) %3, %q1 : !quantum.bit, !quantum.bit
    %m, %5 = pbc.ppm ["Z"] %4#0 : i1, !quantum.bit
    return %5, %4#1, %m : !quantum.bit, !quantum.bit, i1
}

// -----

// Sign flips negate arbitrary angles and toggle the PPM sign.

// CHECK-LABEL: @arbitrary_and_ppm
func.func @arbitrary_and_ppm(%q0: !quantum.bit, %theta: f64) -> (!quantum.bit, i1) {
    // CHECK: [[neg:%.+]] = arith.negf %arg1
    // CHECK: [[a:%.+]] = pbc.ppr.arbitrary ["Z"]([[neg]]) %arg0
    // CHECK: [[m:%.+]], [[o:%.+]] = pbc.ppm ["Y"](-) [[a]]
    // CHECK: [[x:%.+]] = pbc.ppr ["X"](2) [[o]]
    // CHECK: return [[x]], [[m]]
    %0 = pbc.ppr ["X"](2) %q0 : !quantum.bit
    %1 = pbc.ppr.arbitrary ["Z"](%theta) %0 : !quantum.bit
    %m, %2 = pbc.ppm ["Y"] %1 : i1, !quantum.bit
    return %2, %m : !quantum.bit, i1
}

// -----

// Loops are not barriers: the body is conjugated, U^n C = C (C^dag U C)^n.

// CHECK-LABEL: @through_for
func.func @through_for(%q0: !quantum.bit, %n: index) -> !quantum.bit {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK-NOT: pbc.ppr ["X"](2)
    // CHECK: [[r:%.+]] = scf.for {{.*}} iter_args([[a:%.+]] = %arg0)
    // CHECK:   [[b:%.+]] = pbc.ppr ["Z"](-8) [[a]]
    // CHECK:   [[c:%.+]] = pbc.ppr ["Y"](8) [[b]]
    // CHECK:   scf.yield [[c]]
    // CHECK: [[x:%.+]] = pbc.ppr ["X"](2) [[r]]
    // CHECK: return [[x]]
    %0 = pbc.ppr ["X"](2) %q0 : !quantum.bit
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %0) -> (!quantum.bit) {
        %b = pbc.ppr ["Z"](8) %a : !quantum.bit
        %c = pbc.ppr ["Y"](-8) %b : !quantum.bit
        scf.yield %c : !quantum.bit
    }
    return %r : !quantum.bit
}

// -----

// Both branches of an scf.if are conjugated.

// CHECK-LABEL: @through_if
func.func @through_if(%q0: !quantum.bit, %theta: f64, %cond: i1) -> !quantum.bit {
    // CHECK: [[r:%.+]] = scf.if %arg2
    // CHECK:   [[neg:%.+]] = arith.negf %arg1
    // CHECK:   pbc.ppr.arbitrary ["Z"]([[neg]]) %arg0
    // CHECK: } else {
    // CHECK:   pbc.ppm ["Y"] %arg0
    // CHECK: [[x:%.+]] = pbc.ppr ["X"](4) [[r]]
    // CHECK: return [[x]]
    %0 = pbc.ppr ["X"](4) %q0 : !quantum.bit
    %r = scf.if %cond -> (!quantum.bit) {
        %b = pbc.ppr.arbitrary ["Y"](%theta) %0 : !quantum.bit
        scf.yield %b : !quantum.bit
    } else {
        %m, %b = pbc.ppm ["Z"] %0 : i1, !quantum.bit
        scf.yield %b : !quantum.bit
    }
    return %r : !quantum.bit
}

// -----

// Nested regions: an scf.if inside an scf.for; the empty branch needs no change.

// CHECK-LABEL: @nested_regions
func.func @nested_regions(%q0: !quantum.bit, %n: index, %cond: i1) -> !quantum.bit {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK: [[r:%.+]] = scf.for {{.*}} iter_args([[a:%.+]] = %arg0)
    // CHECK:   scf.if
    // CHECK:     pbc.ppr ["Y"](-8) [[a]]
    // CHECK:   } else {
    // CHECK:     scf.yield [[a]]
    // CHECK: [[s:%.+]] = pbc.ppr ["Z"](4) [[r]]
    // CHECK: return [[s]]
    %0 = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %0) -> (!quantum.bit) {
        %b = scf.if %cond -> (!quantum.bit) {
            %t = pbc.ppr ["X"](8) %a : !quantum.bit
            scf.yield %t : !quantum.bit
        } else {
            scf.yield %a : !quantum.bit
        }
        scf.yield %b : !quantum.bit
    }
    return %r : !quantum.bit
}

// -----

// The wire changes its iter_arg position across iterations: not pushed.

// CHECK-LABEL: @for_wire_moves
func.func @for_wire_moves(%q0: !quantum.bit, %q1: !quantum.bit, %n: index) -> (!quantum.bit, !quantum.bit) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK: [[s:%.+]] = pbc.ppr ["X"](4) %arg0
    // CHECK: scf.for {{.*}} iter_args({{.*}} = [[s]]
    %0 = pbc.ppr ["X"](4) %q0 : !quantum.bit
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %0, %b = %q1) -> (!quantum.bit, !quantum.bit) {
        scf.yield %b, %a : !quantum.bit, !quantum.bit
    }
    return %r#0, %r#1 : !quantum.bit, !quantum.bit
}

// -----

// The wire leaves through different results of the scf.if: not pushed.

// CHECK-LABEL: @if_wire_moves
func.func @if_wire_moves(%q0: !quantum.bit, %q1: !quantum.bit, %cond: i1) -> (!quantum.bit, !quantum.bit) {
    // CHECK: [[s:%.+]] = pbc.ppr ["Z"](4) %arg0
    // CHECK: scf.if
    %0 = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %r:2 = scf.if %cond -> (!quantum.bit, !quantum.bit) {
        scf.yield %0, %q1 : !quantum.bit, !quantum.bit
    } else {
        scf.yield %q1, %0 : !quantum.bit, !quantum.bit
    }
    return %r#0, %r#1 : !quantum.bit, !quantum.bit
}

// -----

// Register insertion stops the push.

// CHECK-LABEL: @stop_at_insert
func.func @stop_at_insert(%reg: !quantum.reg) -> !quantum.reg {
    // CHECK: [[q:%.+]] = quantum.extract
    // CHECK: [[s:%.+]] = pbc.ppr ["Z"](4) [[q]]
    // CHECK: quantum.insert {{.*}}, [[s]]
    %q = quantum.extract %reg[0] : !quantum.reg -> !quantum.bit
    %0 = pbc.ppr ["Z"](4) %q : !quantum.bit
    %r = quantum.insert %reg[0], %0 : !quantum.reg, !quantum.bit
    return %r : !quantum.reg
}

// -----

// Conditional Cliffords are not moved, but are conjugated when passed.

// CHECK-LABEL: @conditional
func.func @conditional(%q0: !quantum.bit, %c: i1) -> !quantum.bit {
    // CHECK: [[a:%.+]] = pbc.ppr ["Z"](4) %arg0 cond(%arg1)
    // CHECK: [[b:%.+]] = pbc.ppr ["X"](-4) [[a]] cond(%arg1)
    // CHECK: [[c:%.+]] = pbc.ppr ["Y"](8) [[b]]
    // CHECK: [[z:%.+]] = pbc.ppr ["Z"](2) [[c]]
    // CHECK: return [[z]]
    %0 = pbc.ppr ["Z"](4) %q0 cond(%c) : !quantum.bit
    %1 = pbc.ppr ["Z"](2) %0 : !quantum.bit
    %2 = pbc.ppr ["X"](4) %1 cond(%c) : !quantum.bit
    %3 = pbc.ppr ["Y"](-8) %2 : !quantum.bit
    return %3 : !quantum.bit
}

// -----

// Fusion: S S = Z exactly.

// CHECK-LABEL: @fuse_s_s
func.func @fuse_s_s(%q0: !quantum.bit) -> !quantum.bit {
    // CHECK-NOT: quantum.gphase
    // CHECK: [[z:%.+]] = pbc.ppr ["Z"](2) %arg0
    // CHECK-NEXT: return [[z]]
    %0 = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %1 = pbc.ppr ["Z"](4) %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// Fusion: exp(-i pi Z) = -I leaves only a global phase.

// CHECK-LABEL: @fuse_to_identity
func.func @fuse_to_identity(%q0: !quantum.bit) -> !quantum.bit {
    // CHECK: [[pi:%.+]] = arith.constant 3.14159
    // CHECK: quantum.gphase([[pi]])
    // CHECK-NOT: pbc.ppr
    // CHECK: return %arg0
    %0 = pbc.ppr ["Z"](2) %q0 : !quantum.bit
    %1 = pbc.ppr ["Z"](2) %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// Fusion only fires if the canonical form is strictly shorter.

// CHECK-LABEL: @no_fuse_if_minimal
func.func @no_fuse_if_minimal(%q0: !quantum.bit) -> !quantum.bit {
    // CHECK: [[a:%.+]] = pbc.ppr ["Z"](4) %arg0
    // CHECK: [[b:%.+]] = pbc.ppr ["X"](4) [[a]]
    // CHECK: return [[b]]
    %0 = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %1 = pbc.ppr ["X"](4) %0 : !quantum.bit
    return %1 : !quantum.bit
}
