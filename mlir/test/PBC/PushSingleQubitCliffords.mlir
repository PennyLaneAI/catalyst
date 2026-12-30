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

// Adjacent Cliffords that cannot be fused move together: Z4 X4 maps Z -> X and Y -> -Z.

// CHECK-LABEL: @pair_past_pprs
func.func @pair_past_pprs(%q0: !quantum.bit) -> !quantum.bit {
    // CHECK: [[a:%.+]] = pbc.ppr ["X"](8) %arg0
    // CHECK: [[b:%.+]] = pbc.ppr ["Z"](-8) [[a]]
    // CHECK: [[c:%.+]] = pbc.ppr ["Z"](4) [[b]]
    // CHECK: [[d:%.+]] = pbc.ppr ["X"](4) [[c]]
    // CHECK: return [[d]]
    %0 = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %1 = pbc.ppr ["X"](4) %0 : !quantum.bit
    %2 = pbc.ppr ["Z"](8) %1 : !quantum.bit
    %3 = pbc.ppr ["Y"](8) %2 : !quantum.bit
    return %3 : !quantum.bit
}

// -----

// Pushing a Hadamard (Z4 X4 Z4) through a T gate, a multi-qubit Clifford acting
// on its wire (H on the control of a CNOT piece), and a measurement. The support
// of every passed operation is unchanged. The Hadamard is simplified into two PPRs at the end.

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

// Cliffords at the end of a loop body that commute with the body leave the loop as D^n, here with
// n = 3 iterations (i = 2, 5, 8) and (X(-pi/4))^3 = -X(pi/4).

// CHECK-LABEL: @pull_commuting_out_of_loop
func.func @pull_commuting_out_of_loop(%q0: !quantum.bit, %q1: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    // CHECK-DAG: [[pi:%.+]] = arith.constant {{-?}}3.14159
    // CHECK: [[r:%.+]]:2 = scf.for {{.*}} = %c2_i64 to %c9_i64 step %c3_i64
    // CHECK:   [[t:%.+]] = pbc.ppr ["X"](8)
    // CHECK:   [[c:%.+]]:2 = pbc.ppr ["X", "X"](4) [[t]]
    // CHECK:   scf.yield [[c]]#0, [[c]]#1
    // CHECK: quantum.gphase([[pi]])
    // CHECK: [[b:%.+]] = pbc.ppr ["X"](4) [[r]]#1
    // CHECK: quantum.gphase([[pi]])
    // CHECK: [[a:%.+]] = pbc.ppr ["X"](4) [[r]]#0
    // CHECK: return [[a]], [[b]]
    %r:2 = scf.for %i = %c2 to %c9 step %c3 iter_args(%a = %q0, %b = %q1) -> (!quantum.bit, !quantum.bit) : i64 {
        %t = pbc.ppr ["X"](8) %a : !quantum.bit
        %c:2 = pbc.ppr ["X", "X"](4) %t, %b : !quantum.bit, !quantum.bit
        %d = pbc.ppr ["X"](-4) %c#0 : !quantum.bit
        %e = pbc.ppr ["X"](-4) %c#1 : !quantum.bit
        scf.yield %d, %e : !quantum.bit, !quantum.bit
    }
    return %r#0, %r#1 : !quantum.bit, !quantum.bit
}

// -----

// A body that never runs drops its trailing Cliffords, as D^0 is the identity. The loop compares
// its bounds as unsigned integers, so -2 is larger than 3 and the loop is empty.

// CHECK-LABEL: @drop_from_empty_loop
func.func @drop_from_empty_loop(%q0: !quantum.bit) -> !quantum.bit {
    %cm2 = arith.constant -2 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    // CHECK: [[r:%.+]] = scf.for unsigned
    // CHECK:   [[t:%.+]] = pbc.ppr ["Z"](8)
    // CHECK:   scf.yield [[t]]
    // CHECK-NOT: pbc.ppr
    // CHECK: return [[r]]
    %r = scf.for unsigned %i = %cm2 to %c3 step %c1 iter_args(%a = %q0) -> (!quantum.bit) {
        %t = pbc.ppr ["Z"](8) %a : !quantum.bit
        %x = pbc.ppr ["X"](2) %t : !quantum.bit
        scf.yield %x : !quantum.bit
    }
    return %r : !quantum.bit
}

// -----

// The trip count n = 2^63 + 1 exceeds the range of i64, and D^n = (X(pi/4))^(n mod 8) = X(pi/4).

// CHECK-LABEL: @pull_out_of_long_loop
func.func @pull_out_of_long_loop(%q0: !quantum.bit) -> !quantum.bit {
    %lb = arith.constant -4611686018427387904 : i64
    %ub = arith.constant 4611686018427387905 : i64
    %c1 = arith.constant 1 : i64
    // CHECK: [[r:%.+]] = scf.for
    // CHECK-NEXT: scf.yield
    // CHECK-NOT: quantum.gphase
    // CHECK: [[x:%.+]] = pbc.ppr ["X"](4) [[r]]
    // CHECK-NEXT: return [[x]]
    %r = scf.for %i = %lb to %ub step %c1 iter_args(%a = %q0) -> (!quantum.bit) : i64 {
        %x = pbc.ppr ["X"](4) %a : !quantum.bit
        scf.yield %x : !quantum.bit
    }
    return %r : !quantum.bit
}

// -----

// Cliffords that do not commute with the body would require unrolling the loop, so they stay.

// CHECK-LABEL: @keep_noncommuting_in_loop
func.func @keep_noncommuting_in_loop(%q0: !quantum.bit) -> !quantum.bit {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c5 = arith.constant 5 : index
    // CHECK: scf.for {{.*}} = %c0 to %c5 step %c1
    // CHECK:   pbc.ppr ["Z"](8)
    // CHECK:   [[x:%.+]] = pbc.ppr ["X"](2)
    // CHECK:   scf.yield [[x]]
    %r = scf.for %i = %c0 to %c5 step %c1 iter_args(%a = %q0) -> (!quantum.bit) {
        %t = pbc.ppr ["Z"](8) %a : !quantum.bit
        %x = pbc.ppr ["X"](2) %t : !quantum.bit
        scf.yield %x : !quantum.bit
    }
    return %r : !quantum.bit
}

// -----

// Without a static trip count, D^n is unknown and the Cliffords stay in the loop. D^n could be
// applied after the loop by switching on n mod ord(D), but the resulting conditional Cliffords
// could neither be pushed further nor be absorbed into terminal measurements.

// CHECK-LABEL: @keep_in_dynamic_loop
func.func @keep_in_dynamic_loop(%q0: !quantum.bit, %n: index) -> !quantum.bit {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK: scf.for
    // CHECK:   pbc.ppr ["X"](8)
    // CHECK:   [[x:%.+]] = pbc.ppr ["X"](2)
    // CHECK:   scf.yield [[x]]
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %q0) -> (!quantum.bit) {
        %t = pbc.ppr ["X"](8) %a : !quantum.bit
        %x = pbc.ppr ["X"](2) %t : !quantum.bit
        scf.yield %x : !quantum.bit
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

// All cases of an scf.index_switch are conjugated, here inside a loop with a dynamic trip count.

// CHECK-LABEL: @through_index_switch
func.func @through_index_switch(%q0: !quantum.bit, %n: index, %gates: memref<?xindex>) -> !quantum.bit {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK: [[r:%.+]] = scf.for {{.*}} iter_args([[a:%.+]] = %arg0)
    // CHECK:   scf.index_switch
    // CHECK:   case 0 {
    // CHECK:     pbc.ppr ["Z"](-8) [[a]]
    // CHECK:   case 1 {
    // CHECK:     pbc.ppr ["Y"](8) [[a]]
    // CHECK:   default {
    // CHECK:     pbc.ppm ["X"] [[a]]
    // CHECK: [[y:%.+]] = pbc.ppr ["Y"](-4) [[r]]
    // CHECK: return [[y]]
    %0 = pbc.ppr ["Y"](-4) %q0 : !quantum.bit
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %0) -> (!quantum.bit) {
        %g = memref.load %gates[%i] : memref<?xindex>
        %b = scf.index_switch %g -> !quantum.bit
        case 0 {
            %x = pbc.ppr ["X"](8) %a : !quantum.bit
            scf.yield %x : !quantum.bit
        }
        case 1 {
            %y = pbc.ppr ["Y"](8) %a : !quantum.bit
            scf.yield %y : !quantum.bit
        }
        default {
            %m, %z = pbc.ppm ["Z"] %a : i1, !quantum.bit
            scf.yield %z : !quantum.bit
        }
        scf.yield %b : !quantum.bit
    }
    return %r : !quantum.bit
}

// -----

// A loop in one branch of an scf.if, while the other branch yields the qubit directly.

// CHECK-LABEL: @through_loop_in_branch
func.func @through_loop_in_branch(%q0: !quantum.bit, %n: index, %cond: i1) -> !quantum.bit {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK: [[r:%.+]] = scf.if %arg2
    // CHECK:   scf.for {{.*}} iter_args([[a:%.+]] = %arg0)
    // CHECK:     pbc.ppr ["X"](-8) [[a]]
    // CHECK: } else {
    // CHECK:   scf.yield %arg0
    // CHECK: [[z:%.+]] = pbc.ppr ["Z"](2) [[r]]
    // CHECK: return [[z]]
    %0 = pbc.ppr ["Z"](2) %q0 : !quantum.bit
    %r = scf.if %cond -> (!quantum.bit) {
        %l = scf.for %i = %c0 to %n step %c1 iter_args(%a = %0) -> (!quantum.bit) {
            %x = pbc.ppr ["X"](8) %a : !quantum.bit
            scf.yield %x : !quantum.bit
        }
        scf.yield %l : !quantum.bit
    } else {
        scf.yield %0 : !quantum.bit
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
    // CHECK:   pbc.ppr ["Z"](8)
    %0 = pbc.ppr ["X"](4) %q0 : !quantum.bit
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %0, %b = %q1) -> (!quantum.bit, !quantum.bit) {
        %t = pbc.ppr ["Z"](8) %a : !quantum.bit
        scf.yield %b, %t : !quantum.bit, !quantum.bit
    }
    return %r#0, %r#1 : !quantum.bit, !quantum.bit
}

// -----

// The wire leaves through different results of the scf.if: not pushed.

// CHECK-LABEL: @if_wire_moves
func.func @if_wire_moves(%q0: !quantum.bit, %q1: !quantum.bit, %cond: i1) -> (!quantum.bit, !quantum.bit) {
    // CHECK: [[s:%.+]] = pbc.ppr ["Z"](4) %arg0
    // CHECK: scf.if
    // CHECK:   scf.yield [[s]], %arg1
    // CHECK: } else {
    // CHECK:   scf.yield %arg1, [[s]]
    %0 = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %r:2 = scf.if %cond -> (!quantum.bit, !quantum.bit) {
        scf.yield %0, %q1 : !quantum.bit, !quantum.bit
    } else {
        scf.yield %q1, %0 : !quantum.bit, !quantum.bit
    }
    return %r#0, %r#1 : !quantum.bit, !quantum.bit
}

// -----

// Both words of a multiplexed PPM are conjugated, each with its own sign.

// CHECK-LABEL: @through_select_ppm
func.func @through_select_ppm(%q0: !quantum.bit, %s: i1) -> (!quantum.bit, i1) {
    // CHECK: [[m:%.+]], [[o:%.+]] = pbc.select.ppm (%arg1 ? ["Y"] : ["Z"](-)) %arg0
    // CHECK: [[x:%.+]] = pbc.ppr ["X"](4) [[o]]
    // CHECK: return [[x]], [[m]]
    %0 = pbc.ppr ["X"](4) %q0 : !quantum.bit
    %m, %1 = pbc.select.ppm (%s ? ["Z"] : ["Y"]) %0 : i1, !quantum.bit
    return %1, %m : !quantum.bit, i1
}

// -----

// While loops implement B (A B)^n, so both regions are conjugated.

// CHECK-LABEL: @through_while
func.func @through_while(%q0: !quantum.bit) -> !quantum.bit {
    // CHECK: [[r:%.+]] = scf.while ([[a:%.+]] = %arg0)
    // CHECK:   [[m:%.+]], [[b:%.+]] = pbc.ppm ["Y"](-) [[a]]
    // CHECK:   scf.condition([[m]]) [[b]]
    // CHECK: } do {
    // CHECK:   pbc.ppr ["X"](8)
    // CHECK: [[s:%.+]] = pbc.ppr ["Z"](4) [[r]]
    // CHECK: return [[s]]
    %0 = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %r = scf.while (%a = %0) : (!quantum.bit) -> !quantum.bit {
        %m, %b = pbc.ppm ["X"] %a : i1, !quantum.bit
        scf.condition(%m) %b : !quantum.bit
    } do {
    ^bb0(%c: !quantum.bit):
        %d = pbc.ppr ["Y"](8) %c : !quantum.bit
        scf.yield %d : !quantum.bit
    }
    return %r : !quantum.bit
}

// -----

// The wire does not return to its iter_arg position: not pushed.

// CHECK-LABEL: @while_wire_moves
func.func @while_wire_moves(%q0: !quantum.bit, %q1: !quantum.bit, %c: i1) -> (!quantum.bit, !quantum.bit) {
    // CHECK: [[s:%.+]] = pbc.ppr ["Z"](4) %arg0
    // CHECK: scf.while ({{.*}} = [[s]]
    %0 = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %r:2 = scf.while (%a = %0, %b = %q1) : (!quantum.bit, !quantum.bit) -> (!quantum.bit, !quantum.bit) {
        scf.condition(%c) %b, %a : !quantum.bit, !quantum.bit
    } do {
    ^bb0(%x: !quantum.bit, %y: !quantum.bit):
        scf.yield %x, %y : !quantum.bit, !quantum.bit
    }
    return %r#0, %r#1 : !quantum.bit, !quantum.bit
}

// -----

// Terminal Cliffords are absorbed into Pauli observables: a Hadamard maps Z to X, and a Pauli X
// maps Z to -Z, which negates the expectation value. Inserting into a register that is only
// deallocated discards the qubit.

// CHECK-LABEL: @absorb_into_expval
func.func @absorb_into_expval(%r: !quantum.reg) -> (f64, f64) attributes {quantum.node} {
    // CHECK: [[q0:%.+]] = quantum.extract %arg0[ 0]
    // CHECK: [[q1:%.+]] = quantum.extract %arg0[ 1]
    // CHECK: [[t:%.+]] = pbc.ppr ["Y"](-8) [[q0]]
    // CHECK-NOT: pbc.ppr
    // CHECK: [[o0:%.+]] = quantum.namedobs [[t]][ PauliX]
    // CHECK: [[e0:%.+]] = quantum.expval [[o0]]
    // CHECK: [[o1:%.+]] = quantum.namedobs [[q1]][ PauliZ]
    // CHECK: [[e1:%.+]] = quantum.expval [[o1]]
    // CHECK: [[n1:%.+]] = arith.negf [[e1]]
    // CHECK: return [[e0]], [[n1]]
    %q0 = quantum.extract %r[0] : !quantum.reg -> !quantum.bit
    %q1 = quantum.extract %r[1] : !quantum.reg -> !quantum.bit
    %a = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %b = pbc.ppr ["X"](4) %a : !quantum.bit
    %c = pbc.ppr ["Z"](4) %b : !quantum.bit
    %t = pbc.ppr ["Y"](8) %c : !quantum.bit
    %p = pbc.ppr ["X"](2) %q1 : !quantum.bit
    %o0 = quantum.namedobs %t[PauliZ] : !quantum.obs
    %e0 = quantum.expval %o0 : f64
    %o1 = quantum.namedobs %p[PauliZ] : !quantum.obs
    %e1 = quantum.expval %o1 : f64
    %r1 = quantum.insert %r[0], %t : !quantum.reg, !quantum.bit
    %r2 = quantum.insert %r1[1], %p : !quantum.reg, !quantum.bit
    quantum.dealloc %r2 : !quantum.reg
    return %e0, %e1 : f64, f64
}

// -----

// Signs propagate through tensor products into expectation values, but not into variances.

// CHECK-LABEL: @absorb_into_tensor_and_var
func.func @absorb_into_tensor_and_var(%q0: !quantum.bit, %q1: !quantum.bit) -> (f64, f64) attributes {quantum.node} {
    // CHECK-NOT: pbc.ppr
    // CHECK: [[o0:%.+]] = quantum.namedobs %arg0[ PauliZ]
    // CHECK: [[t:%.+]] = quantum.tensor [[o0]]
    // CHECK: [[e:%.+]] = quantum.expval [[t]]
    // CHECK: [[n:%.+]] = arith.negf [[e]]
    // CHECK: [[v:%.+]] = quantum.var [[o0]]
    // CHECK-NOT: arith.negf
    // CHECK: return [[n]], [[v]]
    %a = pbc.ppr ["X"](2) %q0 : !quantum.bit
    %o0 = quantum.namedobs %a[PauliZ] : !quantum.obs
    %o1 = quantum.namedobs %q1[PauliX] : !quantum.obs
    %t = quantum.tensor %o0, %o1 : !quantum.obs
    %e = quantum.expval %t : f64
    %v = quantum.var %o0 : f64
    quantum.dealloc_qb %a : !quantum.bit
    quantum.dealloc_qb %q1 : !quantum.bit
    return %e, %v : f64, f64
}

// -----

// Several observables on the same qubit are conjugated individually, and the identity is kept.

// CHECK-LABEL: @absorb_into_several_observables
func.func @absorb_into_several_observables(%q0: !quantum.bit) -> (f64, f64, f64) attributes {quantum.node} {
    // CHECK-NOT: pbc.ppr
    // CHECK: [[o0:%.+]] = quantum.namedobs %arg0[ PauliZ]
    // CHECK: [[e0:%.+]] = quantum.expval [[o0]]
    // CHECK: [[o1:%.+]] = quantum.namedobs %arg0[ PauliY]
    // CHECK: [[e1:%.+]] = quantum.expval [[o1]]
    // CHECK: [[n1:%.+]] = arith.negf [[e1]]
    // CHECK: [[o2:%.+]] = quantum.namedobs %arg0[ Identity]
    // CHECK: [[e2:%.+]] = quantum.expval [[o2]]
    // CHECK: return [[e0]], [[n1]], [[e2]]
    %a = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %o0 = quantum.namedobs %a[PauliZ] : !quantum.obs
    %e0 = quantum.expval %o0 : f64
    %o1 = quantum.namedobs %a[PauliX] : !quantum.obs
    %e1 = quantum.expval %o1 : f64
    %o2 = quantum.namedobs %a[Identity] : !quantum.obs
    %e2 = quantum.expval %o2 : f64
    quantum.dealloc_qb %a : !quantum.bit
    return %e0, %e1, %e2 : f64, f64, f64
}

// -----

// Computational basis probabilities, samples and counts only absorb diagonal Cliffords.

// CHECK-LABEL: @absorb_into_probs
func.func @absorb_into_probs(%q0: !quantum.bit, %q1: !quantum.bit) -> (tensor<4xf64>, tensor<10x2xf64>, tensor<4xi64>) attributes {quantum.node} {
    // CHECK-NOT: pbc.ppr ["Z"]
    // CHECK: [[b:%.+]] = pbc.ppr ["X"](4) %arg1
    // CHECK: quantum.compbasis qubits %arg0, [[b]]
    %a = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %b = pbc.ppr ["X"](4) %q1 : !quantum.bit
    %o = quantum.compbasis qubits %a, %b : !quantum.obs
    %p = quantum.probs %o : tensor<4xf64>
    %s = quantum.sample %o : tensor<10x2xf64>
    %e, %c = quantum.counts %o : tensor<4xf64>, tensor<4xi64>
    quantum.dealloc_qb %a : !quantum.bit
    quantum.dealloc_qb %b : !quantum.bit
    return %p, %s, %c : tensor<4xf64>, tensor<10x2xf64>, tensor<4xi64>
}

// -----

// Samples of a Pauli observable are eigenvalues of the observable, which a Clifford can negate.

// CHECK-LABEL: @keep_before_sampled_observable
func.func @keep_before_sampled_observable(%q0: !quantum.bit) -> tensor<10xf64> attributes {quantum.node} {
    // CHECK: [[a:%.+]] = pbc.ppr ["X"](2) %arg0
    // CHECK: quantum.namedobs [[a]][ PauliZ]
    %a = pbc.ppr ["X"](2) %q0 : !quantum.bit
    %o = quantum.namedobs %a[PauliZ] : !quantum.obs
    %s = quantum.sample %o : tensor<10xf64>
    quantum.dealloc_qb %a : !quantum.bit
    return %s : tensor<10xf64>
}

// -----

// The state is sensitive to every Clifford.

// CHECK-LABEL: @keep_before_state
func.func @keep_before_state(%q0: !quantum.bit) -> tensor<2xcomplex<f64>> attributes {quantum.node} {
    // CHECK: [[a:%.+]] = pbc.ppr ["Z"](4) %arg0
    // CHECK: quantum.compbasis qubits [[a]]
    %a = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %o = quantum.compbasis qubits %a : !quantum.obs
    %s = quantum.state %o : tensor<2xcomplex<f64>>
    quantum.dealloc_qb %a : !quantum.bit
    return %s : tensor<2xcomplex<f64>>
}

// -----

// The Hadamard observable is not a Pauli, so it cannot absorb a Clifford.

// CHECK-LABEL: @keep_before_hadamard_observable
func.func @keep_before_hadamard_observable(%q0: !quantum.bit) -> f64 attributes {quantum.node} {
    // CHECK: [[a:%.+]] = pbc.ppr ["Z"](4) %arg0
    // CHECK: quantum.namedobs [[a]][ Hadamard]
    %a = pbc.ppr ["Z"](4) %q0 : !quantum.bit
    %o = quantum.namedobs %a[Hadamard] : !quantum.obs
    %e = quantum.expval %o : f64
    quantum.dealloc_qb %a : !quantum.bit
    return %e : f64
}

// -----

// After passing the final PPM, the Clifford acts on a discarded qubit and is removed.

// CHECK-LABEL: @remove_after_final_ppm
func.func @remove_after_final_ppm(%r: !quantum.reg) -> i1 attributes {quantum.node} {
    // CHECK: [[q:%.+]] = quantum.extract
    // CHECK: [[m:%.+]], [[o:%.+]] = pbc.ppm ["Y"] [[q]]
    // CHECK-NOT: pbc.ppr
    // CHECK: quantum.insert {{.*}}, [[o]]
    %q = quantum.extract %r[0] : !quantum.reg -> !quantum.bit
    %a = pbc.ppr ["X"](4) %q : !quantum.bit
    %m, %b = pbc.ppm ["Z"] %a : i1, !quantum.bit
    %r1 = quantum.insert %r[0], %b : !quantum.reg, !quantum.bit
    quantum.dealloc %r1 : !quantum.reg
    return %m : i1
}

// -----

// The qubit is extracted again after the insertion, so the Clifford stays.

// CHECK-LABEL: @keep_if_reextracted
func.func @keep_if_reextracted(%r: !quantum.reg) -> !quantum.reg attributes {quantum.node} {
    // CHECK: [[q:%.+]] = quantum.extract
    // CHECK: [[a:%.+]] = pbc.ppr ["X"](4) [[q]]
    // CHECK: quantum.insert {{.*}}, [[a]]
    %q = quantum.extract %r[0] : !quantum.reg -> !quantum.bit
    %a = pbc.ppr ["X"](4) %q : !quantum.bit
    %r1 = quantum.insert %r[0], %a : !quantum.reg, !quantum.bit
    %q2 = quantum.extract %r1[0] : !quantum.reg -> !quantum.bit
    %b = pbc.ppr ["Z"](8) %q2 : !quantum.bit
    %r2 = quantum.insert %r1[0], %b : !quantum.reg, !quantum.bit
    return %r2 : !quantum.reg
}

// -----

// Under control, a Clifford on a fresh qubit entangles it with the controls, so it is not removed
// when the qubit is discarded. Fusion is still allowed, as it keeps the global phase.

// CHECK-LABEL: @keep_discarded_under_ctrl
func.func @keep_discarded_under_ctrl(%ctrl: !quantum.bit, %q: !quantum.bit) -> (!quantum.bit, !quantum.bit) attributes {quantum.node} {
    %true = arith.constant true
    // CHECK: quantum.ctrl
    // CHECK:   [[w:%.+]] = quantum.alloc_qb
    // CHECK:   [[x:%.+]] = pbc.ppr ["X"](2) [[w]]
    // CHECK:   quantum.dealloc_qb [[x]]
    // CHECK:   [[z:%.+]] = pbc.ppr ["Z"](2)
    // CHECK:   quantum.yield [[z]]
    %outc, %outq = quantum.ctrl(%ctrl) ctrlvals(%true) (%q) : !quantum.bit -> !quantum.bit {
    ^bb0(%arg0: !quantum.bit):
        %w = quantum.alloc_qb : !quantum.bit
        %x = pbc.ppr ["X"](2) %w : !quantum.bit
        quantum.dealloc_qb %x : !quantum.bit
        %s = pbc.ppr ["Z"](4) %arg0 : !quantum.bit
        %t = pbc.ppr ["Z"](4) %s : !quantum.bit
        quantum.yield %t : !quantum.bit
    }
    return %outc, %outq : !quantum.bit, !quantum.bit
}

// -----

// A function without the quantum.node attribute might be called under control, so the same holds.

// CHECK-LABEL: @keep_discarded_in_subroutine
func.func @keep_discarded_in_subroutine(%q: !quantum.bit) {
    // CHECK: [[w:%.+]] = quantum.alloc_qb
    // CHECK: [[x:%.+]] = pbc.ppr ["X"](2) [[w]]
    // CHECK: quantum.dealloc_qb [[x]]
    // CHECK: pbc.ppr ["Z"](4) %arg0
    %w = quantum.alloc_qb : !quantum.bit
    %x = pbc.ppr ["X"](2) %w : !quantum.bit
    quantum.dealloc_qb %x : !quantum.bit
    %z = pbc.ppr ["Z"](4) %q : !quantum.bit
    return
}

// -----

// Register insertion stops the push.

// CHECK-LABEL: @stop_at_insert
func.func @stop_at_insert(%reg: !quantum.reg) -> !quantum.reg attributes {quantum.node} {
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
    // CHECK: [[pi:%.+]] = arith.constant {{-?}}3.14159
    // CHECK: quantum.gphase([[pi]])
    // CHECK-NOT: pbc.ppr
    // CHECK: return %arg0
    %0 = pbc.ppr ["Z"](2) %q0 : !quantum.bit
    %1 = pbc.ppr ["Z"](2) %0 : !quantum.bit
    return %1 : !quantum.bit
}

// -----

// Fusion: exp(-i pi/4 I) = GlobalPhase(pi/4), as GlobalPhase(theta) = exp(-i theta).

// CHECK-LABEL: @fuse_identity_axis
func.func @fuse_identity_axis(%q0: !quantum.bit) -> !quantum.bit {
    // CHECK: [[phase:%.+]] = arith.constant 0.78539816339744828
    // CHECK: quantum.gphase([[phase]])
    // CHECK-NOT: pbc.ppr
    // CHECK: return %arg0
    %0 = pbc.ppr ["I"](4) %q0 : !quantum.bit
    return %0 : !quantum.bit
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
