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

// Test that resource-estimate counts the operations outside the decomposition graph, such as
// mid-circuit measurements and Pauli product rotations, under their detailed resource names.

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(resource-estimate{output-json gate-set=Hadamard=1.0})' %s -o /dev/null | FileCheck %s

// CHECK-LABEL: "circuit"
// CHECK: "quantum_operations"
// CHECK-NEXT:   "1"
// CHECK-NEXT:     "Hadamard": 1
// CHECK-NEXT:     "MidCircuitMeasure": 2
// CHECK:        "2"
// CHECK-NEXT:     "PPR-pi/4[X,Z]": 1
// CHECK-NEXT:     "PPR-pi/4[Z,Z]": 1
func.func public @circuit() attributes {quantum.node} {
    %q0 = quantum.alloc_qb : !quantum.bit
    %q1 = quantum.alloc_qb : !quantum.bit
    %h = quantum.custom "Hadamard"() %q0 : !quantum.bit
    %m0, %a = quantum.measure %h : i1, !quantum.bit
    %m1, %b = quantum.measure %q1 : i1, !quantum.bit
    %p:2 = pbc.ppr ["X", "Z"](4) %a, %b : !quantum.bit, !quantum.bit
    %r:2 = pbc.ppr ["Z", "Z"](4) %p#0, %p#1 : !quantum.bit, !quantum.bit
    quantum.dealloc_qb %r#0 : !quantum.bit
    quantum.dealloc_qb %r#1 : !quantum.bit
    return
}
