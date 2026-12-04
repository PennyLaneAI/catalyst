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

// Explicit preservation, automatic PBC targeting, and a later graph with no preservation option.
// RUN: quantum-opt --split-input-file --pass-pipeline='builtin.module(graph-decomposition{preserve-swaps inline-rule-body gate-set=CNOT=1.0,C(SWAP)=1.0 fixed-decomps=SWAP=swap_to_cnot})' %s | FileCheck %s
// RUN: quantum-opt --split-input-file --pass-pipeline='builtin.module(graph-decomposition{inline-rule-body gate-set="PPR_2"=1.0,CNOT=1.0,C(SWAP)=1.0 fixed-decomps=SWAP=swap_to_cnot})' %s | FileCheck %s
// RUN: quantum-opt --split-input-file --pass-pipeline='builtin.module(graph-decomposition{preserve-swaps inline-rule-body gate-set=testIdentity=1.0,C(SWAP)=1.0},graph-decomposition{inline-rule-body gate-set=CNOT=1.0,C(SWAP)=1.0})' %s | FileCheck %s
// RUN: quantum-opt --split-input-file --pass-pipeline='builtin.module(resource-estimate{output-json gate-set=PPR_2=1.0,CNOT=1.0,C(SWAP)=1.0})' %s -o /dev/null | FileCheck %s --check-prefix=ESTIMATE --implicit-check-not='"SWAP"' --implicit-check-not='"Adjoint(SWAP)"'

// Free SWAPs win over fixed decompositions; quantum-controlled SWAP remains a gate.
// ESTIMATE-LABEL: "circuit": {
// ESTIMATE: "quantum_operations": {
// ESTIMATE-NEXT: "-1": {
// ESTIMATE-NEXT: "1C(SWAP)": 1,
// ESTIMATE-NEXT: "CNOT": 2
// ESTIMATE-NEXT: }
// CHECK-LABEL: func.func @circuit(
func.func @circuit(%q0: !quantum.bit, %q1: !quantum.bit, %ctrl: !quantum.bit) -> (!quantum.bit, !quantum.bit, !quantum.bit) attributes {llvm.emit_c_interface} {
    %true = arith.constant true
    // CHECK: quantum.custom "SWAP"() {{.*}} {catalyst.free_swap}
    %q:2 = quantum.custom "SWAP"() %q0, %q1 : !quantum.bit, !quantum.bit
    // CHECK: quantum.custom "SWAP"() {{.*}} {catalyst.free_swap}
    %adj:2 = quantum.custom "SWAP"() %q#0, %q#1 adj : !quantum.bit, !quantum.bit
    // CHECK: quantum.custom "SWAP"() {{%[^,]+}}, {{%[^ ]+}} ctrls(
    %cq:2, %cout = quantum.custom "SWAP"() %adj#0, %adj#1 ctrls(%ctrl) ctrlvals(%true) : !quantum.bit, !quantum.bit ctrls !quantum.bit
    // The selected rule introduces another SWAP after graph preparation.
    // CHECK-NOT: quantum.custom "testPermutation"
    // CHECK: [[SWAP:%.+]]:2 = quantum.custom "SWAP"() {{.*}} {catalyst.free_swap}
    %late:2 = quantum.custom "testPermutation"() %cq#0, %cq#1 : !quantum.bit, !quantum.bit
    // In the two-pass run, only the second graph decomposes this gate.
    // CHECK: quantum.custom "CNOT"() [[SWAP]]#0, [[SWAP]]#1
    // CHECK: quantum.custom "CNOT"
    // CHECK-NOT: quantum.custom "testIdentity"
    %id:2 = quantum.custom "testIdentity"() %late#0, %late#1 : !quantum.bit, !quantum.bit
    // CHECK: return
    return %id#0, %id#1, %cout : !quantum.bit, !quantum.bit, !quantum.bit
}

func.func private @swap_to_cnot(%q0: !quantum.bit, %q1: !quantum.bit) -> (!quantum.bit, !quantum.bit) attributes {
    target_gate = "SWAP{}{wires:2}{}", frontend_name = "swap_to_cnot",
    resources = {operations = {"CNOT{}{wires:2}{}" = 3 : i64}}} {
    %a:2 = quantum.custom "CNOT"() %q0, %q1 : !quantum.bit, !quantum.bit
    %b:2 = quantum.custom "CNOT"() %a#1, %a#0 : !quantum.bit, !quantum.bit
    %c:2 = quantum.custom "CNOT"() %b#1, %b#0 : !quantum.bit, !quantum.bit
    return %c#0, %c#1 : !quantum.bit, !quantum.bit
}

func.func private @permutation_to_swap(%q0: !quantum.bit, %q1: !quantum.bit) -> (!quantum.bit, !quantum.bit) attributes {
    target_gate = "testPermutation{}{wires:2}{}",
    resources = {operations = {"SWAP{}{wires:2}{}" = 1 : i64}}} {
    %q:2 = quantum.custom "SWAP"() %q0, %q1 : !quantum.bit, !quantum.bit
    return %q#0, %q#1 : !quantum.bit, !quantum.bit
}

func.func private @identity_to_cnot(%q0: !quantum.bit, %q1: !quantum.bit) -> (!quantum.bit, !quantum.bit) attributes {
    target_gate = "testIdentity{}{wires:2}{}",
    resources = {operations = {"CNOT{}{wires:2}{}" = 2 : i64}}} {
    %a:2 = quantum.custom "CNOT"() %q0, %q1 : !quantum.bit, !quantum.bit
    %b:2 = quantum.custom "CNOT"() %a#0, %a#1 : !quantum.bit, !quantum.bit
    return %b#0, %b#1 : !quantum.bit, !quantum.bit
}

// -----

// An empty selected rule set still marks SWAPs, including those under adjoint.
func.func @empty_entry() attributes {llvm.emit_c_interface} {
    return
}
// CHECK-LABEL: func.func private @unused_adjoint(
func.func private @unused_adjoint(%q0: !quantum.bit, %q1: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    // CHECK: quantum.adjoint
    %out:2 = quantum.adjoint(%q0, %q1) : !quantum.bit, !quantum.bit {
    ^bb0(%a: !quantum.bit, %b: !quantum.bit):
        // CHECK: quantum.custom "SWAP"() {{.*}} {catalyst.free_swap}
        %swap:2 = quantum.custom "SWAP"() %a, %b : !quantum.bit, !quantum.bit
        quantum.yield %swap#0, %swap#1 : !quantum.bit, !quantum.bit
    }
    return %out#0, %out#1 : !quantum.bit, !quantum.bit
}
