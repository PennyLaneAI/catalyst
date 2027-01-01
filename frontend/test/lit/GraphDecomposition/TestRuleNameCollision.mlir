// Copyright 2026 Xanadu Quantum Technologies Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{inline-rule-body gate-set=testRZ=1.0,testRY=1.0 fixed-decomps=testHadamard=h_to_rz_ry bytecode-rules="%PRECOMPILED_BYTECODE_PATH"})' %s | FileCheck %s

// A name collision with an independently compiled rule must not hide the library rule.
// CHECK-LABEL: func.func @circuit
// CHECK-NOT: quantum.custom "testHadamard"
// CHECK: quantum.custom "testRZ"
// CHECK: quantum.custom "testRY"
func.func @circuit(%q: !quantum.bit) -> !quantum.bit {
    %out = quantum.custom "testHadamard"() %q : !quantum.bit
    return %out : !quantum.bit
}

// CHECK-LABEL: func.func {{.*}}@__builtin_h_to_rz_ry()
// CHECK-SAME: target_gate = #quantum.op_specialization<"Unrelated", wires = [wires: 1]>
func.func private @__builtin_h_to_rz_ry() attributes {
    frontend_name = "h_to_rz_ry",
    resources = {operations = []},
    target_gate = #quantum.op_specialization<"Unrelated", wires = [wires: 1]>
} {
    return
}

// CHECK-LABEL: func.func {{.*}}@__builtin_h_to_rz_ry_0(
// CHECK-SAME: frontend_name = "h_to_rz_ry"
// CHECK-SAME: target_gate = #quantum.op_specialization<"testHadamard", wires = [wires: 1]>
