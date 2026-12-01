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

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=testRX=2.0,testRZ=1.0 fixed-decomps=testHadamard=fixed_decomp output-json output-fname=%t.json})' %s -o /dev/null
// RUN: FileCheck %s --input-file=%t.json

// CHECK: "version": 1
// CHECK: "status": "solved"
// CHECK: "gateset"
// CHECK-DAG: "testRX": 2
// CHECK-DAG: "testRZ": 1
// CHECK: "roots"
// CHECK: "testHadamard{}{wires:1}{}"
// CHECK: "rules"
// CHECK: "rule_id": "fixed_decomp"
// CHECK: "frontend_name": "fixed_decomp"
// CHECK: "solution"
// CHECK: "testHadamard{}{wires:1}{}"
// CHECK: "chosen_rule_id": "fixed_decomp"
// CHECK: "total_cost"
// CHECK: "basis_counts"

func.func @circuit() {
    %q = quantum.alloc_qb : !quantum.bit
    %qout = quantum.custom "testHadamard"() %q : !quantum.bit
    quantum.dealloc_qb %qout : !quantum.bit
    return
}

func.func private @fixed_decomp(%q0 : !quantum.bit) -> !quantum.bit attributes {target_gate = "testHadamard{}{wires:1}{}", frontend_name = "fixed_decomp", resources = { operations = { "testRX{0:[f64]}{wires:1}{}"=2, "testRZ{0:[f64]}{wires:1}{}"=1}}} {
    %cst = arith.constant 1.5707963267948966 : f64
    %q1 = quantum.custom "testRX"(%cst) %q0 : !quantum.bit
    %q2 = quantum.custom "testRZ"(%cst) %q1 : !quantum.bit
    %q3 = quantum.custom "testRX"(%cst) %q2 : !quantum.bit
    return %q3 : !quantum.bit
}
