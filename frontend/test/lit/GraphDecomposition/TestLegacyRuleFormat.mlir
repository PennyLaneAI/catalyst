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

// Test that graph-decomposition and resource-estimate accept rules that name their target and
// resources by graph op id or by gate name, as rules did before operator signatures.

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=testRZ=1.0})' %s | FileCheck %s
// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(resource-estimate{output-json gate-set=testRZ=1.0})' %s -o /dev/null | FileCheck %s --check-prefix=EST

// CHECK-LABEL: func.func public @circuit(
// CHECK-SAME:  [[T:%.+]]: f64
// CHECK: [[Q:%.+]] = quantum.extract
// CHECK: [[O:%.+]] = call @adj_rz_0([[T]], [[Q]])
// CHECK: quantum.insert {{.*}}, [[O]]

// EST-LABEL: "circuit"
// EST: "quantum_operations"
// EST:   "-1"
// EST:       "testRZ": 1
func.func public @circuit(%theta: f64) attributes {quantum.node} {
  %r = quantum.alloc( 1) : !quantum.reg
  %q = quantum.extract %r[ 0] : !quantum.reg -> !quantum.bit
  %out = quantum.custom "testRZ"(%theta) %q adj : !quantum.bit
  %r1 = quantum.insert %r[ 0], %out : !quantum.reg, !quantum.bit
  quantum.dealloc %r1 : !quantum.reg
  return
}

func.func private @adj_rz(%theta: f64, %q: !quantum.bit) -> !quantum.bit attributes {
    target_gate = "Adjoint(testRZ){0:[f64]}{wires:1}{}",
    resources = {operations = {"testRZ{0:[f64]}{wires:1}{}" = 1 : i64}}} {
  %neg = arith.negf %theta : f64
  %o = quantum.custom "testRZ"(%neg) %q : !quantum.bit
  return %o : !quantum.bit
}

// A rule that names its target by gate name alone matches no graph op id, so the graph never
// chooses it, but it is accepted.
func.func private @h_to_rz(%q: !quantum.bit) -> !quantum.bit attributes {
    target_gate = "testH",
    resources = {operations = {testRZ = 2 : i64}}} {
  %pi = arith.constant 3.14 : f64
  %0 = quantum.custom "testRZ"(%pi) %q : !quantum.bit
  %1 = quantum.custom "testRZ"(%pi) %0 : !quantum.bit
  return %1 : !quantum.bit
}
