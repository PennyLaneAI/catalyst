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

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=testRZ=1.0 fixed-decomps={"Adjoint(testRot)" = "distribute"}})' %s | FileCheck %s

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=testRZ=1.0 exclude-decomps={"Adjoint(testRot)" = ["dedicated"]}})' %s | FileCheck %s

// The more expensive `distribute` rule must be chosen, as it is the only one allowed.

// CHECK-LABEL: func.func @circuit(
func.func @circuit(%q: !quantum.bit) -> !quantum.bit {
  // CHECK-NOT: call @dedicated
  // CHECK: call @distribute
  // CHECK-NOT: call @dedicated
  // CHECK: return
  %out = quantum.custom "testRot"() %q adj : !quantum.bit
  return %out : !quantum.bit
}

// Adjoint(testRot) -> testRZ (cost 1).
func.func private @dedicated(%q: !quantum.bit) -> !quantum.bit attributes {
    target_gate = #quantum.op_specialization<"testRot", wires = [wires: 1], adjoint>, frontend_name = "dedicated",
    resources = {operations = [[#quantum.op_specialization<"testRZ", wires = [wires: 1]>, 1]]} } {
  %o = quantum.custom "testRZ"() %q : !quantum.bit
  return %o : !quantum.bit
}

// Adjoint(testRot) -> Adjoint(testRZ) Adjoint(testRZ) -> testRZ testRZ (cost 2).
func.func private @distribute(%q: !quantum.bit) -> !quantum.bit attributes {
    target_gate = #quantum.op_specialization<"testRot", wires = [wires: 1], adjoint>, frontend_name = "distribute",
    resources = {operations = [[#quantum.op_specialization<"testRZ", wires = [wires: 1], adjoint>, 2]]} } {
  %a = quantum.custom "testRZ"() %q adj : !quantum.bit
  %b = quantum.custom "testRZ"() %a adj : !quantum.bit
  return %b : !quantum.bit
}

func.func private @adj_rz(%q: !quantum.bit) -> !quantum.bit attributes {
    target_gate = #quantum.op_specialization<"testRZ", wires = [wires: 1], adjoint>,
    resources = {operations = [[#quantum.op_specialization<"testRZ", wires = [wires: 1]>, 1]]} } {
  %o = quantum.custom "testRZ"() %q : !quantum.bit
  return %o : !quantum.bit
}
