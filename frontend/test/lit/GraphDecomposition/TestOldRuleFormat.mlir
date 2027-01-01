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

// Test that graph-decomposition rejects rules that don't give their target gate and the operators
// they produce as operator specializations, e.g. as graph op ids or gate names.

// RUN: split-file %s %t
// RUN: not catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=testPauliX=1.0})' %t/gate_name.mlir 2>&1 | FileCheck %s --check-prefix=GATE-NAME
// RUN: not catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=testPauliX=1.0})' %t/graph_op_id.mlir 2>&1 | FileCheck %s --check-prefix=GRAPH-OP-ID

//--- gate_name.mlir

// GATE-NAME: Cannot parse decomposition rule gate_name_rule without an operator specialization as its `target_gate` attribute.
func.func @circuit(%q: !quantum.bit) -> !quantum.bit {
  %out = quantum.custom "testHadamard"() %q : !quantum.bit
  return %out : !quantum.bit
}

func.func private @gate_name_rule(%q: !quantum.bit) -> !quantum.bit attributes {target_gate = "testHadamard"} {
  %q0 = quantum.custom "testPauliX"() %q : !quantum.bit
  return %q0 : !quantum.bit
}

//--- graph_op_id.mlir

// GRAPH-OP-ID: Cannot parse resource for decomposition rule graph_op_id_rule without `operations`, a list of [specialization, count] pairs.
func.func @circuit(%q: !quantum.bit) -> !quantum.bit {
  %out = quantum.custom "testHadamard"() %q : !quantum.bit
  return %out : !quantum.bit
}

func.func private @graph_op_id_rule(%q: !quantum.bit) -> !quantum.bit attributes {target_gate = #quantum.op_specialization<"testHadamard", wires = [wires: 1]>, resources = {operations = {"testPauliX{}{wires:1}{}" = 1 : i64}}} {
  %q0 = quantum.custom "testPauliX"() %q : !quantum.bit
  return %q0 : !quantum.bit
}
