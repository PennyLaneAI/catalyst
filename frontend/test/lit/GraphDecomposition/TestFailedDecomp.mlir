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

// RUN: not --crash catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=testPauliX=1.0})' %s 2>&1 | FileCheck %s
// RUN: not --crash quantum-opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=testPauliX=1.0})' %s 2>&1 | FileCheck %s

func.func @circuit(%q0: !quantum.bit) {
    %pi = arith.constant 3.14 : f64
    %out = quantum.custom "failure"() %q0 : !quantum.bit

    // CHECK: GraphSolverFailedError
    // CHECK: Decomposition rule not found for operator 'failure{}{wires:1}{}'
    // CHECK: PLEASE submit a bug report to https://github.com/PennyLaneAI/catalyst/issues/
    // CHECK-SAME: and include the crash backtrace and instructions to reproduce the bug.
    // CHECK-NEXT: Stack dump:
    return
}

func.func private @fail_decomp(%q: !quantum.bit) -> !quantum.bit attributes { target_gate = "failure{}{wires:1}{}", resources = { operations = {"impossible"=1}}} {
  %out = quantum.custom "impossible"() %q : !quantum.bit
  return %out : !quantum.bit
}
