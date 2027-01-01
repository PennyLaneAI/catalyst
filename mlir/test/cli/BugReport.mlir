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

// RUN: not --crash catalyst --tool=opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=PauliX=1.0})' %s 2>&1 | FileCheck %s
// RUN: not --crash quantum-opt --pass-pipeline='builtin.module(graph-decomposition{gate-set=PauliX=1.0})' %s 2>&1 | FileCheck %s

// An unsatisfiable decomposition triggers a native compiler crash in both tools.
// Piped stderr must contain the Catalyst report message without ANSI color codes,
// followed by the crash backtrace.
// CHECK: {{^}}PLEASE submit a bug report to https://github.com/PennyLaneAI/catalyst/issues/ and include the crash backtrace and instructions to reproduce the bug.{{$}}
// CHECK-NEXT: Stack dump:

func.func @circuit(%q: !quantum.bit) -> !quantum.bit {
    %out = quantum.custom "CrashGate"() %q : !quantum.bit
    return %out : !quantum.bit
}

func.func private @crash_gate_decomp(%q: !quantum.bit) -> !quantum.bit attributes {
    target_gate = #quantum.op_specialization<"CrashGate", wires = [wires: 1]>,
    resources = {operations = [[#quantum.op_specialization<"UnsupportedGate", wires = [wires: 1]>, 1]]}
} {
    %out = quantum.custom "UnsupportedGate"() %q : !quantum.bit
    return %out : !quantum.bit
}
