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

// Test that resource-estimate counts an operation whose number of wires is only known at run time.

// RUN: catalyst --tool=opt --pass-pipeline='builtin.module(resource-estimate{output-json gate-set=Hadamard=1.0,MeasureMany=1.0})' %s -o /dev/null | FileCheck %s

// CHECK-LABEL: "circuit"
// CHECK: "quantum_operations"
// CHECK:   "-1"
// CHECK-DAG:   "Hadamard": 1
// CHECK-DAG:   "MeasureMany": 1
func.func public @circuit(%wires: tensor<?xi64>) attributes {quantum.node} {
    %reg = quantum.alloc(4) : !quantum.reg
    %q = quantum.extract %reg[0] : !quantum.reg -> !quantum.bit
    %h = quantum.custom "Hadamard"() %q : !quantum.bit
    %reg1 = quantum.insert %reg[0], %h : !quantum.reg, !quantum.bit
    %m, %out = quantum.measurement "MeasureMany"() quregs(%reg1) indices(%wires: tensor<?xi64>) qubit_map = {wires = [0]} : (tensor<?xi1>, !quantum.reg)
    quantum.dealloc %out : !quantum.reg
    return
}
