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

// --use-nameloc-as-prefix applies to the IR saved after each pass and pipeline, not only to the
// output.

// RUN: rm -rf %t && mkdir -p %t/module %t/op %t/default
// RUN: catalyst --tool=opt %s --catalyst-pipeline="pipe1(merge-rotations)" --use-nameloc-as-prefix --save-ir-after-each=pass --workspace=%t/module -o %t/module/out.mlir
// RUN: FileCheck %s --check-prefix=CHECK-NAMED --input-file=%t/module/1_pipe1/1_MergeRotationsPass.mlir
// RUN: FileCheck %s --check-prefix=CHECK-NAMED --input-file=%t/module/1_Afterpipe1.mlir
// RUN: FileCheck %s --check-prefix=CHECK-NAMED --input-file=%t/module/out.mlir

// With --dump-module-scope=false, a pass on a function saves only that function.
// RUN: catalyst --tool=opt %s --catalyst-pipeline="pipe1(func.func(merge-rotations))" --use-nameloc-as-prefix --save-ir-after-each=pass --dump-module-scope=false --workspace=%t/op -o %t/op/out.mlir
// RUN: FileCheck %s --check-prefixes=CHECK-OP,CHECK-NAMED --input-file=%t/op/1_pipe1/1_MergeRotationsPass_circuit.mlir

// RUN: catalyst --tool=opt %s --catalyst-pipeline="pipe1(merge-rotations)" --save-ir-after-each=pass --workspace=%t/default -o %t/default/out.mlir
// RUN: FileCheck %s --check-prefix=CHECK-NUMBERED --input-file=%t/default/1_pipe1/1_MergeRotationsPass.mlir

func.func @circuit(%theta: f64 loc("theta"), %phi: f64 loc("phi")) -> !quantum.bit {
    %0 = quantum.alloc( 1) : !quantum.reg loc("reg")
    %1 = quantum.extract %0[ 0] : !quantum.reg -> !quantum.bit loc("qubit")
    %2 = quantum.custom "RX"(%theta) %1 : !quantum.bit loc("rx_a")
    %3 = quantum.custom "RX"(%phi) %2 : !quantum.bit loc("rx_b")
    return %3 : !quantum.bit
}

// CHECK-OP-NOT: module
// CHECK-NAMED: func.func @circuit(%theta: f64, %phi: f64)
// CHECK-NAMED: %reg = quantum.alloc
// CHECK-NAMED: %qubit = quantum.extract %reg
// CHECK-NAMED: [[SUM:%rx_b[_0-9]*]] = arith.addf %theta, %phi
// CHECK-NAMED: quantum.custom "RX"([[SUM]]) %qubit

// CHECK-NUMBERED: func.func @circuit(%arg0: f64, %arg1: f64)
// CHECK-NUMBERED: arith.addf %arg0, %arg1
