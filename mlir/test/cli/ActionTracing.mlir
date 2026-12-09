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

// The MLIR action tracing options apply to the passes the driver runs.

// RUN: catalyst --tool=opt %s --catalyst-pipeline="pipe1(cancel-inverses)" --log-actions-to=- -o %t.mlir | FileCheck %s --check-prefix=CHECK-LOG
// RUN: catalyst --tool=opt %s --catalyst-pipeline="pipe1(cancel-inverses)" --profile-actions-to=%t.json -o %t.mlir
// RUN: FileCheck %s --check-prefix=CHECK-PROFILE --input-file=%t.json
// RUN: catalyst --tool=opt %s --catalyst-pipeline="pipe1(cancel-inverses)" | FileCheck %s --check-prefix=CHECK-ALL
// RUN: catalyst --tool=opt %s --catalyst-pipeline="pipe1(cancel-inverses)" --mlir-debug-counter=apply-pattern-skip=0,apply-pattern-count=0 | FileCheck %s --check-prefix=CHECK-NONE

func.func @circuit() -> !quantum.bit {
    %0 = quantum.alloc( 1) : !quantum.reg
    %1 = quantum.extract %0[ 0] : !quantum.reg -> !quantum.bit
    %2 = quantum.custom "Hadamard"() %1 : !quantum.bit
    %3 = quantum.custom "Hadamard"() %2 : !quantum.bit
    return %3 : !quantum.bit
}

// CHECK-LOG: Action `pass-execution` running `CancelInversesPass`
// CHECK-LOG: Action `apply-pattern pattern: {{.*}}quantum.custom "Hadamard"
// CHECK-LOG: completed `apply-pattern`
// CHECK-LOG: completed `pass-execution`

// CHECK-PROFILE: "name": "pass-execution"{{.*}}running `CancelInversesPass`
// CHECK-PROFILE: "name": "apply-pattern"

// Without a debug counter, the pass cancels both Hadamard gates.
// CHECK-ALL-LABEL: func.func @circuit
// CHECK-ALL-NOT: quantum.custom

// A debug counter that allows no pattern application keeps both Hadamard gates.
// CHECK-NONE-LABEL: func.func @circuit
// CHECK-NONE-COUNT-2: quantum.custom "Hadamard"
