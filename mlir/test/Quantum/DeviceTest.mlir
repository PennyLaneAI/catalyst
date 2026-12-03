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

// RUN: quantum-opt %s | quantum-opt | FileCheck %s
// RUN: quantum-opt --mlir-print-op-generic %s | quantum-opt | FileCheck %s

// CHECK-LABEL: @device
func.func @device(%shots: i64) {
  // CHECK: quantum.device shots(%{{.*}}) ["lib.so", "my.device", "{}"]
  quantum.device shots(%shots) ["lib.so", "my.device", "{}"]

  // CHECK: quantum.device ["lib.so", "my.device", "{}", "/tmp/resources.json"]
  quantum.device ["lib.so", "my.device", "{}", "/tmp/resources.json"]

  // CHECK: quantum.device shots(%{{.*}}) ["lib.so", "my.device", "{}", "/tmp/resources.json"] {auto_qubit_management}
  quantum.device shots(%shots) ["lib.so", "my.device", "{}", "/tmp/resources.json"] {auto_qubit_management}

  return
}
