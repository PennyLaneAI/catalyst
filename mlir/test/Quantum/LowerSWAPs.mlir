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

// RUN: split-file %s %t
// RUN: quantum-opt %s --lower-swaps | FileCheck %s --check-prefixes=CHECK,LOWER
// RUN: quantum-opt %s --lower-swaps --modifiers-lowering --lower-swaps | FileCheck %s --check-prefixes=CHECK,MOD
// RUN: quantum-opt %s --resource-analysis=output-json -o /dev/null | FileCheck %s --check-prefix=RESOURCE
// RUN: quantum-opt %s --modifiers-lowering | FileCheck %s --check-prefix=SCOPE
// RUN: quantum-opt %t/controlled.mlir --lower-swaps --modifiers-lowering --convert-arith-to-llvm --convert-quantum-to-llvm | FileCheck %s --check-prefix=LLVM

//--- lowering.mlir
// Keep logical output order until LLVM lowering, including a gate-level adjoint.
// CHECK-LABEL: @flat
// CHECK: [[FIRST:%.+]]:2 = quantum.custom "SWAP"() %arg0, %arg1 {catalyst.free_swap}
// CHECK: [[SECOND:%.+]]:2 = quantum.custom "SWAP"() [[FIRST]]#0, [[FIRST]]#1 adj {catalyst.free_swap}
// CHECK: [[Z:%.+]] = quantum.custom "PauliZ"() [[SECOND]]#0
// CHECK: return [[Z]], [[SECOND]]#1
func.func @flat(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %first:2 = quantum.custom "SWAP"() %lhs, %rhs : !quantum.bit, !quantum.bit
    %second:2 = quantum.custom "SWAP"() %first#0, %first#1 adj : !quantum.bit, !quantum.bit
    %z = quantum.custom "PauliZ"() %second#0 : !quantum.bit
    return %z, %second#1 : !quantum.bit, !quantum.bit
}

// RESOURCE-LABEL: "controlled_gate": {
// RESOURCE: "1C(SWAP)": 1
// CHECK-LABEL: @controlled_gate
// CHECK: quantum.custom "SWAP"() %arg0, %arg1 ctrls(%arg2) ctrlvals(
// CHECK-NOT: catalyst.free_swap
// CHECK: return
func.func @controlled_gate(%lhs: !quantum.bit, %rhs: !quantum.bit, %ctrl: !quantum.bit)
    -> (!quantum.bit, !quantum.bit, !quantum.bit) {
    %true = arith.constant true
    %swap:2, %out_ctrl = quantum.custom "SWAP"() %lhs, %rhs ctrls(%ctrl) ctrlvals(%true) : !quantum.bit, !quantum.bit ctrls !quantum.bit
    return %swap#0, %swap#1, %out_ctrl : !quantum.bit, !quantum.bit, !quantum.bit
}

// SWAP is self-adjoint, so marking inside an adjoint region is safe.
// CHECK-LABEL: @adjoint_region
// LOWER: quantum.adjoint
// MOD-NOT: quantum.adjoint
// CHECK: quantum.custom "SWAP"() {{.*}} {catalyst.free_swap}
// CHECK: return
func.func @adjoint_region(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %out:2 = quantum.adjoint(%lhs, %rhs) : !quantum.bit, !quantum.bit {
    ^bb0(%a: !quantum.bit, %b: !quantum.bit):
        %swap:2 = quantum.custom "SWAP"() %a, %b : !quantum.bit, !quantum.bit
        quantum.yield %swap#0, %swap#1 : !quantum.bit, !quantum.bit
    }
    return %out#0, %out#1 : !quantum.bit, !quantum.bit
}

//--- controlled.mlir
// RESOURCE-LABEL: "controlled_region": {
// RESOURCE: "1C(SWAP)": 2
// Controls prevent new markers and override an existing marker introduced before control.
// CHECK-LABEL: @controlled_region
// LOWER: quantum.ctrl
// LOWER: quantum.custom "SWAP"() {{%[^,]+}}, {{%[^ ]+}} :
// MOD-NOT: quantum.ctrl
// MOD: quantum.custom "SWAP"() {{%[^,]+}}, {{%[^ ]+}} ctrls(
// CHECK: quantum.custom "SWAP"() {{.*}} {catalyst.free_swap}
// MOD-SAME: ctrls(
// CHECK: return
// LLVM-LABEL: llvm.func @controlled_region
// LLVM: llvm.call @__catalyst__qis__SWAP
// LLVM: llvm.call @__catalyst__qis__SWAP
// LLVM: llvm.return
func.func @controlled_region(%lhs: !quantum.bit, %rhs: !quantum.bit, %ctrl: !quantum.bit)
    -> (!quantum.bit, !quantum.bit, !quantum.bit) {
    %true = arith.constant true
    %out_ctrl, %out:2 = quantum.ctrl(%ctrl) ctrlvals(%true) (%lhs, %rhs) : !quantum.bit -> !quantum.bit, !quantum.bit {
    ^bb0(%a: !quantum.bit, %b: !quantum.bit):
        %plain:2 = quantum.custom "SWAP"() %a, %b : !quantum.bit, !quantum.bit
        %marked:2 = quantum.custom "SWAP"() %plain#0, %plain#1 {catalyst.free_swap} : !quantum.bit, !quantum.bit
        quantum.yield %marked#0, %marked#1 : !quantum.bit, !quantum.bit
    }
    return %out#0, %out#1, %out_ctrl : !quantum.bit, !quantum.bit, !quantum.bit
}

//--- scope.mlir
// Resolving modifiers alone must not opt neighboring gates or sibling functions into relabelling.
// SCOPE-LABEL: @marked_neighbor
// SCOPE: [[MARKED:%.+]]:2 = quantum.custom "SWAP"() %arg0, %arg1 {catalyst.free_swap}
// SCOPE: quantum.custom "SWAP"() [[MARKED]]#0, [[MARKED]]#1 :
// SCOPE: return
func.func @marked_neighbor(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %marked:2 = quantum.custom "SWAP"() %lhs, %rhs {catalyst.free_swap} : !quantum.bit, !quantum.bit
    %plain:2 = quantum.custom "SWAP"() %marked#0, %marked#1 : !quantum.bit, !quantum.bit
    return %plain#0, %plain#1 : !quantum.bit, !quantum.bit
}
// SCOPE-LABEL: @ordinary_sibling
// SCOPE: quantum.custom "SWAP"() %arg0, %arg1 :
// SCOPE: return
func.func @ordinary_sibling(%lhs: !quantum.bit, %rhs: !quantum.bit) -> (!quantum.bit, !quantum.bit) {
    %plain:2 = quantum.custom "SWAP"() %lhs, %rhs : !quantum.bit, !quantum.bit
    return %plain#0, %plain#1 : !quantum.bit, !quantum.bit
}
