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

// RUN: quantum-opt %s --convert-to-reference-semantics --split-input-file | FileCheck %s --check-prefix=REF
// RUN: quantum-opt %s --convert-to-reference-semantics --convert-to-value-semantics --split-input-file | FileCheck %s --check-prefix=ROUND --implicit-check-not=qref.

// Markers and logical ownership survive a reference-semantics roundtrip without re-marking.
// REF-LABEL: @allocated_qubit
// REF: [[REG:%.+]] = qref.alloc( 1)
// REF: [[DATA:%.+]] = qref.get [[REG]][ 0]
// REF: [[AUX:%.+]] = qref.alloc_qb
// REF: qref.custom "SWAP"() [[DATA]], [[AUX]] {catalyst.free_swap}
// REF: qref.dealloc_qb [[AUX]]
// REF: qref.dealloc [[REG]]
// ROUND-LABEL: @allocated_qubit
// ROUND: [[SWAP:%.+]]:2 = quantum.custom "SWAP"() {{.*}} {catalyst.free_swap}
// ROUND: quantum.insert {{.*}}, [[SWAP]]#0
// ROUND: quantum.dealloc_qb [[SWAP]]#1
// ROUND: quantum.dealloc
func.func @allocated_qubit() attributes {quantum.node} {
    %reg = quantum.alloc(1) : !quantum.reg
    %data = quantum.extract %reg[0] : !quantum.reg -> !quantum.bit
    %aux = quantum.alloc_qb : !quantum.bit
    %swap:2 = quantum.custom "SWAP"() %data, %aux {catalyst.free_swap} : !quantum.bit, !quantum.bit
    %out_reg = quantum.insert %reg[0], %swap#0 : !quantum.reg, !quantum.bit
    quantum.dealloc_qb %swap#1 : !quantum.bit
    quantum.dealloc %out_reg : !quantum.reg
    return
}

// -----

// Dynamic loops and branch joins carry both logical values through the allocation scope.
// REF-LABEL: @conditional_loop
// REF: scf.for
// REF: scf.if
// REF: qref.custom "SWAP"() {{.*}} {catalyst.free_swap}
// REF: qref.dealloc_qb
// REF: qref.dealloc
// ROUND-LABEL: @conditional_loop
// ROUND: scf.for
// ROUND: scf.if
// ROUND: quantum.custom "SWAP"() {{.*}} {catalyst.free_swap}
// ROUND: scf.yield
// ROUND: quantum.dealloc_qb
// ROUND: quantum.dealloc
func.func @conditional_loop(%n: index, %condition: i1) attributes {quantum.node} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %reg = quantum.alloc(1) : !quantum.reg
    %data = quantum.extract %reg[0] : !quantum.reg -> !quantum.bit
    %aux = quantum.alloc_qb : !quantum.bit
    %out:2 = scf.for %i = %zero to %n step %one iter_args(%a = %data, %b = %aux) -> (!quantum.bit, !quantum.bit) {
        %branch:2 = scf.if %condition -> (!quantum.bit, !quantum.bit) {
            %swap:2 = quantum.custom "SWAP"() %a, %b {catalyst.free_swap} : !quantum.bit, !quantum.bit
            scf.yield %swap#0, %swap#1 : !quantum.bit, !quantum.bit
        } else {
            scf.yield %a, %b : !quantum.bit, !quantum.bit
        }
        scf.yield %branch#0, %branch#1 : !quantum.bit, !quantum.bit
    }
    %out_reg = quantum.insert %reg[0], %out#0 : !quantum.reg, !quantum.bit
    quantum.dealloc_qb %out#1 : !quantum.bit
    quantum.dealloc %out_reg : !quantum.reg
    return
}
