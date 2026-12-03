// Copyright 2022-2024 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// RUN: quantum-opt --finalize-memref-to-llvm --convert-index-to-llvm --convert-quantum-to-llvm --split-input-file --verify-diagnostics %s | FileCheck %s

////////////////////////
// Runtime Management //
////////////////////////

// CHECK: llvm.func @__catalyst__rt__initialize(!llvm.ptr)

// CHECK-LABEL: @init
func.func @init() {

    // CHECK: llvm.call @__catalyst__rt__initialize({{%.+}}) : (!llvm.ptr) -> ()
    quantum.init

    return
}

// -----

// CHECK: llvm.func @__catalyst__rt__finalize()

// CHECK-LABEL: @finalize
func.func @finalize() {

    // CHECK: llvm.call @__catalyst__rt__finalize()
    quantum.finalize

    return
}

// -----

// CHECK-DAG: llvm.mlir.global internal constant @lightning.qubit("lightning.qubit\00") {addr_space = 0 : i32}
// CHECK-DAG: llvm.mlir.global internal constant @rtd_lightning.so("rtd_lightning.so\00") {addr_space = 0 : i32}
// CHECK-DAG: llvm.mlir.global internal constant @"{my_attr: my_attr_value}"("{my_attr: my_attr_value}\00") {addr_space = 0 : i32}
// CHECK-DAG: llvm.mlir.global internal constant @lightning.kokkos("lightning.kokkos\00") {addr_space = 0 : i32}
// CHECK-DAG: llvm.mlir.global internal constant @"{my_other_attr: my_other_attr_value}"("{my_other_attr: my_other_attr_value}\00") {addr_space = 0 : i32}

// CHECK: llvm.func @__catalyst__rt__device_init(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1 {llvm.zeroext}, !llvm.ptr)

// CHECK-LABEL: @device
func.func @device() {

    // CHECK: [[shots:%.+]] = llvm.mlir.constant(1000 : i64) : i64
    // CHECK: [[d0:%.+]] = llvm.mlir.addressof @rtd_lightning.so : !llvm.ptr
    // CHECK: [[d1:%.+]] = llvm.getelementptr inbounds [[d0]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<17 x i8>
    // CHECK: [[bo:%.+]] = llvm.mlir.addressof @lightning.qubit : !llvm.ptr
    // CHECK: [[b1:%.+]] = llvm.getelementptr inbounds [[bo]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<16 x i8>
    // CHECK: [[d3:%.+]] = llvm.mlir.addressof @"{my_attr: my_attr_value}" : !llvm.ptr
    // CHECK: [[d4:%.+]] = llvm.getelementptr inbounds [[d3]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<25 x i8>
    // CHECK: [[false:%.+]] = llvm.mlir.constant(false) : i1
    // CHECK: [[null:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @__catalyst__rt__device_init([[d1]], [[b1]], [[d4]], [[shots]], [[false]], [[null]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1, !llvm.ptr) -> ()
    %shots = llvm.mlir.constant(1000 : i64) : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "lightning.qubit", "{my_attr: my_attr_value}"]

    // CHECK: [[e0:%.+]] = llvm.mlir.addressof @rtd_lightning.so : !llvm.ptr
    // CHECK: [[e1:%.+]] = llvm.getelementptr inbounds [[e0]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<17 x i8>
    // CHECK: [[e2:%.+]] = llvm.mlir.addressof @lightning.kokkos : !llvm.ptr
    // CHECK: [[e3:%.+]] = llvm.getelementptr inbounds [[e2]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<17 x i8>
    // CHECK: [[e4:%.+]] = llvm.mlir.addressof @"{my_other_attr: my_other_attr_value}" : !llvm.ptr
    // CHECK: [[e5:%.+]] = llvm.getelementptr inbounds [[e4]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<37 x i8>
    // CHECK: [[false:%.+]] = llvm.mlir.constant(false) : i1
    // CHECK: llvm.call @__catalyst__rt__device_init([[e1]], [[e3]], [[e5]], [[shots]], [[false]], {{%.+}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1, !llvm.ptr) -> ()

    quantum.device shots(%shots) ["rtd_lightning.so", "lightning.kokkos", "{my_other_attr: my_other_attr_value}"]

    // CHECK: [[d0:%.+]] = llvm.mlir.addressof @rtd_lightning.so : !llvm.ptr
    // CHECK: [[d1:%.+]] = llvm.getelementptr inbounds [[d0]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<17 x i8>
    // CHECK: [[bo:%.+]] = llvm.mlir.addressof @lightning.qubit : !llvm.ptr
    // CHECK: [[b1:%.+]] = llvm.getelementptr inbounds [[bo]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<16 x i8>
    // CHECK: [[d3:%.+]] = llvm.mlir.addressof @"{my_noshots_attr: my_noshots_attr_value}" : !llvm.ptr
    // CHECK: [[d4:%.+]] = llvm.getelementptr inbounds [[d3]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<41 x i8>
    // CHECK: [[zero_shots:%.+]] = llvm.mlir.constant(0 : i64) : i64
    // CHECK: [[false:%.+]] = llvm.mlir.constant(false) : i1
    // CHECK: llvm.call @__catalyst__rt__device_init([[d1]], [[b1]], [[d4]], [[zero_shots]], [[false]], {{%.+}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1, !llvm.ptr) -> ()
    quantum.device ["rtd_lightning.so", "lightning.qubit", "{my_noshots_attr: my_noshots_attr_value}"]

    // CHECK: [[true:%.+]] = llvm.mlir.constant(true) : i1
    // CHECK: llvm.call @__catalyst__rt__device_init({{%.+}}, {{%.+}}, {{%.+}}, {{%.+}}, [[true]], {{%.+}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1, !llvm.ptr) -> ()
    quantum.device ["blah.so", "blah.qubit", ""] {auto_qubit_management}

    // CHECK: [[f0:%.+]] = llvm.mlir.addressof @"/tmp/resources.json" : !llvm.ptr
    // CHECK: [[f1:%.+]] = llvm.getelementptr inbounds [[f0]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<20 x i8>
    // CHECK: llvm.call @__catalyst__rt__device_init({{%.+}}, {{%.+}}, {{%.+}}, {{%.+}}, {{%.+}}, [[f1]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1, !llvm.ptr) -> ()
    quantum.device ["blah.so", "blah.qubit", "", "/tmp/resources.json"]

    return
}

// -----

// CHECK: llvm.func @__catalyst__rt__num_qubits()

// CHECK-LABEL: @num_qubits
func.func @num_qubits() {
    // CHECK: {{%.+}} = llvm.call @__catalyst__rt__num_qubits() : () -> i64
    %0 = quantum.num_qubits : i64
    return
}

// -----

///////////////////////
// Memory Management //
///////////////////////

// CHECK: llvm.func @__catalyst__rt__qubit_allocate_array(i64) -> !llvm.ptr

// CHECK-LABEL: @alloc
func.func @alloc(%c : i64) {

    // CHECK: llvm.call @__catalyst__rt__qubit_allocate_array(%arg0)
    quantum.alloc(%c) : !quantum.reg

    // CHECK: [[c5:%.+]] = llvm.mlir.constant(5 : i64)
    // CHECK: llvm.call @__catalyst__rt__qubit_allocate_array([[c5]])
    quantum.alloc(5) : !quantum.reg

    return
}

// -----

// CHECK: llvm.func @__catalyst__rt__qubit_allocate() -> !llvm.ptr

// CHECK-LABEL: @alloc_qb
func.func @alloc_qb() {

    // CHECK: llvm.call @__catalyst__rt__qubit_allocate()
    %0 = quantum.alloc_qb : !quantum.bit

    return
}

// -----

// CHECK: llvm.func @__catalyst__rt__qubit_release_array(!llvm.ptr)

// CHECK-LABEL: @dealloc
func.func @dealloc(%r : !quantum.reg) {

    // CHECK: llvm.call @__catalyst__rt__qubit_release_array(%arg0)
    quantum.dealloc %r : !quantum.reg

    return
}

// -----

// CHECK: llvm.func @__catalyst__rt__qubit_release(!llvm.ptr)

// CHECK-LABEL: @dealloc_qb
func.func @dealloc_qb(%q : !quantum.bit) {

    // CHECK: llvm.call @__catalyst__rt__qubit_release(%arg0)
    quantum.dealloc_qb %q : !quantum.bit

    return
}

// -----

// CHECK: llvm.func @__catalyst__rt__array_get_element_ptr_1d(!llvm.ptr, i64) -> !llvm.ptr

// CHECK-LABEL: @extract
func.func @extract(%r : !quantum.reg, %c : i64) {

    // CHECK: [[qb_ptr:%.+]] = llvm.call @__catalyst__rt__array_get_element_ptr_1d(%arg0, %arg1) : (!llvm.ptr, i64) -> !llvm.ptr
    // CHECK: llvm.load [[qb_ptr]] : !llvm.ptr -> !llvm.ptr
    quantum.extract %r[%c] : !quantum.reg -> !quantum.bit

    // CHECK: [[c5:%.+]] = llvm.mlir.constant(5 : i64)
    // CHECK: [[qb_ptr:%.+]] = llvm.call @__catalyst__rt__array_get_element_ptr_1d(%arg0, [[c5]]) : (!llvm.ptr, i64) -> !llvm.ptr
    // CHECK: llvm.load [[qb_ptr]] : !llvm.ptr -> !llvm.ptr

    quantum.extract %r[5] : !quantum.reg -> !quantum.bit

    return
}

// -----

// CHECK-LABEL: @insert
func.func @insert(%r : !quantum.reg, %q : !quantum.bit) -> !quantum.reg {

    %new_r = quantum.insert %r[5], %q : !quantum.reg, !quantum.bit

    // CHECK-NEXT: return %arg0
    return %new_r : !quantum.reg
}

// -----

///////////////////
// Quantum Gates //
///////////////////

// CHECK-LABEL: @custom_gate
module @custom_gate {
  // CHECK: llvm.func @__catalyst__qis__Identity(!llvm.ptr, i64, ...)
  // CHECK-LABEL: @test
  func.func @test(%q0: !quantum.bit, %p: f64) -> () {
    // CHECK: [[nullptr:%.+]] = llvm.mlir.zero
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64) : i64
    // CHECK: llvm.call @__catalyst__qis__Identity([[nullptr]], [[c1]], %arg0)
    %q1 = quantum.custom "Identity"() %q0 : !quantum.bit
    return
  }
}

// -----

// CHECK-LABEL: @custom_gate
module @custom_gate {
  // CHECK: llvm.func @__catalyst__qis__Identity(!llvm.ptr, i64, ...)
  // CHECK-LABEL: @test
  func.func @test(%q0: !quantum.bit, %q1: !quantum.bit, %p: f64) -> () {
    // CHECK: [[nullptr:%.+]] = llvm.mlir.zero
    // CHECK: [[c2:%.+]] = llvm.mlir.constant(2 : i64) : i64
    // CHECK: llvm.call @__catalyst__qis__Identity([[nullptr]], [[c2]], %arg0, %arg1)
    %q2:2 = quantum.custom "Identity"() %q0, %q1 : !quantum.bit, !quantum.bit
    return
  }
}

// -----

// CHECK-LABEL: @custom_gate
module @custom_gate {
  // CHECK: llvm.func @__catalyst__qis__RX(f64, !llvm.ptr, !llvm.ptr)
  // CHECK-LABEL: @test
  func.func @test(%q0: !quantum.bit, %p: f64) -> () {
    // CHECK: [[nullptr:%.+]] = llvm.mlir.zero
    // CHECK: llvm.call @__catalyst__qis__RX(%arg1, %arg0, [[nullptr]])
    %q1 = quantum.custom "RX"(%p) %q0 : !quantum.bit
    return
  }
}

// -----

// CHECK-LABEL: @custom_gate
module @custom_gate {
  // CHECK: llvm.func @__catalyst__qis__SWAP(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  // CHECK-LABEL: @test
  func.func @test(%q0: !quantum.bit, %p: f64) -> () {
    // CHECK: [[nullptr:%.+]] = llvm.mlir.zero
    // CHECK: llvm.call @__catalyst__qis__SWAP(%arg0, %arg0, [[nullptr]])
    %q1:2 = quantum.custom "SWAP"() %q0, %q0 : !quantum.bit, !quantum.bit
    return
  }
}

// -----

// CHECK-LABEL: @custom_gate
module @custom_gate {
  // CHECK-DAG: llvm.func @__catalyst__qis__CRot(f64, f64, f64, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  // CHECK-LABEL: @test
  func.func @test(%q0: !quantum.bit, %p: f64) -> () {
    // CHECK: [[nullptr:%.+]] = llvm.mlir.zero
    // CHECK: llvm.call @__catalyst__qis__CRot(%arg1, %arg1, %arg1, %arg0, %arg0, [[nullptr]])
    %q1:2 = quantum.custom "CRot"(%p, %p, %p) %q0, %q0 : !quantum.bit, !quantum.bit
    return
  }
}

// -----


// CHECK-LABEL: @custom_gate
module @custom_gate {
  // CHECK: llvm.func @__catalyst__qis__RX(f64, !llvm.ptr, !llvm.ptr)
  // CHECK-LABEL: @test
  func.func @test(%q0: !quantum.bit, %p: f64) -> () {
    // CHECK: [[nullptr:%.+]] = llvm.mlir.zero
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(i1, i64, ptr, ptr)>
    // CHECK: [[true:%.+]] = llvm.mlir.constant(true)
    // CHECK: [[off0:%.+]] = llvm.getelementptr inbounds [[alloca]][0, 0]
    // CHECK: [[off1:%.+]] = llvm.getelementptr inbounds [[alloca]][0, 1]
    // CHECK: [[off2:%.+]] = llvm.getelementptr inbounds [[alloca]][0, 2]
    // CHECK: [[off3:%.+]] = llvm.getelementptr inbounds [[alloca]][0, 3]
    // CHECK: llvm.store [[true]], [[off0]]
    // CHECK: [[c0:%.+]] = llvm.mlir.constant(0 : i64)
    // CHECK: llvm.store [[c0]], [[off1]]
    // CHECK: llvm.store [[nullptr]], [[off2]]
    // CHECK: llvm.store [[nullptr]], [[off3]]
    // CHECK: llvm.call @__catalyst__qis__RX(%arg1, %arg0, [[alloca]])
    %q1 = quantum.custom "RX"(%p) %q0 { adjoint } : !quantum.bit
    return
  }
}

// -----

// CHECK: llvm.func @__catalyst__qis__MultiRZ(f64, !llvm.ptr, i64, ...)

// CHECK-LABEL: @multirz
func.func @multirz(%q0 : !quantum.bit, %p : f64) -> (!quantum.bit, !quantum.bit, !quantum.bit) {

    // CHECK: [[p:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: llvm.call @__catalyst__qis__MultiRZ(%arg1, [[p]], [[c1]], %arg0)
    %q1 = quantum.multirz(%p) %q0 : !quantum.bit

    // CHECK: [[p:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: [[c2:%.+]] = llvm.mlir.constant(2 : i64)
    // CHECK: llvm.call @__catalyst__qis__MultiRZ(%arg1, [[p]], [[c2]], %arg0, %arg0)
    %q2:2 = quantum.multirz(%p) %q1, %q1 : !quantum.bit, !quantum.bit

    // CHECK: [[p:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: [[c3:%.+]] = llvm.mlir.constant(3 : i64)
    // CHECK: llvm.call @__catalyst__qis__MultiRZ(%arg1, [[p]], [[c3]], %arg0, %arg0, %arg0)
    %q3:3 = quantum.multirz(%p) %q2#0, %q2#1, %q2#1 : !quantum.bit, !quantum.bit, !quantum.bit

    // CHECK: [[st1:%.+]] = llvm.insertvalue %arg0
    // CHECK: [[st2:%.+]] = llvm.insertvalue %arg0, [[st1]]
    // CHECK: [[st3:%.+]] = llvm.insertvalue %arg0, [[st2]]
    // CHECK: return [[st3]]
    return %q3#0, %q3#1, %q3#2 : !quantum.bit, !quantum.bit, !quantum.bit
}

// -----

// CHECK: llvm.func @__catalyst__qis__PauliRot(!llvm.ptr, f64, !llvm.ptr, i1 {llvm.zeroext}, i64, ...)

// CHECK-LABEL: @paulirot
func.func @paulirot(%q0 : !quantum.bit, %angle : f64) -> (!quantum.bit) {
    // CHECK-DAG: [[ctrue:%.+]] = llvm.mlir.constant(true) : i1
    // CHECK-DAG: llvm.mlir.addressof @pauli_word_X : !llvm.ptr
    // CHECK-DAG: [[pauliPtr:%.+]] = llvm.getelementptr inbounds {{.*}}[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x i8>
    // CHECK-DAG: [[numQubits:%.+]] = llvm.mlir.constant(1 : i64) : i64
    // CHECK: llvm.call @__catalyst__qis__PauliRot([[pauliPtr]], {{%.+}}, {{%.+}}, [[ctrue]], [[numQubits]], %arg0)
    %out = quantum.paulirot ["X"](%angle) %q0 : !quantum.bit
    return %out : !quantum.bit
}

// -----

// CHECK: llvm.func @__catalyst__qis__PauliRot(!llvm.ptr, f64, !llvm.ptr, i1 {llvm.zeroext}, i64, ...)

// CHECK-LABEL: @controlled_paulirot
func.func @controlled_paulirot(%q0 : !quantum.bit, %q1 : !quantum.bit, %angle : f64) -> (!quantum.bit) {
    // CHECK: [[alloca:%.+]] = llvm.alloca {{%.+}} x !llvm.struct<(i1, i64, ptr, ptr)> : (i64) -> !llvm.ptr
    // CHECK: llvm.mlir.addressof @pauli_word_X : !llvm.ptr
    // CHECK: [[pauliPtr:%.+]] = llvm.getelementptr inbounds {{.*}}[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x i8>
    // CHECK: [[ctrue:%.+]] = llvm.mlir.constant(true) : i1
    // CHECK: [[numQubits:%.+]] = llvm.mlir.constant(1 : i64) : i64
    // CHECK: llvm.call @__catalyst__qis__PauliRot([[pauliPtr]], {{%.+}}, [[alloca]], [[ctrue]], [[numQubits]], %arg0)
    %true = llvm.mlir.constant (1 : i1) :i1
    %out_qubits, %out_ctrl_qubits  = quantum.paulirot ["X"](%angle) %q0 ctrls (%q1) ctrlvals (%true) : !quantum.bit ctrls !quantum.bit
    return %out_qubits : !quantum.bit
}

// -----

// CHECK: llvm.func @__catalyst__qis__PCPhase(f64, i64, !llvm.ptr, i64, ...)

// CHECK-LABEL: @pcphase
func.func @pcphase(%q0 : !quantum.bit, %p : f64) -> (!quantum.bit, !quantum.bit, !quantum.bit) {

    // CHECK: [[d:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: [[c2:%.+]] = llvm.mlir.constant(2 : i64)
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: llvm.call @__catalyst__qis__PCPhase(%arg1, [[c2]], [[d]], [[c1]], %arg0)
    %q1 = quantum.pcphase(%p, dim : 2) %q0 : !quantum.bit

    // CHECK: [[d:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: [[c3:%.+]] = llvm.mlir.constant(3 : i64)
    // CHECK: [[c2:%.+]] = llvm.mlir.constant(2 : i64)
    // CHECK: llvm.call @__catalyst__qis__PCPhase(%arg1, [[c3]], [[d]], [[c2]], %arg0, %arg0)
    %q2:2 = quantum.pcphase(%p, dim : 3) %q1, %q1 : !quantum.bit, !quantum.bit

    // CHECK: [[d:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: [[c0:%.+]] = llvm.mlir.constant(0 : i64)
    // CHECK: [[c3:%.+]] = llvm.mlir.constant(3 : i64)
    // CHECK: llvm.call @__catalyst__qis__PCPhase(%arg1, [[c0]], [[d]], [[c3]], %arg0, %arg0, %arg0)
    %q3:3 = quantum.pcphase(%p, dim : 0) %q2#0, %q2#1, %q2#1 : !quantum.bit, !quantum.bit, !quantum.bit

    // CHECK: [[st1:%.+]] = llvm.insertvalue %arg0
    // CHECK: [[st2:%.+]] = llvm.insertvalue %arg0, [[st1]]
    // CHECK: [[st3:%.+]] = llvm.insertvalue %arg0, [[st2]]
    // CHECK: return [[st3]]
    return %q3#0, %q3#1, %q3#2 : !quantum.bit, !quantum.bit, !quantum.bit
}

// -----

// CHECK: llvm.func @__catalyst__qis__QubitUnitary(!llvm.ptr, !llvm.ptr, i64, ...)

// CHECK-LABEL: @qubit_unitary
func.func @qubit_unitary(%q0 : !quantum.bit, %p1 : memref<2x2xcomplex<f64>>,  %p2 : memref<4x4xcomplex<f64>>) -> (!quantum.bit, !quantum.bit) {



    // CHECK: [[one:%.+]] = llvm.mlir.constant(1 : i64) : i64
    // CHECK: [[alloca:%.+]] = llvm.alloca [[one]] x !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    // CHECK: [[one:%.+]] = llvm.mlir.constant(1 : i64) : i64
    // CHECK: [[alloca:%.+]] = llvm.alloca [[one]] x !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>

    %q1 = quantum.unitary(%p1 : memref<2x2xcomplex<f64>>) %q0 : !quantum.bit

    %q2:2 = quantum.unitary(%p2 : memref<4x4xcomplex<f64>>) %q1, %q1 : !quantum.bit, !quantum.bit

    // CHECK: llvm.call @__catalyst__qis__QubitUnitary(
    // CHECK: llvm.call @__catalyst__qis__QubitUnitary(

    return %q2#0, %q2#1 : !quantum.bit, !quantum.bit
}

// -----

/////////////////
// Observables //
/////////////////

// CHECK-LABEL: @compbasis
func.func @compbasis(%q : !quantum.bit, %r : !quantum.reg) {

    // CHECK: builtin.unrealized_conversion_cast %arg0
    quantum.compbasis qubits %q : !quantum.obs
    // CHECK: builtin.unrealized_conversion_cast %arg0, %arg0
    quantum.compbasis qubits %q, %q : !quantum.obs

    // CHECK: builtin.unrealized_conversion_cast{{[[:space:]]}}
    quantum.compbasis qreg %r : !quantum.obs

    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__NamedObs(i64, !llvm.ptr) -> i64

// CHECK-LABEL: @namedobs
func.func @namedobs(%q : !quantum.bit) {

    // CHECK: [[c0:%.+]] = llvm.mlir.constant(0 : i64)
    // CHECK: llvm.call @__catalyst__qis__NamedObs([[c0]], %arg0)
    quantum.namedobs %q[Identity] : !quantum.obs
    // CHECK: [[c4:%.+]] = llvm.mlir.constant(4 : i64)
    // CHECK: llvm.call @__catalyst__qis__NamedObs([[c4]], %arg0)
    quantum.namedobs %q[Hadamard] : !quantum.obs

    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__HermitianObs(!llvm.ptr, i64, ...) -> i64

// CHECK-LABEL: @hermitian
func.func @hermitian(%q : !quantum.bit, %p1 : memref<2x2xcomplex<f64>>, %p2 : memref<4x4xcomplex<f64>>) {
    // Only check the last members of the deconstructed memref struct being inserted.

    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca0:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca1:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>

    quantum.hermitian(%p1 : memref<2x2xcomplex<f64>>) %q : !quantum.obs
    quantum.hermitian(%p2 : memref<4x4xcomplex<f64>>) %q, %q : !quantum.obs

    // CHECK: llvm.call @__catalyst__qis__HermitianObs
    // CHECK: llvm.call @__catalyst__qis__HermitianObs

    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__TensorObs(i64, ...) -> i64

// CHECK-LABEL: @tensor
func.func @tensor(%obs : !quantum.obs) {

    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: llvm.call @__catalyst__qis__TensorObs([[c1]], %arg0)
    quantum.tensor %obs : !quantum.obs
    // CHECK: [[c3:%.+]] = llvm.mlir.constant(3 : i64)
    // CHECK: llvm.call @__catalyst__qis__TensorObs([[c3]], %arg0, %arg0, %arg0)
    quantum.tensor %obs, %obs, %obs : !quantum.obs

    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__HamiltonianObs(!llvm.ptr, i64, ...) -> i64
// CHECK-LABEL: @hamiltonian
func.func @hamiltonian(%obs : !quantum.obs, %p1 : memref<1xf64>, %p2 : memref<3xf64>) {
    // CHECK: [[memrefvar:%.+]] = llvm.mlir.poison
    // CHECK: [[memrefvar0:%.+]] = llvm.insertvalue %arg1, [[memrefvar]][0]
    // CHECK: [[memrefvar1:%.+]] = llvm.insertvalue %arg2, [[memrefvar0]][1]
    // CHECK: [[memrefvar2:%.+]] = llvm.insertvalue %arg3, [[memrefvar1]][2]
    // CHECK: [[memrefvar3:%.+]] = llvm.insertvalue %arg4, [[memrefvar2]][3, 0]
    // CHECK: [[memrefvar4:%.+]] = llvm.insertvalue %arg5, [[memrefvar3]][4, 0]
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: llvm.store [[memrefvar4]], [[alloca]]
    // CHECK: llvm.call @__catalyst__qis__HamiltonianObs([[alloca]], [[c1]], %arg0)
    quantum.hamiltonian(%p1 : memref<1xf64>) %obs : !quantum.obs
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__HamiltonianObs(!llvm.ptr, i64, ...) -> i64

// CHECK-LABEL: @hamiltonian
func.func @hamiltonian(%obs : !quantum.obs, %p1 : memref<1xf64>, %p2 : memref<3xf64>) {
    // CHECK: [[memrefvar:%.+]] = llvm.mlir.poison
    // CHECK: [[memrefvar0:%.+]] = llvm.insertvalue %arg6, [[memrefvar]][0]
    // CHECK: [[memrefvar1:%.+]] = llvm.insertvalue %arg7, [[memrefvar0]][1]
    // CHECK: [[memrefvar2:%.+]] = llvm.insertvalue %arg8, [[memrefvar1]][2]
    // CHECK: [[memrefvar3:%.+]] = llvm.insertvalue %arg9, [[memrefvar2]][3, 0]
    // CHECK: [[memrefvar4:%.+]] = llvm.insertvalue %arg10, [[memrefvar3]][4, 0]
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    // CHECK: [[c3:%.+]] = llvm.mlir.constant(3 : i64)
    // CHECK: llvm.store [[memrefvar4]], [[alloca]]
    // CHECK: llvm.call @__catalyst__qis__HamiltonianObs([[alloca]], [[c3]], %arg0, %arg0, %arg0)
    quantum.hamiltonian(%p2 : memref<3xf64>) %obs, %obs, %obs : !quantum.obs
    return
}

// -----

//////////////////
// Measurements //
//////////////////

// CHECK: llvm.func @__catalyst__qis__Measure(!llvm.ptr, i32) -> !llvm.ptr

// CHECK-LABEL: @measure
func.func @measure(%q : !quantum.bit) -> !quantum.bit {

    // CHECK: [[postselect:%.+]] = llvm.mlir.constant(-1 : i32) : i32

    // CHECK: llvm.call @__catalyst__qis__Measure(%arg0, [[postselect]])
    %res, %new_q = quantum.measure %q : i1, !quantum.bit

    // CHECK: return %arg0
    return %new_q : !quantum.bit
}

// -----

// CHECK: llvm.func @__catalyst__qis__Measure(!llvm.ptr, i32) -> !llvm.ptr

// CHECK-LABEL: @measure
func.func @measure(%q : !quantum.bit) -> !quantum.bit {

    // CHECK: [[postselect:%.+]] = llvm.mlir.constant(0 : i32) : i32

    // CHECK: llvm.call @__catalyst__qis__Measure(%arg0, [[postselect]])
    %res, %new_q = quantum.measure %q postselect 0 : i1, !quantum.bit

    // CHECK: return %arg0
    return %new_q : !quantum.bit
}

// -----

// CHECK-DAG: llvm.func @__catalyst__qis__PauliMeasure(!llvm.ptr, i1 {llvm.zeroext}, !llvm.ptr, i1 {llvm.zeroext}, i1 {llvm.zeroext}, i64, ...) -> !llvm.ptr
// CHECK-DAG: llvm.mlir.global internal constant @pauli_word_IXYZ("IXYZ\00")

// CHECK-LABEL: llvm.func @pauli_measurement
func.func @pauli_measurement(%q0: !quantum.bit, %q1: !quantum.bit,
                            %q2: !quantum.bit, %q3: !quantum.bit)
    -> (i1, !quantum.bit, !quantum.bit, !quantum.bit, !quantum.bit) {
  // CHECK: llvm.mlir.addressof @pauli_word_IXYZ
  // CHECK: [[WORD:%.+]] = llvm.getelementptr inbounds
  // CHECK: [[FALSE:%.+]] = llvm.mlir.constant(false) : i1
  // CHECK: [[TRUE:%.+]] = llvm.mlir.constant(true) : i1
  // CHECK: [[COUNT:%.+]] = llvm.mlir.constant(4 : i64) : i64
  // CHECK: [[PTR:%.+]] = llvm.call @__catalyst__qis__PauliMeasure([[WORD]], [[FALSE]], [[WORD]], [[FALSE]], [[TRUE]], [[COUNT]], %arg0, %arg1, %arg2, %arg3)
  // CHECK: [[M:%.+]] = llvm.load [[PTR]] : !llvm.ptr -> i1
  %m, %out:4 = quantum.measurement "PauliMeasure"() qubits(%q0, %q1, %q2, %q3)
      static_data = {pauli_word = "IXYZ", postselect = none}
      : (i1, !quantum.bit, !quantum.bit, !quantum.bit, !quantum.bit)
  // CHECK: llvm.insertvalue [[M]]
  // CHECK: llvm.insertvalue %arg0
  // CHECK: llvm.insertvalue %arg1
  // CHECK: llvm.insertvalue %arg2
  // CHECK: llvm.insertvalue %arg3
  return %m, %out#0, %out#1, %out#2, %out#3
      : i1, !quantum.bit, !quantum.bit, !quantum.bit, !quantum.bit
}

// -----

// CHECK-DAG: llvm.func @__catalyst__qis__PauliMeasure(!llvm.ptr, i1 {llvm.zeroext}, !llvm.ptr, i1 {llvm.zeroext}, i1 {llvm.zeroext}, i64, ...) -> !llvm.ptr
// CHECK-DAG: llvm.mlir.global internal constant @pauli_word_Z("Z\00")

// CHECK-LABEL: llvm.func @discarded_measurement_result
func.func @discarded_measurement_result(%q: !quantum.bit) -> !quantum.bit {
  // CHECK: llvm.call @__catalyst__qis__PauliMeasure
  // CHECK-NOT: llvm.load
  %out = quantum.measurement "PauliMeasure"() qubits(%q)
      static_data = {pauli_word = "Z", meas_uid = "direct"} : (!quantum.bit)
  // CHECK: llvm.return %arg0 : !llvm.ptr
  return %out : !quantum.bit
}

// -----

func.func @other_measurement(%q: !quantum.bit) -> (i1, !quantum.bit) {
  // expected-error @+1 {{failed to legalize operation 'quantum.measurement'}}
  %m, %out = quantum.measurement "OtherMeasurement"() qubits(%q)
      static_data = {pauli_word = "Z"} : (i1, !quantum.bit)
  return %m, %out : i1, !quantum.bit
}

// -----

func.func @postselection(%q: !quantum.bit) -> (i1, !quantum.bit) {
  // expected-error @+1 {{failed to legalize operation 'quantum.measurement'}}
  %m, %out = quantum.measurement "PauliMeasure"() qubits(%q)
      static_data = {pauli_word = "Z", postselect = 0 : i64} : (i1, !quantum.bit)
  return %m, %out : i1, !quantum.bit
}

// -----

func.func @register_measurement(%reg: !quantum.reg, %idx: i64) -> (i1, !quantum.reg) {
  %wires = builtin.unrealized_conversion_cast %idx : i64 to tensor<1xi64>
  // expected-error @+1 {{failed to legalize operation 'quantum.measurement'}}
  %m, %out = quantum.measurement "PauliMeasure"() quregs(%reg)
      indices(%wires: tensor<1xi64>) static_data = {pauli_word = "Z"}
      : (i1, !quantum.reg)
  return %m, %out : i1, !quantum.reg
}

// -----

func.func @parameters(%q: !quantum.bit, %angle: f64) -> (i1, !quantum.bit) {
  // expected-error @+1 {{failed to legalize operation 'quantum.measurement'}}
  %m, %out = quantum.measurement "PauliMeasure"(%angle: f64) qubits(%q)
      static_data = {pauli_word = "Z"} : (i1, !quantum.bit)
  return %m, %out : i1, !quantum.bit
}

// -----

func.func @invalid_word(%q: !quantum.bit) -> (i1, !quantum.bit) {
  // expected-error @+1 {{failed to legalize operation 'quantum.measurement'}}
  %m, %out = quantum.measurement "PauliMeasure"() qubits(%q)
      static_data = {pauli_word = "H"} : (i1, !quantum.bit)
  return %m, %out : i1, !quantum.bit
}

// -----

func.func @word_length_mismatch(%q: !quantum.bit) -> (i1, !quantum.bit) {
  // expected-error @+1 {{failed to legalize operation 'quantum.measurement'}}
  %m, %out = quantum.measurement "PauliMeasure"() qubits(%q)
      static_data = {pauli_word = "ZZ"} : (i1, !quantum.bit)
  return %m, %out : i1, !quantum.bit
}

// -----

func.func @invalid_result(%q: !quantum.bit) -> (i64, !quantum.bit) {
  // expected-error @+1 {{failed to legalize operation 'quantum.measurement'}}
  %m, %out = quantum.measurement "PauliMeasure"() qubits(%q)
      static_data = {pauli_word = "Z"} : (i64, !quantum.bit)
  return %m, %out : i64, !quantum.bit
}

// -----

// CHECK: llvm.func @__catalyst__qis__Sample(!llvm.ptr, i64, ...)

// CHECK-LABEL: @sample
func.func @sample(%q : !quantum.bit, %dyn_shots: i64) {

    %o1 = quantum.compbasis qubits %q : !quantum.obs

    %idx1 = index.casts %dyn_shots : i64 to index
    %dyn_alloc1 = memref.alloc(%idx1) : memref<?x1xf64>
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[ptr:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: llvm.call @__catalyst__qis__Sample([[ptr]], [[c1]], %arg0)
    quantum.sample %o1 in(%dyn_alloc1 : memref<?x1xf64>)

    return
}

// -----

// CHECK-LABEL: @sample
func.func @sample(%q : !quantum.bit, %dyn_shots: i64) {
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[ptr:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    // CHECK: [[c2:%.+]] = llvm.mlir.constant(2 : i64)
    // CHECK: llvm.call @__catalyst__qis__Sample([[ptr]], [[c2]], %arg0, %arg0)
    %o2 = quantum.compbasis qubits %q, %q : !quantum.obs
    %idx2 = index.casts %dyn_shots : i64 to index
    %dyn_alloc2 = memref.alloc(%idx2) : memref<?x2xf64>
    quantum.sample %o2 in(%dyn_alloc2 : memref<?x2xf64>)
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__Counts(!llvm.ptr, i64, ...)

// CHECK-LABEL: @counts
func.func @counts(%q : !quantum.bit) {

    %o1 = quantum.compbasis qubits %q : !quantum.obs
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[ptr:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>, struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: llvm.call @__catalyst__qis__Counts([[ptr]], [[c1]], %arg0)
    %in_eigvals1 = memref.alloc() : memref<2xf64>
    %in_counts1 = memref.alloc() : memref<2xi64>
    quantum.counts %o1 in(%in_eigvals1 : memref<2xf64>, %in_counts1 : memref<2xi64>)


    return
}

// -----

// CHECK-LABEL: @counts
func.func @counts(%q : !quantum.bit) {
    %o2 = quantum.compbasis qubits %q, %q : !quantum.obs
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[ptr:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>, struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    // CHECK: [[c2:%.+]] = llvm.mlir.constant(2 : i64)
    // CHECK: llvm.call @__catalyst__qis__Counts([[ptr]], [[c2]], %arg0, %arg0)
    %in_eigvals2 = memref.alloc() : memref<4xf64>
    %in_counts2 = memref.alloc() : memref<4xi64>
    quantum.counts %o2 in(%in_eigvals2 : memref<4xf64>, %in_counts2 : memref<4xi64>)
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__Expval(i64)

// CHECK-LABEL: @expval
func.func @expval(%obs : !quantum.obs) {

    // CHECK: llvm.call @__catalyst__qis__Expval(%arg0)
    quantum.expval %obs : f64

    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__Variance(i64)

// CHECK-LABEL: @var
func.func @var(%obs : !quantum.obs) {

    // CHECK: llvm.call @__catalyst__qis__Variance(%arg0)
    quantum.var %obs : f64

    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__Probs(!llvm.ptr, i64, ...)

// CHECK-LABEL: @probs
func.func @probs(%q : !quantum.bit) {

    %o1 = quantum.compbasis qubits %q : !quantum.obs

    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[ptr:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: llvm.call @__catalyst__qis__Probs([[ptr]], [[c1]], %arg0)
    %alloc1 = memref.alloc() : memref<2xf64>
    quantum.probs %o1 in(%alloc1 : memref<2xf64>)

    return
}

// -----
// CHECK-LABEL: @probs
func.func @probs(%q : !quantum.bit) {
    %o2 = quantum.compbasis qubits %q, %q, %q, %q : !quantum.obs
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[ptr:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    // CHECK: [[c4:%.+]] = llvm.mlir.constant(4 : i64)
    // CHECK: llvm.call @__catalyst__qis__Probs([[ptr]], [[c4]], %arg0, %arg0, %arg0, %arg0)
    %alloc2 = memref.alloc() : memref<16xf64>
    quantum.probs %o2 in(%alloc2 : memref<16xf64>)
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__State(!llvm.ptr, i64, ...)

// CHECK-LABEL: @state
func.func @state(%q : !quantum.bit) {
    %o1 = quantum.compbasis qubits %q : !quantum.obs

    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[ptr:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    // CHECK: [[c0:%.+]] = llvm.mlir.constant(0 : i64)
    // CHECK: llvm.call @__catalyst__qis__State([[ptr]], [[c0]])
    %alloc1 = memref.alloc() : memref<2xcomplex<f64>>
    quantum.state %o1 in(%alloc1 : memref<2xcomplex<f64>>)

    return
}

// -----

// CHECK-LABEL: @state
func.func @state(%q : !quantum.bit) {
    %o2 = quantum.compbasis qubits %q, %q, %q, %q : !quantum.obs
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[ptr:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    // CHECK: [[c0:%.+]] = llvm.mlir.constant(0 : i64)
    // CHECK: llvm.call @__catalyst__qis__State([[ptr]], [[c0]])
    %alloc2 = memref.alloc() : memref<16xcomplex<f64>>
    quantum.state %o2 in(%alloc2: memref<16xcomplex<f64>>)
    return
}

// -----

// CHECK-LABEL: @controlled_circuit
func.func @controlled_circuit(%1 : !quantum.bit, %2 : !quantum.bit, %3 : !quantum.bit) {

    %true = llvm.mlir.constant (1 : i1) :i1
    %cst = llvm.mlir.constant (6.000000e-01 : f64) : f64
    %cst_0 = llvm.mlir.constant (9.000000e-01 : f64) : f64
    %cst_1 = llvm.mlir.constant (3.000000e-01 : f64) : f64

    // CHECK: [[true:%.+]] = llvm.mlir.constant(true)
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca0:%.+]] = llvm.alloca [[c1]] x i1
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca1:%.+]] = llvm.alloca [[c1]] x !llvm.ptr
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[mod:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(i1, i64, ptr, ptr)>


    // CHECK-DAG: [[cst6:%.+]] = llvm.mlir.constant(6.0
    // CHECK-DAG: [[cst9:%.+]] = llvm.mlir.constant(9.0
    // CHECK-DAG: [[cst3:%.+]] = llvm.mlir.constant(3.0
    // CHECK-DAG: [[null:%.+]] = llvm.mlir.zero
    // CHECK-DAG: [[false:%.+]] = llvm.mlir.constant(false)

    // CHECK: [[offset0:%.+]] = llvm.getelementptr inbounds [[mod]][0, 0]
    // CHECK: [[offset1:%.+]] = llvm.getelementptr inbounds [[mod]][0, 1]
    // CHECK: [[offset2:%.+]] = llvm.getelementptr inbounds [[mod]][0, 2]
    // CHECK: [[offset3:%.+]] = llvm.getelementptr inbounds [[mod]][0, 3]
    // CHECK: [[offset:%.+]] = llvm.getelementptr inbounds [[alloca1]][0]

    // CHECK: llvm.store %arg2, [[offset]]

    // CHECK: [[ptr_to_bool:%.+]] = llvm.getelementptr inbounds [[alloca0]][0]
    // CHECK: llvm.store [[true]], [[ptr_to_bool]]
    // CHECK: llvm.store {{.*}}, [[offset2]]
    // CHECK: llvm.store {{.*}}, [[offset3]]
    // CHECK: llvm.call @__catalyst__qis__Rot
    // CHECK-SAME: [[mod]]
    %out_qubits, %out_ctrl_qubits = quantum.custom "Rot"(%cst, %cst_1, %cst_0) %2 ctrls (%3) ctrlvals (%true) : !quantum.bit ctrls !quantum.bit

    return
}
// -----

// CHECK-LABEL: @controlled_circuit
func.func @controlled_circuit(%1 : !quantum.bit, %2 : !quantum.bit, %3 : !quantum.bit) {
    %cst = llvm.mlir.constant (6.000000e-01 : f64) : f64
    %true = llvm.mlir.constant (1 : i1) :i1

    // CHECK: [[cst6:%.+]] = llvm.mlir.constant(6.0
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca0:%.+]] = llvm.alloca [[c1]] x i1
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca1:%.+]] = llvm.alloca [[c1]] x !llvm.ptr
    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[mod:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(i1, i64, ptr, ptr)>
    // CHECK: [[true:%.+]] = llvm.mlir.constant(true)

    // CHECK: [[offset0:%.+]] = llvm.getelementptr inbounds [[mod]][0, 0]
    // CHECK: [[offset1:%.+]] = llvm.getelementptr inbounds [[mod]][0, 1]
    // CHECK: [[offset2:%.+]] = llvm.getelementptr inbounds [[mod]][0, 2]
    // CHECK: [[offset3:%.+]] = llvm.getelementptr inbounds [[mod]][0, 3]
    // CHECK: [[offset:%.+]] = llvm.getelementptr inbounds [[alloca1]][0]

    // CHECK: llvm.store %arg2, [[offset]]
    // CHECK: [[ptr_to_bool:%.+]] = llvm.getelementptr inbounds [[alloca0]][0]
    // CHECK: llvm.store [[true]], [[ptr_to_bool]]
    // CHECK: llvm.store {{.*}}, [[offset2]]
    // CHECK: llvm.store {{.*}}, [[offset3]]
    // CHECK: llvm.call @__catalyst__qis__MultiRZ
    // CHECK-SAME: [[mod]]

    %out_qubits_2:2, %out_ctrl_qubits_3 = quantum.multirz(%cst) %2, %1 ctrls (%3) ctrlvals (%true) : !quantum.bit, !quantum.bit ctrls !quantum.bit
    return
}

// -----

// CHECK-LABEL: @controlled_circuit
func.func @controlled_circuit(%1 : !quantum.bit, %2 : !quantum.bit, %3 : !quantum.bit) {
    %arg0 = memref.alloc() : memref<2x2xcomplex<f64>>
    %true = llvm.mlir.constant (1 : i1) :i1

    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca0:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>

    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca1:%.+]] = llvm.alloca [[c1]] x i1

    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[alloca2:%.+]] = llvm.alloca [[c1]] x !llvm.ptr

    // CHECK: [[c1:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: [[mod:%.+]] = llvm.alloca [[c1]] x !llvm.struct<(i1, i64, ptr, ptr)>

    // CHECK: [[offset0:%.+]] = llvm.getelementptr inbounds [[mod]][0, 0]
    // CHECK: [[offset1:%.+]] = llvm.getelementptr inbounds [[mod]][0, 1]
    // CHECK: [[offset2:%.+]] = llvm.getelementptr inbounds [[mod]][0, 2]
    // CHECK: [[offset3:%.+]] = llvm.getelementptr inbounds [[mod]][0, 3]

    // CHECK: llvm.store {{.*}}, [[offset2]]
    // CHECK: llvm.store {{.*}}, [[offset3]]

    // CHECK: llvm.call @__catalyst__qis__QubitUnitary
    // CHECK-SAME: [[mod]]

    %out_qubits_4, %out_ctrl_qubits_5 = quantum.unitary(%arg0 : memref<2x2xcomplex<f64>>) %2 ctrls (%3) ctrlvals (%true) : !quantum.bit ctrls !quantum.bit
    return
}

// -----

// CHECK-LABEL: @test_set_state
module @test_set_state {
    func.func @set_state(%1 : !quantum.bit, %arg0 : memref<2xcomplex<f64>>) {
        // CHECK: llvm.call @__catalyst__qis__SetState
        %2 = quantum.set_state(%arg0) %1 : (memref<2xcomplex<f64>>, !quantum.bit) -> !quantum.bit
        return
    }
}

// -----

// CHECK-LABEL: @test_set_basis_state
module @test_set_basis_state {
    func.func @set_basis_state(%1 : !quantum.bit, %arg0 : memref<1xi1>) {
        // CHECK: llvm.call @__catalyst__qis__SetBasisState
        %2 = quantum.set_basis_state(%arg0) %1 : (memref<1xi1>, !quantum.bit) -> !quantum.bit
        return
    }
}

// -----

// quantum.operator

// CHECK: llvm.func @__catalyst__qis__RX(f64, !llvm.ptr, !llvm.ptr)
// CHECK-LABEL: llvm.func @scalar
func.func @scalar(%q: !quantum.bit, %theta: f64) {
    // CHECK: [[NULL:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @__catalyst__qis__RX(%arg1, %arg0, [[NULL]])
    %out = quantum.operator "RX"(%theta: f64) qubits(%q)
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__SWAP(!llvm.ptr, !llvm.ptr, !llvm.ptr)
// CHECK-LABEL: llvm.func @no_params
func.func @no_params(%q0: !quantum.bit, %q1: !quantum.bit) {
    // CHECK: [[NULL:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @__catalyst__qis__SWAP(%arg0, %arg1, [[NULL]])
    %out:2 = quantum.operator "SWAP"() qubits(%q0, %q1)
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__Rot(f64, f64, f64, !llvm.ptr, !llvm.ptr)
// CHECK-LABEL: llvm.func @controlled_adjoint
func.func @controlled_adjoint(%q: !quantum.bit, %ctrl0: !quantum.bit, %ctrl1: !quantum.bit,
                             %cv0: i1, %cv1: i1, %theta: f64, %phi: f64, %omega: f64) {
    // CHECK-DAG: [[CTRL_QUBITS:%.+]] = llvm.alloca {{.*}} x !llvm.ptr
    // CHECK-DAG: [[CTRL_VALUES:%.+]] = llvm.alloca {{.*}} x i1
    // CHECK-DAG: [[MOD:%.+]] = llvm.alloca {{.*}} x !llvm.struct<(i1, i64, ptr, ptr)>
    // CHECK: [[ADJOINT:%.+]] = llvm.mlir.constant(true)
    // CHECK: [[ADJOINT_PTR:%.+]] = llvm.getelementptr inbounds [[MOD]][0, 0]
    // CHECK: [[COUNT_PTR:%.+]] = llvm.getelementptr inbounds [[MOD]][0, 1]
    // CHECK: [[CTRL_QUBITS_PTR:%.+]] = llvm.getelementptr inbounds [[MOD]][0, 2]
    // CHECK: [[CTRL_VALUES_PTR:%.+]] = llvm.getelementptr inbounds [[MOD]][0, 3]
    // CHECK: [[CTRL0_PTR:%.+]] = llvm.getelementptr inbounds [[CTRL_QUBITS]][0] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    // CHECK: llvm.store %arg1, [[CTRL0_PTR]] : !llvm.ptr, !llvm.ptr
    // CHECK: [[CV0_PTR:%.+]] = llvm.getelementptr inbounds [[CTRL_VALUES]][0] : (!llvm.ptr) -> !llvm.ptr, i1
    // CHECK: llvm.store %arg3, [[CV0_PTR]] : i1, !llvm.ptr
    // CHECK: [[CTRL1_PTR:%.+]] = llvm.getelementptr inbounds [[CTRL_QUBITS]][1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    // CHECK: llvm.store %arg2, [[CTRL1_PTR]] : !llvm.ptr, !llvm.ptr
    // CHECK: [[CV1_PTR:%.+]] = llvm.getelementptr inbounds [[CTRL_VALUES]][1] : (!llvm.ptr) -> !llvm.ptr, i1
    // CHECK: llvm.store %arg4, [[CV1_PTR]] : i1, !llvm.ptr
    // CHECK: llvm.store [[ADJOINT]], [[ADJOINT_PTR]] : i1, !llvm.ptr
    // CHECK: [[COUNT:%.+]] = llvm.mlir.constant(2 : i64)
    // CHECK: llvm.store [[COUNT]], [[COUNT_PTR]] : i64, !llvm.ptr
    // CHECK: llvm.store [[CTRL_QUBITS]], [[CTRL_QUBITS_PTR]] : !llvm.ptr, !llvm.ptr
    // CHECK: llvm.store [[CTRL_VALUES]], [[CTRL_VALUES_PTR]] : !llvm.ptr, !llvm.ptr
    // CHECK: llvm.call @__catalyst__qis__Rot(%arg5, %arg6, %arg7, %arg0, [[MOD]])
    %out, %ctrls:2 = quantum.operator "Rot"(%theta: f64, %phi: f64, %omega: f64)
        adj qubits(%q) ctrls(%ctrl0, %ctrl1) ctrl_vals(%cv0, %cv1)
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__Identity(!llvm.ptr, i64, ...)
// CHECK-LABEL: llvm.func @identity
func.func @identity(%q0: !quantum.bit, %q1: !quantum.bit) {
    // CHECK: [[NULL:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: [[COUNT:%.+]] = llvm.mlir.constant(2 : i64)
    // CHECK: llvm.call @__catalyst__qis__Identity([[NULL]], [[COUNT]], %arg0, %arg1)
    %out:2 = quantum.operator "Identity"() qubits(%q0, %q1)
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__MultiRZ(f64, !llvm.ptr, i64, ...)
// CHECK-LABEL: llvm.func @multirz
func.func @multirz(%q0: !quantum.bit, %q1: !quantum.bit, %theta: f64) {
    // CHECK: [[NULL:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: [[COUNT:%.+]] = llvm.mlir.constant(2 : i64)
    // CHECK: llvm.call @__catalyst__qis__MultiRZ(%arg2, [[NULL]], [[COUNT]], %arg0, %arg1)
    %out:2 = quantum.operator "MultiRZ"(%theta: f64) qubits(%q0, %q1)
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__PCPhase(f64, i64, !llvm.ptr, i64, ...)
// CHECK-LABEL: llvm.func @pcphase
func.func @pcphase(%q0: !quantum.bit, %q1: !quantum.bit, %theta: f64, %dim: i64) {
    // CHECK: [[NULL:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: [[COUNT:%.+]] = llvm.mlir.constant(2 : i64)
    // CHECK: llvm.call @__catalyst__qis__PCPhase(%arg2, %arg3, [[NULL]], [[COUNT]], %arg0, %arg1)
    %out:2 = quantum.operator "PCPhase"(%theta: f64, %dim: i64) qubits(%q0, %q1)
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__GlobalPhase(f64, !llvm.ptr)
// CHECK-LABEL: llvm.func @global_phase
func.func @global_phase(%theta: f64) {
    // CHECK: [[NULL:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @__catalyst__qis__GlobalPhase(%arg0, [[NULL]])
    quantum.operator "GlobalPhase"(%theta: f64) qubits()
    return
}

// -----

// Memref parameters reach the runtime as pointers to descriptors.
// CHECK: llvm.func @__catalyst__qis__QubitUnitary(!llvm.ptr, !llvm.ptr, i64, ...)
// CHECK-LABEL: llvm.func @memref_unitary
func.func @memref_unitary(%q: !quantum.bit, %ctrl: !quantum.bit, %cv: i1, %matrix: memref<2x2xcomplex<f64>>) {
    // CHECK-DAG: [[BUFFER:%.+]] = llvm.alloca {{.*}} x !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    // CHECK-DAG: [[MOD:%.+]] = llvm.alloca {{.*}} x !llvm.struct<(i1, i64, ptr, ptr)>
    // CHECK: llvm.store %arg1,
    // CHECK: llvm.store %arg2,
    // CHECK: llvm.store {{.*}}, [[BUFFER]] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>, !llvm.ptr
    // CHECK: [[COUNT:%.+]] = llvm.mlir.constant(1 : i64)
    // CHECK: llvm.call @__catalyst__qis__QubitUnitary([[BUFFER]], [[MOD]], [[COUNT]], %arg0)
    %out, %out_ctrl = quantum.operator "QubitUnitary"(%matrix: memref<2x2xcomplex<f64>>)
        adj qubits(%q) ctrls(%ctrl) ctrl_vals(%cv)
    return
}

// -----

// Multiple memref parameters can be interleaved with scalars.
// Maps and static data do not alter the runtime signature or argument order.
// CHECK: llvm.func @__catalyst__qis__Mixed(!llvm.ptr, f64, !llvm.ptr, !llvm.ptr, !llvm.ptr)
// CHECK-LABEL: llvm.func @mixed_params
func.func @mixed_params(%q: !quantum.bit, %theta: f64, %data: memref<?xf64>, %scalar: memref<f64>) {
    // CHECK-DAG: [[DATA:%.+]] = llvm.alloca {{.*}} x !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    // CHECK-DAG: [[SCALAR:%.+]] = llvm.alloca {{.*}} x !llvm.struct<(ptr, ptr, i64)>
    // CHECK: llvm.store {{.*}}, [[DATA]] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>, !llvm.ptr
    // CHECK: llvm.store {{.*}}, [[SCALAR]] : !llvm.struct<(ptr, ptr, i64)>, !llvm.ptr
    // CHECK: llvm.call @__catalyst__qis__Mixed([[DATA]], %arg1, [[SCALAR]], %arg0, {{%.+}})
    %out = quantum.operator "Mixed"(%data: memref<?xf64>, %theta: f64, %scalar: memref<f64>) qubits(%q)
        static_data = {extra = 1 : i64}
        param_map = {data = [0], scalar = [2], theta = [1]} qubit_map = {wires = [0]}
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__RX(f64, !llvm.ptr, !llvm.ptr)
// CHECK-LABEL: llvm.func @static_data
func.func @static_data(%q: !quantum.bit, %theta: f64) {
    // CHECK: [[NULL:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @__catalyst__qis__RX(%arg1, %arg0, [[NULL]])
    %out = quantum.operator "RX"(%theta: f64) qubits(%q) static_data = {extra = 1 : i64}
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__Rot(f64, f64, f64, !llvm.ptr, !llvm.ptr)
// CHECK-LABEL: llvm.func @param_map
func.func @param_map(%q: !quantum.bit, %theta: f64, %phi: f64, %omega: f64) {
    // CHECK: [[NULL:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @__catalyst__qis__Rot(%arg1, %arg2, %arg3, %arg0, [[NULL]])
    %out = quantum.operator "Rot"(%theta: f64, %phi: f64, %omega: f64) qubits(%q)
        param_map = {first = [2], rest = [0, 1]}
    return
}

// -----

// CHECK: llvm.func @__catalyst__qis__SWAP(!llvm.ptr, !llvm.ptr, !llvm.ptr)
// CHECK-LABEL: llvm.func @qubit_map
func.func @qubit_map(%q0: !quantum.bit, %q1: !quantum.bit) {
    // CHECK: [[NULL:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @__catalyst__qis__SWAP(%arg0, %arg1, [[NULL]])
    %out:2 = quantum.operator "SWAP"() qubits(%q0, %q1)
        qubit_map = {first = [1], second = [0]}
    return
}

// -----

// Control work wires are omitted from fixed-arity runtime calls, regardless of their positions.
// Other qubit groups keep their operand order.
// CHECK: llvm.func @__catalyst__qis__SWAP(!llvm.ptr, !llvm.ptr, !llvm.ptr)
// CHECK-LABEL: llvm.func @ctrl_work_wires_fixed
func.func @ctrl_work_wires_fixed(%work0: !quantum.bit, %q: !quantum.bit, %work1: !quantum.bit, %other: !quantum.bit) {
    // CHECK: [[NULL:%.+]] = llvm.mlir.zero : !llvm.ptr
    // CHECK: llvm.call @__catalyst__qis__SWAP(%arg1, %arg3, [[NULL]])
    %out:4 = quantum.operator "SWAP"() qubits(%work0, %q, %work1, %other)
        qubit_map = {ctrl_work_wires = [2, 0], wires = [1], work_wires = [3]}
    return
}

// -----

// Variadic calls count only runtime qubits; controls still reach the modifier structure.
// CHECK: llvm.func @__catalyst__qis__MultiRZ(f64, !llvm.ptr, i64, ...)
// CHECK-LABEL: llvm.func @ctrl_work_wires_variadic
func.func @ctrl_work_wires_variadic(%q0: !quantum.bit, %work0: !quantum.bit, %q1: !quantum.bit, %work1: !quantum.bit, %ctrl: !quantum.bit, %cv: i1, %theta: f64) {
    // CHECK: [[MOD:%.+]] = llvm.alloca {{.*}} x !llvm.struct<(i1, i64, ptr, ptr)>
    // CHECK: llvm.store %arg4,
    // CHECK: llvm.store %arg5,
    // CHECK: [[COUNT:%.+]] = llvm.mlir.constant(2 : i64)
    // CHECK: llvm.call @__catalyst__qis__MultiRZ(%arg6, [[MOD]], [[COUNT]], %arg0, %arg2)
    %out:4, %out_ctrl = quantum.operator "MultiRZ"(%theta: f64)
        qubits(%q0, %work0, %q1, %work1) ctrls(%ctrl) ctrl_vals(%cv)
        qubit_map = {ctrl_work_wires = [3, 1], wires = [2, 0]}
    return
}

// -----

// Operators outside the supported runtime signature must fail conversion.

func.func @uid(%q: !quantum.bit, %theta: f64) {
    // expected-error@+1 {{failed to legalize operation 'quantum.operator'}}
    %out = quantum.operator "RX"(%theta: f64) qubits(%q) UID(0)
    return
}

// -----

func.func @forwarded_args(%q: !quantum.bit, %theta: f64, %forward: f64) {
    // expected-error@+1 {{failed to legalize operation 'quantum.operator'}}
    %out = quantum.operator "RX"(%theta: f64) qubits(%q) UID(1) forward(%forward: f64)
    return
}

// -----

func.func @register(%qreg: !quantum.reg, %theta: f64) {
    // expected-error@+1 {{failed to legalize operation 'quantum.operator'}}
    %out = quantum.operator "RX"(%theta: f64) quregs(%qreg) indices()
    return
}
