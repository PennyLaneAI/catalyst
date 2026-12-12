// Copyright 2026 Haiqu, Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// RUN: quantum-opt %s --lower-mitigation --split-input-file --verify-diagnostics | FileCheck %s

// ===================================================================
// runCalibration(true) on a ProbsMP callee: the pass must keep the
// original func.call, then call two qnode functions with cloned
// quantum.device / quantum.alloc / quantum.compbasis / quantum.probs blocks.
// The all-ones clone is distinguished from the all-zeroes one by per-qubit
// PauliX gates inserted before the compbasis observation.
// ===================================================================

func.func @probsCircuit() -> tensor<4xf64> attributes {qnode} {
    %shots = arith.constant 0 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(2) : !quantum.reg
    %idx0 = arith.constant 0 : i64
    %idx1 = arith.constant 1 : i64
    %q_0 = quantum.extract %r[%idx0] : !quantum.reg -> !quantum.bit
    %q_1 = quantum.extract %r[%idx1] : !quantum.reg -> !quantum.bit
    %h_0 = quantum.custom "h"() %q_0 : !quantum.bit
    %r_0 = quantum.insert %r[ 0], %h_0 : !quantum.reg, !quantum.bit
    %r_1 = quantum.insert %r_0[ 1], %q_1 : !quantum.reg, !quantum.bit
    %obs = quantum.compbasis qubits %h_0, %q_1 : !quantum.obs
    %probs = quantum.probs %obs : tensor<4xf64>
    quantum.dealloc %r_1 : !quantum.reg
    quantum.device_release
    func.return %probs : tensor<4xf64>
}

func.func @remProbsCalibrate() -> (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>) {
    %out:3 = mitigation.rem @probsCircuit() runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : () -> (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>)
    func.return %out#0, %out#1, %out#2 : tensor<4xf64>, tensor<4xf64>, tensor<4xf64>
}

// CHECK-LABEL: func.func @remProbsCalibrate
// CHECK:       [[CIRCUIT_RES:%.+]] = call @probsCircuit() : () -> tensor<4xf64>
// CHECK-NEXT:  [[ZEROS_RES:%.+]] = call @probsCircuit.rem_zeros() : () -> tensor<4xf64>
// CHECK-NEXT:  [[ONES_RES:%.+]] = call @probsCircuit.rem_ones() : () -> tensor<4xf64>
// CHECK-NEXT:  return [[CIRCUIT_RES]], [[ZEROS_RES]], [[ONES_RES]]
// CHECK-LABEL: func.func @probsCircuit.rem_zeros() -> tensor<4xf64> attributes {qnode}
// CHECK:       quantum.device shots({{.*}}) ["rtd_lightning.so", "LightningQubit", "{}"]
// CHECK:       quantum.alloc(%{{.*}}) : !quantum.reg
// CHECK-NOT:   quantum.custom
// CHECK:       quantum.compbasis
// CHECK:       [[ZEROS:%.+]] = quantum.probs {{.*}} : tensor<4xf64>
// CHECK:       quantum.device_release
// CHECK:       return [[ZEROS]] : tensor<4xf64>
// CHECK-LABEL: func.func @probsCircuit.rem_ones() -> tensor<4xf64> attributes {qnode}
// CHECK:       quantum.device shots({{.*}}) ["rtd_lightning.so", "LightningQubit", "{}"]
// CHECK:       quantum.alloc(%{{.*}}) : !quantum.reg
// CHECK:       quantum.custom "PauliX"
// CHECK:       quantum.custom "PauliX"
// CHECK:       [[ONES_REG:%.+]] = quantum.insert
// CHECK:       quantum.compbasis
// CHECK:       [[ONES:%.+]] = quantum.probs {{.*}} : tensor<4xf64>
// CHECK:       quantum.dealloc [[ONES_REG]]
// CHECK:       quantum.device_release
// CHECK:       return [[ONES]] : tensor<4xf64>

// -----

// ===================================================================
// runCalibration(true) on a CountsMP callee: callee result is the
// (eigvals, counts) pair, and the rem op surfaces two i64 calibration
// tensors -- one per all-zeroes / all-ones run.
// ===================================================================

func.func @countsCircuit() -> (tensor<4xf64>, tensor<4xi64>) attributes {qnode} {
    %shots = arith.constant 100 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(2) : !quantum.reg
    %idx0 = arith.constant 0 : i64
    %idx1 = arith.constant 1 : i64
    %q_0 = quantum.extract %r[%idx0] : !quantum.reg -> !quantum.bit
    %q_1 = quantum.extract %r[%idx1] : !quantum.reg -> !quantum.bit
    %h_0 = quantum.custom "h"() %q_0 : !quantum.bit
    %r_0 = quantum.insert %r[ 0], %h_0 : !quantum.reg, !quantum.bit
    %r_1 = quantum.insert %r_0[ 1], %q_1 : !quantum.reg, !quantum.bit
    %obs = quantum.compbasis qubits %h_0, %q_1 : !quantum.obs
    %eig, %cnt = quantum.counts %obs : tensor<4xf64>, tensor<4xi64>
    quantum.dealloc %r_1 : !quantum.reg
    quantum.device_release
    func.return %eig, %cnt : tensor<4xf64>, tensor<4xi64>
}

func.func @remCountsCalibrate() -> (tensor<4xf64>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) {
    %out:4 = mitigation.rem @countsCircuit() runCalibration(true) {resultSegmentSizes = array<i32: 2, 1, 1>} : () -> (tensor<4xf64>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>)
    func.return %out#0, %out#1, %out#2, %out#3 : tensor<4xf64>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>
}

// CHECK-LABEL: func.func @remCountsCalibrate
// CHECK:       call @countsCircuit() : () -> (tensor<4xf64>, tensor<4xi64>)
// CHECK-NEXT:  call @countsCircuit.rem_zeros() : () -> tensor<4xi64>
// CHECK-NEXT:  call @countsCircuit.rem_ones() : () -> tensor<4xi64>
// CHECK-LABEL: func.func @countsCircuit.rem_zeros() -> tensor<4xi64> attributes {qnode}
// CHECK-NOT:   quantum.custom
// CHECK:       %{{.+}}, [[ZEROS:%.+]] = quantum.counts {{.*}} : tensor<4xf64>, tensor<4xi64>
// CHECK:       return [[ZEROS]] : tensor<4xi64>
// CHECK-LABEL: func.func @countsCircuit.rem_ones() -> tensor<4xi64> attributes {qnode}
// CHECK:       quantum.custom "PauliX"
// CHECK:       %{{.+}}, [[ONES:%.+]] = quantum.counts {{.*}} : tensor<4xf64>, tensor<4xi64>
// CHECK:       return [[ONES]] : tensor<4xi64>

// -----

// ===================================================================
// runCalibration(true) on a SampleMP callee with shots = 200: the
// calibration tensors take the (shots, qubits) shape inferred from the
// callee's quantum.device + quantum.alloc.
// ===================================================================

func.func @sampleCircuit() -> tensor<200x2xf64> attributes {qnode} {
    %shots = arith.constant 200 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(2) : !quantum.reg
    %idx0 = arith.constant 0 : i64
    %idx1 = arith.constant 1 : i64
    %q_0 = quantum.extract %r[%idx0] : !quantum.reg -> !quantum.bit
    %q_1 = quantum.extract %r[%idx1] : !quantum.reg -> !quantum.bit
    %h_0 = quantum.custom "h"() %q_0 : !quantum.bit
    %r_0 = quantum.insert %r[ 0], %h_0 : !quantum.reg, !quantum.bit
    %r_1 = quantum.insert %r_0[ 1], %q_1 : !quantum.reg, !quantum.bit
    %obs = quantum.compbasis qubits %h_0, %q_1 : !quantum.obs
    %samples = quantum.sample %obs : tensor<200x2xf64>
    quantum.dealloc %r_1 : !quantum.reg
    quantum.device_release
    func.return %samples : tensor<200x2xf64>
}

func.func @remSampleCalibrate() -> (tensor<200x2xf64>, tensor<200x2xf64>, tensor<200x2xf64>) {
    %out:3 = mitigation.rem @sampleCircuit() runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : () -> (tensor<200x2xf64>, tensor<200x2xf64>, tensor<200x2xf64>)
    func.return %out#0, %out#1, %out#2 : tensor<200x2xf64>, tensor<200x2xf64>, tensor<200x2xf64>
}

// CHECK-LABEL: func.func @remSampleCalibrate
// CHECK:       call @sampleCircuit() : () -> tensor<200x2xf64>
// CHECK-NEXT:  call @sampleCircuit.rem_zeros() : () -> tensor<200x2xf64>
// CHECK-NEXT:  call @sampleCircuit.rem_ones() : () -> tensor<200x2xf64>
// CHECK-LABEL: func.func @sampleCircuit.rem_zeros() -> tensor<200x2xf64> attributes {qnode}
// CHECK-NOT:   quantum.custom
// CHECK:       quantum.sample {{.*}} : tensor<200x2xf64>
// CHECK-LABEL: func.func @sampleCircuit.rem_ones() -> tensor<200x2xf64> attributes {qnode}
// CHECK:       quantum.custom "PauliX"
// CHECK:       quantum.sample {{.*}} : tensor<200x2xf64>

// -----

// ===================================================================
// SampleMP callee that measures only wire 1 of its 2 qubits and converts
// its samples to integers. The calibration circuits still measure the
// whole register (tensor<200x2xf64>), and nothing after the callee's
// sample is cloned into them: neither the conversion, whose type follows
// the callee's measured wires, nor the quantum.insert of its measured
// qubit (at an index given by a constant, as in traced programs).
// ===================================================================

func.func @subsetSampleCircuit() -> tensor<200x1xi64> attributes {qnode} {
    %shots = arith.constant 200 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(2) : !quantum.reg
    %q_1 = quantum.extract %r[ 1] : !quantum.reg -> !quantum.bit
    %obs = quantum.compbasis qubits %q_1 : !quantum.obs
    %samples = quantum.sample %obs : tensor<200x1xf64>
    %converted = arith.fptosi %samples : tensor<200x1xf64> to tensor<200x1xi64>
    %idx1 = arith.constant 1 : i64
    %r_0 = quantum.insert %r[%idx1], %q_1 : !quantum.reg, !quantum.bit
    quantum.dealloc %r_0 : !quantum.reg
    quantum.device_release
    func.return %converted : tensor<200x1xi64>
}

func.func @remSubsetSampleCalibrate() -> (tensor<200x1xi64>, tensor<200x2xf64>, tensor<200x2xf64>) {
    %out:3 = mitigation.rem @subsetSampleCircuit() runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : () -> (tensor<200x1xi64>, tensor<200x2xf64>, tensor<200x2xf64>)
    func.return %out#0, %out#1, %out#2 : tensor<200x1xi64>, tensor<200x2xf64>, tensor<200x2xf64>
}

// CHECK-LABEL: func.func @remSubsetSampleCalibrate
// CHECK:       call @subsetSampleCircuit() : () -> tensor<200x1xi64>
// CHECK-NEXT:  call @subsetSampleCircuit.rem_zeros() : () -> tensor<200x2xf64>
// CHECK-NEXT:  call @subsetSampleCircuit.rem_ones() : () -> tensor<200x2xf64>
// CHECK-LABEL: func.func @subsetSampleCircuit.rem_zeros() -> tensor<200x2xf64> attributes {qnode}
// CHECK:       [[REG:%.+]] = quantum.alloc(%{{.*}}) : !quantum.reg
// CHECK-NEXT:  [[OBS:%.+]] = quantum.compbasis qreg [[REG]]
// CHECK-NEXT:  [[SAMPLES:%.+]] = quantum.sample [[OBS]] : tensor<200x2xf64>
// CHECK-NEXT:  quantum.dealloc [[REG]]
// CHECK-NEXT:  quantum.device_release
// CHECK-NEXT:  return [[SAMPLES]] : tensor<200x2xf64>

// -----

// ===================================================================
// Two rem ops on the same callee share its calibration circuits, which
// take over the callee's attributes.
// ===================================================================

func.func @sharedCircuit() -> tensor<4xf64> attributes {diff_method = "parameter-shift", llvm.linkage = #llvm.linkage<internal>, qnode} {
    %shots = arith.constant 0 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(2) : !quantum.reg
    %obs = quantum.compbasis qreg %r : !quantum.obs
    %probs = quantum.probs %obs : tensor<4xf64>
    quantum.dealloc %r : !quantum.reg
    quantum.device_release
    func.return %probs : tensor<4xf64>
}

func.func @remSharedCalibration() -> (tensor<4xf64>, tensor<4xf64>) {
    %a:3 = mitigation.rem @sharedCircuit() runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : () -> (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>)
    %b:3 = mitigation.rem @sharedCircuit() runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : () -> (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>)
    func.return %a#1, %b#2 : tensor<4xf64>, tensor<4xf64>
}

// CHECK-LABEL: func.func @remSharedCalibration
// CHECK:       call @sharedCircuit()
// CHECK-NEXT:  call @sharedCircuit.rem_zeros()
// CHECK-NEXT:  call @sharedCircuit.rem_ones()
// CHECK-NEXT:  call @sharedCircuit()
// CHECK-NEXT:  call @sharedCircuit.rem_zeros()
// CHECK-NEXT:  call @sharedCircuit.rem_ones()
// CHECK-LABEL: func.func @sharedCircuit.rem_zeros() -> tensor<4xf64> attributes {diff_method = "parameter-shift", llvm.linkage = #llvm.linkage<internal>, qnode}
// CHECK-LABEL: func.func @sharedCircuit.rem_ones() -> tensor<4xf64> attributes {diff_method = "parameter-shift", llvm.linkage = #llvm.linkage<internal>, qnode}
// CHECK-NOT:   func.func @sharedCircuit.rem_

// -----

// ===================================================================
// runCalibration(false): the pass forwards the callee unchanged. With the
// zeros/ones result groups empty, the op replacement is just the callee's
// SSA values -- no placeholder constants and no calibration circuits.
// ===================================================================

func.func @passthroughCircuit() -> tensor<4xf64> attributes {qnode} {
    %shots = arith.constant 0 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(2) : !quantum.reg
    %idx0 = arith.constant 0 : i64
    %q_0 = quantum.extract %r[%idx0] : !quantum.reg -> !quantum.bit
    %h_0 = quantum.custom "h"() %q_0 : !quantum.bit
    %r_0 = quantum.insert %r[ 0], %h_0 : !quantum.reg, !quantum.bit
    %obs = quantum.compbasis qubits %h_0 : !quantum.obs
    %probs = quantum.probs %obs : tensor<4xf64>
    quantum.dealloc %r_0 : !quantum.reg
    quantum.device_release
    func.return %probs : tensor<4xf64>
}

func.func @remProbsPassthrough() -> tensor<4xf64> {
    %out = mitigation.rem @passthroughCircuit() runCalibration(false) {resultSegmentSizes = array<i32: 1, 0, 0>} : () -> tensor<4xf64>
    func.return %out : tensor<4xf64>
}

// CHECK-LABEL: func.func @remProbsPassthrough
// CHECK:       call @passthroughCircuit() : () -> tensor<4xf64>
// CHECK-NOT:   call
// CHECK-NOT:   @passthroughCircuit.rem_
// CHECK-NOT:   arith.constant dense<0.000000e+00>
// CHECK-NOT:   quantum.compbasis
// CHECK-NOT:   quantum.custom "PauliX"

// -----

// ===================================================================
// The remaining cases cannot be calibrated: the lowering emits an error
// on the rem op without creating any IR, and the pass fails.
// ===================================================================

func.func @expvalCircuit() -> tensor<f64> attributes {qnode} {
    %shots = arith.constant 0 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(1) : !quantum.reg
    %q_0 = quantum.extract %r[ 0] : !quantum.reg -> !quantum.bit
    %obs = quantum.namedobs %q_0[PauliZ] : !quantum.obs
    %expval = quantum.expval %obs : f64
    %res = tensor.from_elements %expval : tensor<f64>
    %r_0 = quantum.insert %r[ 0], %q_0 : !quantum.reg, !quantum.bit
    quantum.dealloc %r_0 : !quantum.reg
    quantum.device_release
    func.return %res : tensor<f64>
}

func.func @remUnsupportedMP() -> (tensor<f64>, tensor<f64>, tensor<f64>) {
    // expected-error@+1 {{supported measurement processes are quantum.counts, quantum.probs and quantum.sample, quantum.expval is not supported}}
    %out:3 = mitigation.rem @expvalCircuit() runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : () -> (tensor<f64>, tensor<f64>, tensor<f64>)
    func.return %out#0, %out#1, %out#2 : tensor<f64>, tensor<f64>, tensor<f64>
}

// -----

func.func @dynamicWiresCircuit(%n: i64) -> tensor<10x?xf64> attributes {qnode} {
    %shots = arith.constant 10 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(%n) : !quantum.reg
    %obs = quantum.compbasis qreg %r : !quantum.obs
    %samples = quantum.sample %obs shape %n : tensor<10x?xf64>
    quantum.dealloc %r : !quantum.reg
    quantum.device_release
    func.return %samples : tensor<10x?xf64>
}

func.func @remDynamicWires(%n: i64) -> (tensor<10x?xf64>, tensor<10x?xf64>, tensor<10x?xf64>) {
    // expected-error@+1 {{dynamic number of qubits in callee @dynamicWiresCircuit not supported currently}}
    %out:3 = mitigation.rem @dynamicWiresCircuit(%n) runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : (i64) -> (tensor<10x?xf64>, tensor<10x?xf64>, tensor<10x?xf64>)
    func.return %out#0, %out#1, %out#2 : tensor<10x?xf64>, tensor<10x?xf64>, tensor<10x?xf64>
}

// -----

func.func @zeroWiresCircuit() -> tensor<10x0xf64> attributes {qnode} {
    %shots = arith.constant 10 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(0) : !quantum.reg
    %obs = quantum.compbasis qreg %r : !quantum.obs
    %samples = quantum.sample %obs : tensor<10x0xf64>
    quantum.dealloc %r : !quantum.reg
    quantum.device_release
    func.return %samples : tensor<10x0xf64>
}

func.func @remZeroWires() -> (tensor<10x0xf64>, tensor<10x0xf64>, tensor<10x0xf64>) {
    // expected-error@+1 {{invalid number of wires: 0 in callee @zeroWiresCircuit}}
    %out:3 = mitigation.rem @zeroWiresCircuit() runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : () -> (tensor<10x0xf64>, tensor<10x0xf64>, tensor<10x0xf64>)
    func.return %out#0, %out#1, %out#2 : tensor<10x0xf64>, tensor<10x0xf64>, tensor<10x0xf64>
}

// -----

func.func @noMPCircuit() -> tensor<4xf64> attributes {qnode} {
    %shots = arith.constant 0 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(2) : !quantum.reg
    %res = arith.constant dense<2.500000e-01> : tensor<4xf64>
    quantum.dealloc %r : !quantum.reg
    quantum.device_release
    func.return %res : tensor<4xf64>
}

func.func @remNoMP() -> (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>) {
    // expected-error@+1 {{no valid MP found in callee @noMPCircuit}}
    %out:3 = mitigation.rem @noMPCircuit() runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : () -> (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>)
    func.return %out#0, %out#1, %out#2 : tensor<4xf64>, tensor<4xf64>, tensor<4xf64>
}

// -----

// The number of shots is extracted from a function argument, as in traced
// programs, so it is not an arith.constant.
func.func @dynamicShotsCircuit(%shots_t: tensor<i64>) -> tensor<10x1xf64> attributes {qnode} {
    %shots = tensor.extract %shots_t[] : tensor<i64>
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(1) : !quantum.reg
    %obs = quantum.compbasis qreg %r : !quantum.obs
    %samples = quantum.sample %obs : tensor<10x1xf64>
    quantum.dealloc %r : !quantum.reg
    quantum.device_release
    func.return %samples : tensor<10x1xf64>
}

func.func @remDynamicShots(%shots_t: tensor<i64>) -> (tensor<10x1xf64>, tensor<10x1xf64>, tensor<10x1xf64>) {
    // expected-error@+1 {{dynamic number of shots not supported currently}}
    %out:3 = mitigation.rem @dynamicShotsCircuit(%shots_t) runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : (tensor<i64>) -> (tensor<10x1xf64>, tensor<10x1xf64>, tensor<10x1xf64>)
    func.return %out#0, %out#1, %out#2 : tensor<10x1xf64>, tensor<10x1xf64>, tensor<10x1xf64>
}

// -----

// 2^63 calibration probabilities do not fit the int64_t tensor shape.
func.func @largeRegisterCircuit() -> tensor<2xf64> attributes {qnode} {
    %shots = arith.constant 0 : i64
    quantum.device shots(%shots) ["rtd_lightning.so", "LightningQubit", "{}"]
    %r = quantum.alloc(63) : !quantum.reg
    %q_0 = quantum.extract %r[ 0] : !quantum.reg -> !quantum.bit
    %obs = quantum.compbasis qubits %q_0 : !quantum.obs
    %probs = quantum.probs %obs : tensor<2xf64>
    %r_0 = quantum.insert %r[ 0], %q_0 : !quantum.reg, !quantum.bit
    quantum.dealloc %r_0 : !quantum.reg
    quantum.device_release
    func.return %probs : tensor<2xf64>
}

func.func @remLargeRegister() -> (tensor<2xf64>, tensor<?xf64>, tensor<?xf64>) {
    // expected-error@+1 {{qubit count 63 exceeds maximum simulated register size (62 qubits)}}
    %out:3 = mitigation.rem @largeRegisterCircuit() runCalibration(true) {resultSegmentSizes = array<i32: 1, 1, 1>} : () -> (tensor<2xf64>, tensor<?xf64>, tensor<?xf64>)
    func.return %out#0, %out#1, %out#2 : tensor<2xf64>, tensor<?xf64>, tensor<?xf64>
}
