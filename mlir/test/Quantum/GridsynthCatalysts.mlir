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

// RUN: quantum-opt --pass-pipeline="builtin.module(gridsynth{epsilon=0.01 method=single-catalyst})" --split-input-file %s | FileCheck %s --check-prefixes=CHECK,SINGLE
// RUN: quantum-opt --pass-pipeline="builtin.module(gridsynth{epsilon=0.01 method=catalysts ppr-basis=True})" --split-input-file %s | FileCheck %s --check-prefixes=CHECK,THREE
// RUN: quantum-opt --pass-pipeline="builtin.module(gridsynth{epsilon=1e-13 method=catalysts})" --split-input-file %s | FileCheck %s --check-prefix=FLOOR

// COM: Below an epsilon of 1e-12, the catalytic methods use the mixed fallback lowering.
// FLOOR-NOT:  pbc.fabricate
// FLOOR:      func.func private @__catalyst_decompose_RZ_mixed_fallback(
// FLOOR-NOT:  pbc.fabricate

// CHECK-DAG: func.func private @rs_catalytic_get_size(f64, f64, i64, i64, f64) -> index
// CHECK-DAG: func.func private @rs_catalytic_get_gates(memref<?xindex>, f64, f64, i64, i64, f64)
// CHECK-DAG: func.func private @rs_catalytic_get_phase(f64, f64, i64, i1 {llvm.zeroext}, i64, f64) -> f64
// CHECK-DAG: func.func private @rs_catalytic_measures(f64, f64, i64, i64, f64) -> i64
// CHECK-DAG: func.func private @rs_catalytic_next(f64, f64, i64, i64, f64, i1 {llvm.zeroext}) -> i64

// COM: The decomposition function runs the protocol's steps in a loop: the runtime returns the
// COM: gates of a step, which act on the target, a fresh scratch qubit and the catalysts, whether
// COM: the scratch is measured, and the next node, until it returns -1.

// SINGLE-LABEL: func.func private @__catalyst_decompose_RZ_single_catalyst
// SINGLE-SAME:  ([[ANGLE:%.+]]: f64, [[TARGET:%.+]]: !quantum.bit, [[GAMMA:%.+]]: !quantum.bit) -> (!quantum.bit, !quantum.bit)
// THREE-LABEL:  func.func private @__catalyst_decompose_RZ_catalysts_ppr_basis
// THREE-SAME:   ([[ANGLE:%.+]]: f64, [[TARGET:%.+]]: !quantum.bit, {{%.+}}: !quantum.bit, {{%.+}}: !quantum.bit, {{%.+}}: !quantum.bit)
// SINGLE-DAG:   [[VARIANT:%.+]] = arith.constant 1 : i64
// THREE-DAG:    [[VARIANT:%.+]] = arith.constant 3 : i64
// CHECK:        [[LOOP:%.+]]:{{[0-9]+}} = scf.while
// CHECK:          arith.cmpi sge
// CHECK:          scf.condition
// CHECK:        } do {
// CHECK:          [[SAMPLE:%.+]] = func.call @__catalyst__rt__random_double()
// CHECK:          [[SIZE:%.+]] = func.call @rs_catalytic_get_size([[ANGLE]], {{%.+}}, [[VARIANT]], {{%.+}}, [[SAMPLE]])
// CHECK:          func.call @rs_catalytic_get_gates({{%.+}}, [[ANGLE]], {{%.+}}, [[VARIANT]], {{%.+}}, [[SAMPLE]])
// CHECK:          [[PHASE:%.+]] = func.call @rs_catalytic_get_phase([[ANGLE]], {{%.+}}, [[VARIANT]], {{%.+}}, {{%.+}}, [[SAMPLE]])
// CHECK:          [[SCRATCH:%.+]] = quantum.alloc_qb
// CHECK:          scf.for {{.*}} to [[SIZE]]
// CHECK:            scf.index_switch {{%.+}} {catalyst.estimated_probabilities = [{{.*}}]}
// SINGLE:           case 0 {
// SINGLE-NEXT:        quantum.custom "T"()
// SINGLE:           case 12 {
// SINGLE-NEXT:        quantum.custom "CY"()
// SINGLE:           case 14 {
// SINGLE-NEXT:        quantum.custom "CY"()
// SINGLE:           case 17 {
// SINGLE-NEXT:        quantum.custom "T"() {{%.+}} adj
// SINGLE-NOT:       case 18
// THREE:            case 0 {
// THREE-NEXT:         pbc.ppr ["Z"](8)
// THREE:            case 12 {
// THREE-NEXT:         pbc.ppr ["Z", "Y"](4)
// THREE:            case 31 {
// THREE-NEXT:         pbc.ppr ["Z"](-8)
// CHECK:          } {catalyst.estimated_iterations = {{.*}} : f64}
// CHECK:          [[MEASURES:%.+]] = func.call @rs_catalytic_measures([[ANGLE]], {{%.+}}, [[VARIANT]], {{%.+}}, [[SAMPLE]])
// CHECK:          [[DO_MEASURE:%.+]] = arith.cmpi ne, [[MEASURES]]
// CHECK:          [[MEAS:%.+]]:2 = scf.if [[DO_MEASURE]] -> (i1, !quantum.bit) {
// SINGLE:           quantum.measure
// THREE:            pbc.ppm ["Z"]
// CHECK:          } else {
// CHECK:          } {catalyst.estimated_probability = {{.*}} : f64}
// CHECK:          quantum.dealloc_qb [[MEAS]]#1
// CHECK:          [[NEXT:%.+]] = func.call @rs_catalytic_next([[ANGLE]], {{%.+}}, [[VARIANT]], {{%.+}}, [[SAMPLE]], [[MEAS]]#0)
// CHECK:          [[TOTAL:%.+]] = arith.addf {{%.+}}, [[PHASE]]
// CHECK:          scf.yield [[NEXT]], [[TOTAL]]
// CHECK:        } attributes {catalyst.estimated_iterations = {{.*}} : f64}
// CHECK:        quantum.gphase([[LOOP]]#1)

// COM: Subroutines with rotations receive the catalysts as arguments.

// CHECK-LABEL:  func.func private @sub
// SINGLE-SAME:  ({{%.+}}: f64, {{%.+}}: !quantum.bit, {{%.+}}: !quantum.bit) -> (!quantum.bit, !quantum.bit)
// THREE-SAME:   ({{%.+}}: f64, {{%.+}}: !quantum.bit, {{%.+}}: !quantum.bit, {{%.+}}: !quantum.bit, {{%.+}}: !quantum.bit)
// SINGLE:       call @__catalyst_decompose_RZ_single_catalyst
// THREE:        call @__catalyst_decompose_RZ_catalysts_ppr_basis
func.func private @sub(%r: !quantum.reg, %x: f64) -> !quantum.reg {
    %q = quantum.extract %r[ 1] : !quantum.reg -> !quantum.bit
    %q1 = quantum.custom "RZ"(%x) %q : !quantum.bit
    %r1 = quantum.insert %r[ 1], %q1 : !quantum.reg, !quantum.bit
    return %r1 : !quantum.reg
}

// CHECK-LABEL:  func.func private @no_rotations
// CHECK-SAME:   ({{%.+}}: !quantum.bit) -> !quantum.bit
func.func private @no_rotations(%q: !quantum.bit) -> !quantum.bit {
    %q1 = quantum.custom "Hadamard"() %q : !quantum.bit
    return %q1 : !quantum.bit
}

// COM: A qnode prepares its catalysts once, after initializing the device, as RY(beta)|0> with a
// COM: mixed fallback RZ, passes them to every rotation, and releases them before the terminal
// COM: measurements.

// CHECK-LABEL:  func.func @circuit
// CHECK-SAME:   ([[X:%.+]]: f64, {{%.+}}: index, {{%.+}}: i1)
// CHECK-DAG:    [[HALF:%.+]] = arith.constant -5.000000e-01 : f64
// CHECK-DAG:    [[BETA_G:%.+]] = arith.constant 0.9553166181245093 : f64
// THREE-DAG:    [[BETA_P:%.+]] = arith.constant -1.8557204534169591 : f64
// THREE-DAG:    [[BETA_M:%.+]] = arith.constant -2.611689863840867 : f64
// CHECK:        quantum.device
// CHECK-NEXT:   [[G0:%.+]] = quantum.alloc_qb
// CHECK-NEXT:   [[G1:%.+]] = quantum.custom "Hadamard"() [[G0]]
// SINGLE-NEXT:  [[G2:%.+]] = call @__catalyst_decompose_RZ_mixed_fallback([[G1]], [[BETA_G]])
// THREE-NEXT:   [[G2:%.+]] = call @__catalyst_decompose_RZ_mixed_fallback_ppr_basis([[G1]], [[BETA_G]])
// CHECK-NEXT:   [[G3:%.+]] = quantum.custom "Hadamard"() [[G2]]
// CHECK-NEXT:   [[G:%.+]] = quantum.custom "S"() [[G3]]
// THREE:        call @__catalyst_decompose_RZ_mixed_fallback_ppr_basis({{%.+}}, [[BETA_P]])
// THREE:        call @__catalyst_decompose_RZ_mixed_fallback_ppr_basis({{%.+}}, [[BETA_M]])
// CHECK:        scf.for
// CHECK-SAME:   [[G]]
// CHECK:          func.call @__catalyst_decompose_RZ
// CHECK:        scf.if
// CHECK:          func.call @__catalyst_decompose_RZ
// CHECK:          [[PS_PHASE:%.+]] = arith.mulf [[X]], [[HALF]]
// CHECK:          quantum.gphase([[PS_PHASE]])
// CHECK-NOT:    quantum.adjoint
// CHECK:        [[NEG:%.+]] = arith.negf [[X]]
// CHECK:        call @__catalyst_decompose_RZ{{.*}}([[NEG]],
// CHECK:        [[DOUBLE:%.+]] = arith.mulf [[X]], {{%.+}}
// CHECK:        call @__catalyst_decompose_RZ{{.*}}([[DOUBLE]],
// CHECK:        call @no_rotations({{%.+}}) : (!quantum.bit) -> !quantum.bit
// CHECK:        [[SUB:%.+]]:{{[0-9]+}} = call @sub([[X]],
// SINGLE:       {{%.+}}, [[G_OUT:%.+]] = quantum.measure [[SUB]]#1
// THREE:        {{%.+}}, [[G_OUT:%.+]] = pbc.ppm ["Z"] [[SUB]]#1
// CHECK-NEXT:   quantum.dealloc_qb [[G_OUT]]
// THREE-NEXT:   [[P_RES:%.+]], [[P_OUT:%.+]] = pbc.ppm ["Z"] [[SUB]]#2
// THREE-NEXT:   [[P_PHASE:%.+]] = arith.select [[P_RES]]
// THREE-NEXT:   quantum.gphase([[P_PHASE]])
// THREE-NEXT:   quantum.dealloc_qb [[P_OUT]]
// THREE-NEXT:   [[M_RES:%.+]], [[M_OUT:%.+]] = pbc.ppm ["Z"] [[SUB]]#3
// THREE-NEXT:   [[M_PHASE:%.+]] = arith.select [[M_RES]]
// THREE-NEXT:   quantum.gphase([[M_PHASE]])
// THREE-NEXT:   quantum.dealloc_qb [[M_OUT]]
// CHECK:        quantum.namedobs
// CHECK:        quantum.device_release
func.func @circuit(%x: f64, %n: index, %c: i1) -> f64 attributes {quantum.node} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %shots = arith.constant 0 : i64
    quantum.device shots(%shots) ["lib", "device", "{}"]
    %r = quantum.alloc( 2) : !quantum.reg
    %q0 = quantum.extract %r[ 0] : !quantum.reg -> !quantum.bit
    %q0a = scf.for %i = %c0 to %n step %c1 iter_args(%q = %q0) -> (!quantum.bit) {
        %q1 = quantum.custom "RZ"(%x) %q : !quantum.bit
        scf.yield %q1 : !quantum.bit
    }
    %q0b = scf.if %c -> (!quantum.bit) {
        %q1 = quantum.custom "PhaseShift"(%x) %q0a : !quantum.bit
        scf.yield %q1 : !quantum.bit
    } else {
        scf.yield %q0a : !quantum.bit
    }
    %q0c = quantum.adjoint(%q0b) : !quantum.bit {
    ^bb0(%arg: !quantum.bit):
        %q1 = quantum.custom "RZ"(%x) %arg : !quantum.bit
        quantum.yield %q1 : !quantum.bit
    }
    %q0d = pbc.ppr.arbitrary ["Z"](%x) %q0c : !quantum.bit
    %q0e = func.call @no_rotations(%q0d) : (!quantum.bit) -> !quantum.bit
    %r1 = quantum.insert %r[ 0], %q0e : !quantum.reg, !quantum.bit
    %r2 = func.call @sub(%r1, %x) : (!quantum.reg, f64) -> !quantum.reg
    %q = quantum.extract %r2[ 0] : !quantum.reg -> !quantum.bit
    %obs = quantum.namedobs %q[ PauliZ] : !quantum.obs
    %e = quantum.expval %obs : f64
    %r3 = quantum.insert %r2[ 0], %q : !quantum.reg, !quantum.bit
    quantum.dealloc %r3 : !quantum.reg
    quantum.device_release
    return %e : f64
}

// -----

// COM: A module without rotations is left in value semantics as it is.

// CHECK-LABEL:  func.func @no_rotation_circuit
// CHECK-NOT:    pbc.fabricate
// CHECK:        quantum.custom "Hadamard"
func.func @no_rotation_circuit(%q: !quantum.bit) -> !quantum.bit attributes {quantum.node} {
    %q1 = quantum.custom "Hadamard"() %q : !quantum.bit
    return %q1 : !quantum.bit
}
