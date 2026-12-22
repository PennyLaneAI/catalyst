# Copyright 2024 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# RUN: %PYTHON %s | FileCheck %s

"""Test Pauli rotations and Pauli measurements with FTQC device."""

from functools import partial

import numpy as np
import pennylane2 as qp
from pennylane2.transforms import (
    commute_ppr,
    merge_ppr_ppm,
    ppm_compilation,
    ppr_to_ppm,
)

from catalyst import qjit
from catalyst.passes import to_pbc


def test_pauli_rot_lowering():
    """Test that qp.PauliRot is lowered to quantum.paulirot."""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(np.pi / 4, "X", wires=0)

    # CHECK: [[cst:%.+]]  = arith.constant 0.78539816339744828
    # CHECK: quantum.paulirot ["X"]([[cst]])
    print(circuit.mlir_opt)
    qp.capture.disable()


test_pauli_rot_lowering()


def test_single_qubit_pauli_rotations():
    """Test single qubit PauliRot"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(np.pi / 4, "X", wires=0)
        qp.PauliRot(np.pi / 2, "Y", wires=0)
        qp.PauliRot(np.pi, "Z", wires=0)

    # CHECK: [[q0:%.+]] = pbc.ppr ["X"](8)
    # CHECK: [[q1:%.+]] = pbc.ppr ["Y"](4) [[q0]]
    # CHECK: [[q2:%.+]] = pbc.ppr ["Z"](2) [[q1]]
    print(circuit.mlir_opt)
    qp.capture.disable()


test_single_qubit_pauli_rotations()


def test_arbitrary_angle_pauli_rotations():
    """Test arbitrary angle PauliRot"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(0.42, "X", wires=0)

    # CHECK: [[cst:%.+]] = arith.constant 2.100000e-01 : f64
    # CHECK: [[q0:%.+]] = pbc.ppr.arbitrary ["X"]([[cst]])
    print(circuit.mlir_opt)
    qp.capture.disable()


test_arbitrary_angle_pauli_rotations()


def test_arbitrary_negative_angle_pauli_rotations():
    """Test arbitrary angle PauliRot"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(-0.42, "X", wires=0)

    # CHECK: [[cst:%.+]] = arith.constant -2.100000e-01 : f64
    # CHECK: [[q0:%.+]] = pbc.ppr.arbitrary ["X"]([[cst]])
    print(circuit.mlir_opt)
    qp.capture.disable()


test_arbitrary_negative_angle_pauli_rotations()


def test_dynamic_angle_pauli_rotations():
    """Test dynamic angle PauliRot"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit(x: float):
        qp.PauliRot(x, "X", wires=0)

    # CHECK: [[cst:%.+]] = arith.constant 2.000000e+00 : f64
    # CHECK: [[extracted:%.+]] = tensor.extract
    # CHECK: [[div:%.+]] = arith.divf [[extracted]], [[cst]] : f64
    # CHECK: [[q0:%.+]] = pbc.ppr.arbitrary ["X"]([[div]])
    print(circuit.mlir_opt)
    qp.capture.disable()


test_dynamic_angle_pauli_rotations()


def test_multi_qubit_pauli_rotations():
    """Test multi-qubit PauliRot"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=3)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(np.pi / 4, "XYZ", wires=[0, 1, 2])
        qp.PauliRot(np.pi / 2, "YZ", wires=[1, 2])
        qp.PauliRot(np.pi, "ZX", wires=[0, 2])
        qp.PauliRot(np.pi / 4, "XYZ", wires=[0, 1, 2])

    # CHECK: [[q0:%.+]]:3 = pbc.ppr ["X", "Y", "Z"](8)
    # CHECK: [[q1:%.+]]:2 = pbc.ppr ["Y", "Z"](4) [[q0]]#1, [[q0]]#2
    # CHECK: [[q2:%.+]]:2 = pbc.ppr ["Z", "X"](2) [[q0]]#0, [[q1]]#1
    # CHECK: [[q3:%.+]]:3 = pbc.ppr ["X", "Y", "Z"](8) [[q2]]#0, [[q1]]#0, [[q2]]#1
    print(circuit.mlir_opt)
    qp.capture.disable()


test_multi_qubit_pauli_rotations()


def test_arbitrary_angle_multi_qubit_pauli_rotations():
    """Test arbitrary angle multi-qubit PauliRot"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=3)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(0.42, "XZ", wires=[0, 1])
        qp.PauliRot(0.84, "YX", wires=[0, 1])

    # CHECK: [[cst:%.+]] = arith.constant 4.200000e-01 : f64
    # CHECK: [[cst_1:%.+]] = arith.constant 2.100000e-01 : f64
    # CHECK: [[q0:%.+]]:2 = pbc.ppr.arbitrary ["X", "Z"]([[cst_1]])
    # CHECK: [[q1:%.+]]:2 = pbc.ppr.arbitrary ["Y", "X"]([[cst]]) [[q0]]#0, [[q0]]#1
    print(circuit.mlir_opt)
    qp.capture.disable()


test_arbitrary_angle_multi_qubit_pauli_rotations()


def test_dynamic_angle_multi_qubit_pauli_rotations():
    """Test dynamic angle multi-qubit PauliRot"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=3)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit(x: float):
        qp.PauliRot(x, "XZ", wires=[0, 1])
        qp.PauliRot(x, "YX", wires=[0, 1])

    # CHECK: [[cst:%.+]] = arith.constant 2.000000e+00 : f64
    # CHECK: [[extracted:%.+]] = tensor.extract
    # CHECK: [[div:%.+]] = arith.divf [[extracted]], [[cst]] : f64
    # CHECK: [[q0:%.+]]:2 = pbc.ppr.arbitrary ["X", "Z"]([[div]])
    # CHECK: [[extracted_1:%.+]] = tensor.extract
    # CHECK: [[div_1:%.+]] = arith.divf [[extracted_1]], [[cst]] : f64
    # CHECK: [[q1:%.+]]:2 = pbc.ppr.arbitrary ["Y", "X"]([[div_1]]) [[q0]]#0, [[q0]]#1
    print(circuit.mlir_opt)
    qp.capture.disable()


test_dynamic_angle_multi_qubit_pauli_rotations()


def test_single_qubit_pauli_measurements():
    """Test single qubit PauliMeasure"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.pauli_measure("X", wires=0)
        qp.pauli_measure("Y", wires=0)
        qp.pauli_measure("Z", wires=0)

    # CHECK: [[m0:%.+]], [[q0:%.+]] = pbc.ppm ["X"]
    # CHECK: [[m1:%.+]], [[q1:%.+]] = pbc.ppm ["Y"] [[q0]]
    # CHECK: [[m2:%.+]], [[q2:%.+]] = pbc.ppm ["Z"] [[q1]]
    print(circuit.mlir_opt)
    qp.capture.disable()


test_single_qubit_pauli_measurements()


def test_multi_qubit_pauli_measurements():
    """Test multi-qubit PauliMeasure"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=3)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.pauli_measure("XYZ", wires=[0, 1, 2])
        qp.pauli_measure("ZX", wires=[1, 2])
        qp.pauli_measure("XYZ", wires=[0, 1, 2])

    # CHECK: [[m0:%.+]], [[q0:%.+]]:3 = pbc.ppm ["X", "Y", "Z"]
    # CHECK: [[m1:%.+]], [[q1:%.+]]:2 = pbc.ppm ["Z", "X"] [[q0]]#1, [[q0]]#2
    # CHECK: [[m2:%.+]], [[q2:%.+]]:3 = pbc.ppm ["X", "Y", "Z"] [[q0]]#0, [[q1]]#0, [[q1]]#1
    print(circuit.mlir_opt)
    qp.capture.disable()


test_multi_qubit_pauli_measurements()


def test_pauli_rot_and_measure_combined():
    """Test PauliRot and PauliMeasrue"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=2)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(np.pi / 4, "X", wires=0)
        qp.PauliRot(np.pi / 2, "Y", wires=1)
        qp.PauliRot(np.pi / 4, "XY", wires=[0, 1])
        qp.pauli_measure("X", wires=0)
        qp.pauli_measure("Y", wires=1)
        qp.pauli_measure("XY", wires=[0, 1])

    # CHECK: pbc.ppr ["X"](8)
    # CHECK: pbc.ppr ["Y"](4)
    # CHECK: pbc.ppr ["X", "Y"](8)
    # CHECK: pbc.ppm ["X"]
    # CHECK: pbc.ppm ["Y"]
    # CHECK: pbc.ppm ["X", "Y"]
    print(circuit.mlir_opt)
    qp.capture.disable()


test_pauli_rot_and_measure_combined()


def test_clifford_t_ppr_ppm_combined():
    """Test to-pbc pass with Clifford+T gates, PPR gates, and PPM gates"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=3)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.S(wires=1)
        qp.Hadamard(wires=1)
        qp.T(wires=1)
        qp.PauliRot(np.pi / 2, "YZ", wires=[1, 2])
        qp.pauli_measure("YZ", wires=[1, 2])

    # CHECK: pbc.ppr ["Z"](4)
    # CHECK: pbc.ppr ["Z"](4)
    # CHECK: pbc.ppr ["X"](4)
    # CHECK: pbc.ppr ["Z"](4)
    # CHECK: pbc.ppr ["Z"](8)
    # CHECK: pbc.ppr ["Y", "Z"](4)
    # CHECK: pbc.ppm ["Y", "Z"]
    print(circuit.mlir_opt)
    qp.capture.disable()


test_clifford_t_ppr_ppm_combined()


def test_commute_ppr():
    """Test commute-ppr pass"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @commute_ppr
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        # The PauliRot and S gate should be commuted to the back after T gate.
        qp.PauliRot(np.pi / 2, "Z", wires=0)  # Clifford gate
        qp.S(wires=0)  # Clifford gate
        qp.T(wires=0)  # Non-Clifford gate

    # CHECK: pbc.ppr ["Z"](8)
    # CHECK: pbc.ppr ["Z"](4)
    # CHECK: pbc.ppr ["Z"](4)
    print(circuit.mlir_opt)
    qp.capture.disable()


test_commute_ppr()


def test_merge_ppr_ppm():
    """Test merge-ppr-ppm pass"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @merge_ppr_ppm
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(np.pi / 2, "Z", wires=0)
        qp.pauli_measure("X", wires=0)

    # CHECK: pbc.ppm ["Y"](-)
    print(circuit.mlir_opt)
    qp.capture.disable()


test_merge_ppr_ppm()


def test_ppr_to_ppm():
    """Test ppr_to_ppm pass"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @ppr_to_ppm
    @merge_ppr_ppm
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(np.pi / 2, "X", wires=0)
        qp.PauliRot(np.pi / 4, "Y", wires=0)
        qp.pauli_measure("X", wires=0)

    # CHECK:     pbc.ppm ["X", "Y"]
    # CHECK:     [[m:%.+]], {{.+}} = pbc.ppm ["Y", "Z"]
    # CHECK:     pbc.select.ppm ([[m]] ? ["Y"] : ["X"])
    # CHECK-NOT: pbc.ppr ["Y"](8)
    # CHECK:     pbc.ppm ["X"]
    print(circuit.mlir_opt)
    qp.capture.disable()


test_ppr_to_ppm()


def test_ppm_compilation():
    """Test ppm_compilation pass"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @ppm_compilation
    @qp.qnode(device=dev)
    def circuit():
        qp.Hadamard(wires=0)
        qp.PauliRot(np.pi / 2, "X", wires=0)
        qp.PauliRot(np.pi / 4, "Y", wires=0)
        qp.T(wires=0)
        qp.pauli_measure("X", wires=0)

    # CHECK: [[m:%.+]], {{.+}} = pbc.ppm ["X", "Z"]
    # CHECK: pbc.select.ppm ([[m]] ? ["Y"] : ["X"])
    # CHECK: pbc.ppr ["X"](2)
    # CHECK: pbc.ppm ["Y", "Z"]
    # CHECK-NOT: pbc.ppr ["Z"](8)
    print(circuit.mlir_opt)
    qp.capture.disable()


test_ppm_compilation()


def test_pauli_rot_and_measure_with_cond():
    """Test PauliRot and PauliMeasure works with qp.cond"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=1)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(np.pi / 2, wires=0, pauli_word="Z")
        m = qp.pauli_measure("Z", wires=0)
        qp.cond(m, partial(qp.PauliRot, pauli_word="Z"))(theta=np.pi / 2, wires=0)

    # CHECK: [[q0:%.+]] = pbc.ppr ["Z"](4)
    # CHECK: pbc.ppm ["Z"]
    # CHECK: scf.if
    # CHECK: pbc.ppr ["Z"](4)
    # CHECK: scf.yield
    # CHECK: else
    # CHECK: scf.yield
    print(circuit.mlir_opt)
    qp.capture.disable()


test_pauli_rot_and_measure_with_cond()


def test_pauli_rot_with_adjoint_region():
    """Test PauliRot with qp.adjoint region"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=2)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    def f():
        qp.PauliRot(np.pi / 4, "XZ", wires=[0, 1])

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.PauliRot(np.pi / 2, "YX", wires=[0, 1])
        qp.adjoint(f)()

    # CHECK: pbc.ppr ["Y", "X"](4)
    # CHECK: pbc.ppr ["X", "Z"](-8)
    print(circuit.mlir_opt)
    qp.capture.disable()


test_pauli_rot_with_adjoint_region()


def test_pauli_rot_with_adjoint_single_gate():
    """Test PauliRot with qp.adjoint as a direct gate"""
    qp.capture.enable()
    dev = qp.device("null.qubit", wires=2)

    pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipeline, target="mlir", collect_decomp_rules=False)
    @to_pbc
    @qp.qnode(device=dev)
    def circuit():
        qp.adjoint(qp.PauliRot(np.pi / 2, "XZ", wires=[0, 1]))

    # CHECK: pbc.ppr ["X", "Z"](-4)
    print(circuit.mlir_opt)
    qp.capture.disable()


test_pauli_rot_with_adjoint_single_gate()
