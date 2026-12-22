# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Test decomposition rules registered on the special operations are correctly generated.

There are a few special operators that do not lower to CustomOp or OperatorOp in MLIR, and instead
lower to their own operations:
- MultiRZ
- PauliRot
- GlobalPhase
- PCPhase
- QubitUnitary

On top of the above, we also explicitly test the lowering of some operations in PennyLane:
- BasisState
"""

# RUN: %PYTHON %s | FileCheck %s

# pylint: disable = line-too-long,unused-argument

import pennylane2 as qp
from jax import numpy as jnp


def test_multirz():
    """
    Test that decomposing qp.MultiRZ works.
    """

    @qp.qjit(capture=True, target="mlir")
    @qp.qnode(qp.device("null.qubit", wires=3))
    def multirz():
        qp.MultiRZ(theta=0.1, wires=[0, 1])
        qp.MultiRZ(theta=0.2, wires=[2])
        return qp.state()

    print(multirz.mlir)


# CHECK: func.func public @multirz()
# CHECK: qref.multirz({{%.+}}) {{%.+}}, {{%.+}} : !qref.bit, !qref.bit
# CHECK: qref.multirz({{%.+}}) {{%.+}} : !qref.bit
test_multirz()


def test_paulirot():
    """
    Test that decomposing qp.PauliRot works.
    """

    @qp.qjit(capture=True, target="mlir")
    @qp.qnode(qp.device("null.qubit", wires=3))
    def paulirot():
        qp.PauliRot(theta=0.1, pauli_word="XX", wires=[0, 1])
        qp.PauliRot(theta=0.2, pauli_word="Z", wires=[2])
        qp.PauliRot(theta=0.2, pauli_word="YZX", wires=[0, 1, 2])
        return qp.state()

    print(paulirot.mlir)


# CHECK: func.func public @paulirot()
# CHECK: qref.paulirot ["X", "X"]({{%.+}}) {{%.+}}, {{%.+}} : !qref.bit, !qref.bit
# CHECK: qref.paulirot ["Z"]({{%.+}}) {{%.+}} : !qref.bit
# CHECK: qref.paulirot ["Y", "Z", "X"]({{%.+}}) {{%.+}}, {{%.+}}, {{%.+}} : !qref.bit, !qref.bit, !qref.bit
# CHECK: func.func private @__builtin_basis_change_multirz{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"PauliRot", params = [theta: f64], wires = [wires: 3], static = {pauli_word = "YZX"}>
test_paulirot()


def test_pcphase():
    """
    Test that decomposing qp.PCPhase works.
    """

    @qp.qjit(capture=True, target="mlir")
    @qp.qnode(qp.device("null.qubit", wires=3))
    def pcphase():
        qp.PCPhase(0.27, dim=3, wires=range(3))
        qp.PCPhase(0.27, dim=0, wires=range(1))
        return qp.state()

    print(pcphase.mlir)


# CHECK: func.func public @pcphase()
# CHECK: qref.pcphase({{%.+}}, dim : 3) {{%.+}}, {{%.+}}, {{%.+}} : !qref.bit, !qref.bit, !qref.bit
# CHECK: qref.pcphase({{%.+}}, dim : 0) {{%.+}} : !qref.bit
# CHECK: func.func private @__builtin_controlled_phase_shifts{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"PCPhase", params = [phi: f64], wires = [wires: 3], static = {dim = 3 : i64}>
# CHECK: func.func private @__builtin_controlled_phase_shifts{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"PCPhase", params = [phi: f64], wires = [wires: 1], static = {dim = 0 : i64}>
test_pcphase()


def test_qubit_unitary():
    """
    Test that decomposing qp.QubitUnitary works.
    """

    @qp.qjit(capture=True, target="mlir")
    @qp.qnode(qp.device("null.qubit", wires=3))
    def unitary():
        qp.QubitUnitary(jnp.eye(2), wires=[0])
        qp.QubitUnitary(jnp.eye(4), wires=[0, 1])
        qp.QubitUnitary(jnp.eye(8), wires=[0, 1, 2])
        return qp.state()

    print(unitary.mlir)


# CHECK: func.func public @unitary
# CHECK: qref.unitary({{%.+}} : tensor<2x2xcomplex<f64>>)
# CHECK: qref.unitary({{%.+}} : tensor<4x4xcomplex<f64>>)
# CHECK: qref.unitary({{%.+}} : tensor<8x8xcomplex<f64>>)
#
# CHECK: func.func private @__builtin_zyz{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"QubitUnitary", params = [U: tensor<2x2xcomplex<f64>>], wires = [wires: 1]>
#
# CHECK: func.func private @__builtin_zxz{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"QubitUnitary", params = [U: tensor<2x2xcomplex<f64>>], wires = [wires: 1]>
#
# CHECK: func.func private @__builtin_xzx{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"QubitUnitary", params = [U: tensor<2x2xcomplex<f64>>], wires = [wires: 1]>
#
# CHECK: func.func private @__builtin_xyx{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"QubitUnitary", params = [U: tensor<2x2xcomplex<f64>>], wires = [wires: 1]>
#
# CHECK: func.func private @__builtin_two_qubit{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"QubitUnitary", params = [U: tensor<4x4xcomplex<f64>>], wires = [wires: 2]>
#
# CHECK: func.func private @__builtin_multi_qubit{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"QubitUnitary", params = [U: tensor<8x8xcomplex<f64>>], wires = [wires: 3]>
test_qubit_unitary()


def test_gphase():
    """
    Test that decomposing qp.GlobalPhase works.
    Note that global phase does not have decomposition rules.
    """

    @qp.qjit(capture=True, target="mlir")
    @qp.qnode(qp.device("null.qubit", wires=3))
    def gphase():
        qp.GlobalPhase(0.27)
        return qp.state()

    print(gphase.mlir)


# CHECK: func.func public @gphase()
# CHECK: qref.gphase
test_gphase()


def test_basis_state():
    """
    Test that decomposing qp.BasisState works.
    """

    @qp.qjit(capture=True, target="mlir")
    @qp.qnode(qp.device("null.qubit", wires=3))
    def basisstate():
        qp.BasisState(jnp.array([0]), wires=[2])
        qp.BasisState(jnp.array([1, 1]), wires=[0, 1])
        return qp.state()

    print(basisstate.mlir)


# CHECK: func.func public @basisstate
# CHECK: qref.operator "BasisState"({{%.+}}: tensor<1xi1>) qubits({{%.+}})
# CHECK:   static_data = {}
# CHECK:   param_map = {state = [0]} qubit_map = {wires = [0]}
# CHECK: qref.operator "BasisState"({{%.+}}: tensor<2xi1>) qubits({{%.+}}, {{%.+}})
# CHECK:   static_data = {}
# CHECK:   param_map = {state = [0]} qubit_map = {wires = [0, 1]}
#
# CHECK: func.func private @__builtin_to_x{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"BasisState", params = [state: tensor<1xi1>], wires = [wires: 1]>
# CHECK: func.func private @__builtin_to_x{{(_[0-9]+)?}}
# CHECK-SAME:   target_gate = #quantum.op_specialization<"BasisState", params = [state: tensor<2xi1>], wires = [wires: 2]>
test_basis_state()
