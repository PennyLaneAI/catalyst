# Copyright 2024-2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test the quantum peephole passes"""

import numpy as np
import pennylane2 as qp
import pytest
from operator2_dummy_gates import NoParams, NoParamsCustomOp
from pennylane2.decomposition import add_decomps, local_decomps, register_resources
from pennylane2.transforms import to_ppr as qp_to_ppr
from pennylane2.typing import Wire

from catalyst import qjit
from catalyst.passes import (
    cancel_inverses,
    commute_ppr,
    disentangle_cnot,
    disentangle_swap,
    merge_ppr_ppm,
    merge_rotations,
    ppr_to_ppm,
    to_ppr,
)
from catalyst.utils.exceptions import CompileError

# pylint: disable=missing-function-docstring

push_single_qubit_cliffords = qp.transform(pass_name="push-single-qubit-cliffords")


### Test peephole pass decorators preserve functionality of circuits ###
@pytest.mark.parametrize("theta", [42.42])
# should be able to get rid of catalyst.passes.cancel_inverses soon, but testing both for now.
@pytest.mark.parametrize(
    "cancel_inverses_version", (cancel_inverses, qp.transforms.cancel_inverses)
)
def test_cancel_inverses_functionality(theta, backend, cancel_inverses_version):

    def circuit(x):
        qp.RX(x, wires=0)
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=0)
        return qp.probs()

    reference_workflow = qp.QNode(circuit, qp.device("default.qubit", wires=1))

    customized_device = qp.device(backend, wires=1)
    qjitted_workflow = qjit(qp.QNode(circuit, customized_device))
    optimized_workflow = qjit(cancel_inverses_version(qp.QNode(circuit, customized_device)))

    assert np.allclose(reference_workflow(theta), qjitted_workflow(theta))
    assert np.allclose(reference_workflow(theta), optimized_workflow(theta))


@pytest.mark.parametrize("theta", [42.42])
@pytest.mark.parametrize(
    "merge_rotations_version", (merge_rotations, qp.transforms.merge_rotations)
)
def test_merge_rotation_functionality(theta, backend, merge_rotations_version):

    def circuit(x):
        qp.RX(x, wires=0)
        qp.RX(x, wires=0)
        qp.RZ(x, wires=0)
        qp.adjoint(qp.RZ)(x, wires=0)
        qp.Rot(x, x, x, wires=0)
        qp.Rot(x, x, x, wires=0)
        qp.PhaseShift(x, wires=0)
        qp.PhaseShift(x, wires=0)
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=0)
        return qp.probs()

    reference_workflow = qp.QNode(circuit, qp.device("default.qubit", wires=1))

    customized_device = qp.device(backend, wires=1)
    qjitted_workflow = qjit(qp.QNode(circuit, customized_device))
    optimized_workflow = qjit(merge_rotations_version(qp.QNode(circuit, customized_device)))

    assert np.allclose(reference_workflow(theta), qjitted_workflow(theta))
    assert np.allclose(reference_workflow(theta), optimized_workflow(theta))


@pytest.mark.parametrize("theta", [42.42])
def test_cancel_inverses_functionality_outside_qjit(theta, backend):

    @cancel_inverses
    @qp.qnode(qp.device(backend, wires=1))
    def f(x):
        qp.RX(x, wires=0)
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=0)
        return qp.probs()

    @qjit
    def workflow():
        @cancel_inverses
        @qp.qnode(qp.device(backend, wires=1))
        def g(x):
            qp.RX(x, wires=0)
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=0)
            return qp.probs()

        _f = f(theta)
        _g = g(theta)
        return _f, _g

    assert np.allclose(workflow()[0], workflow()[1])


def test_chained_passes():
    """
    Test that chained passes are present in the transform passes.
    """

    @qjit
    @merge_rotations
    @cancel_inverses
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def test_chained_apply_passes_workflow(x: float):
        qp.Hadamard(wires=[1])
        qp.RX(x, wires=[0])
        qp.RX(-x, wires=[0])
        qp.Hadamard(wires=[1])
        return qp.expval(qp.PauliY(wires=0))

    mlir = test_chained_apply_passes_workflow.mlir
    assert "cancel-inverses" in mlir
    assert "merge-rotations" in mlir


# Captured decomposition rules still share the module with the circuit.
@pytest.mark.xfail(
    reason="disentangle passes cannot analyze captured decomposition rules",
    raises=CompileError,
    strict=True,
)
@pytest.mark.parametrize("initial_wire", [0, 1])
def test_disentangle_passes(initial_wire):
    """
    Test that disentangle passes preserve circuits with captured decomposition rules.
    """

    @register_resources({qp.CNOT(wires=Wire[2]): 1})
    def custom_cnot(reg):
        qp.CNOT(wires=reg)

    @register_resources({qp.SWAP(wires=Wire[2]): 1})
    def custom_swap(wires):
        qp.SWAP(wires=wires)

    with local_decomps():
        add_decomps(NoParams, custom_cnot)
        add_decomps(NoParamsCustomOp, custom_swap)

        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit():
            qp.X(initial_wire)
            NoParams(reg=[0, 1])
            NoParamsCustomOp(wires=[0, 1])
            return qp.state()

        circuit_with_no_disentangle_passes = qjit(circuit, capture=True)
        circuit_with_disentangle_passes = qjit(
            disentangle_cnot(disentangle_swap(circuit)), capture=True
        )

        input_mlir_string = circuit_with_disentangle_passes.mlir
        assert 'frontend_name = "custom_cnot"' in input_mlir_string
        assert 'frontend_name = "custom_swap"' in input_mlir_string
        assert "disentangle-cnot" in input_mlir_string
        assert "disentangle-swap" in input_mlir_string

        assert np.allclose(circuit_with_no_disentangle_passes(), circuit_with_disentangle_passes())


def test_convert_clifford_to_ppr():

    pipe = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipe, target="mlir")
    @to_ppr
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def test_convert_clifford_to_ppr_workflow():
        qp.H(0)
        qp.S(1)
        qp.T(0)
        qp.CNOT([0, 1])

    assert 'transform.apply_registered_pass "to-ppr"' in test_convert_clifford_to_ppr_workflow.mlir
    optimized_ir = test_convert_clifford_to_ppr_workflow.mlir_opt
    assert 'transform.apply_registered_pass "to-ppr"' not in optimized_ir
    assert "pbc.ppr" in optimized_ir

    ppm_specs_output = qp.analyze(test_convert_clifford_to_ppr_workflow, level=1)().resources

    gate_types = ppm_specs_output.quantum_operations
    assert gate_types.get("PPR-pi/4-w1", 0) == 6
    assert gate_types.get("PPR-pi/4-w2", 0) == 1
    assert gate_types.get("PPR-pi/8-w1", 0) == 1
    assert ppm_specs_output.any_commuting_depth == 4
    assert ppm_specs_output.qubit_disjoint_depth == 6


def test_convert_cz_to_ppr():

    pipe = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipe, target="mlir")
    def test_convert_cz_to_ppr_workflow():

        @to_ppr
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def f():
            qp.CZ(wires=[0, 1])

        return f()

    assert 'transform.apply_registered_pass "to-ppr"' in test_convert_cz_to_ppr_workflow.mlir
    optimized_ir = test_convert_cz_to_ppr_workflow.mlir_opt
    assert 'transform.apply_registered_pass "to-ppr"' not in optimized_ir
    assert 'pbc.ppr ["Z", "Z"](4)' in optimized_ir
    assert 'pbc.ppr ["Z"](-4)' in optimized_ir
    assert "quantum.custom" not in optimized_ir


def test_commute_ppr():

    pipe = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipe, target="mlir", skip_preprocess=True)
    @commute_ppr
    @to_ppr
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def test_commute_ppr_workflow():
        qp.H(0)
        qp.S(1)
        qp.T(0)
        qp.CNOT([0, 1])
        qp.measure(0)
        qp.measure(1)

    assert 'transform.apply_registered_pass "commute-ppr"' in test_commute_ppr_workflow.mlir
    optimized_ir = test_commute_ppr_workflow.mlir_opt
    assert 'transform.apply_registered_pass "commute-ppr"' not in optimized_ir
    assert "pbc.ppr" in optimized_ir
    assert "pbc.ppm" in optimized_ir

    ppm_specs_output = qp.analyze(test_commute_ppr_workflow, level=2)().resources

    gate_types = ppm_specs_output.quantum_operations

    assert gate_types.get("PPM-w1", 0) == 2
    assert gate_types.get("PPR-pi/4-w1", 0) == 6
    assert gate_types.get("PPR-pi/4-w2", 0) == 1
    assert gate_types.get("PPR-pi/8-w1", 0) == 1
    assert ppm_specs_output.any_commuting_depth == 5
    assert ppm_specs_output.qubit_disjoint_depth == 7


def test_push_single_qubit_cliffords():

    pipe = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipe, target="mlir")
    @push_single_qubit_cliffords
    @to_ppr
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def test_push_single_qubit_cliffords_workflow():
        qp.H(0)
        qp.T(0)
        qp.CNOT([0, 1])
        return qp.expval(qp.Z(0))

    pass_name = 'transform.apply_registered_pass "push-single-qubit-cliffords"'
    assert pass_name in test_push_single_qubit_cliffords_workflow.mlir
    optimized_ir = test_push_single_qubit_cliffords_workflow.mlir_opt
    assert pass_name not in optimized_ir
    assert 'pbc.ppr ["X"](8)' in optimized_ir
    assert 'pbc.ppr ["X", "X"](4)' in optimized_ir
    assert "PauliX" in optimized_ir

    resources = qp.analyze(test_push_single_qubit_cliffords_workflow, level=2)().resources

    gate_types = resources.quantum_operations
    assert gate_types.get("PPR-pi/4-w1", 0) == 0
    assert gate_types.get("PPR-pi/2-w1", 0) == 0
    assert gate_types.get("PPR-pi/4-w2", 0) == 1
    assert gate_types.get("PPR-pi/8-w1", 0) == 1


@pytest.mark.parametrize("theta", [0.42])
def test_push_single_qubit_cliffords_functionality(theta, backend):

    def circuit(x):
        qp.RY(x, 0)
        qp.H(0)
        qp.T(0)
        qp.CNOT([0, 1])
        qp.X(1)

        @qp.for_loop(0, 3, 1)
        def loop(_):
            qp.T(0)
            qp.S(1)

        loop()
        qp.RX(x, wires=1)
        qp.H(1)
        return qp.expval(qp.Z(0)), qp.expval(qp.Y(1)), qp.var(qp.X(0))

    reference_workflow = qjit(qp.QNode(circuit, qp.device(backend, wires=2)))
    optimized_workflow = qjit(
        push_single_qubit_cliffords(to_ppr(qp.QNode(circuit, qp.device(backend, wires=2))))
    )

    assert np.allclose(reference_workflow(theta), optimized_workflow(theta))


def test_merge_ppr_ppm():

    pipe = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipe, target="mlir", skip_preprocess=True)
    @merge_ppr_ppm
    @to_ppr
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def test_merge_ppr_ppm_workflow():
        qp.H(0)
        qp.S(1)
        qp.CNOT([0, 1])
        qp.measure(0)
        qp.measure(1)

    assert 'transform.apply_registered_pass "merge-ppr-ppm"' in test_merge_ppr_ppm_workflow.mlir
    optimized_ir = test_merge_ppr_ppm_workflow.mlir_opt
    assert 'transform.apply_registered_pass "merge-ppr-ppm"' not in optimized_ir
    assert 'pbc.ppm ["Z", "X"]' in optimized_ir
    assert 'pbc.ppm ["X"]' in optimized_ir

    ppm_specs_output = qp.analyze(test_merge_ppr_ppm_workflow, level=2)().resources

    gate_types = ppm_specs_output.quantum_operations
    assert gate_types.get("PPM-w1", 0) == 1
    assert gate_types.get("PPM-w2", 0) == 1
    assert ppm_specs_output.any_commuting_depth == 1
    assert ppm_specs_output.qubit_disjoint_depth == 2


def test_ppr_to_ppm_auto_corrected():

    pipe = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipe, target="mlir", skip_preprocess=True)
    @ppr_to_ppm(decompose_method="auto-corrected")
    @to_ppr
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def test_ppr_to_ppm_workflow():
        qp.H(0)
        qp.S(1)
        qp.T(0)
        qp.CNOT([0, 1])
        qp.measure(0)
        qp.measure(1)

    assert 'transform.apply_registered_pass "ppr-to-ppm"' in test_ppr_to_ppm_workflow.mlir
    optimized_ir = test_ppr_to_ppm_workflow.mlir_opt
    assert 'transform.apply_registered_pass "ppr-to-ppm"' not in optimized_ir

    specs_output = qp.analyze(test_ppr_to_ppm_workflow, level=1)()
    gate_types = specs_output.resources.quantum_operations

    assert gate_types["GlobalPhase"] == 4
    assert gate_types["PPR-pi/4-w1"] == 6
    assert gate_types["PPR-pi/4-w2"] == 1
    assert gate_types["PPR-pi/8-w1"] == 1


def test_ppr_to_ppm_inject_magic_state():

    pipe = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipe, target="mlir", skip_preprocess=True)
    @ppr_to_ppm(decompose_method="clifford-corrected", avoid_y_measure=True)
    @to_ppr
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def test_ppr_to_ppm_workflow():
        qp.H(0)
        qp.S(1)
        qp.T(0)
        qp.CNOT([0, 1])
        qp.measure(0)
        qp.measure(1)

    assert 'transform.apply_registered_pass "ppr-to-ppm"' in test_ppr_to_ppm_workflow.mlir
    optimized_ir = test_ppr_to_ppm_workflow.mlir_opt
    assert 'transform.apply_registered_pass "ppr-to-ppm"' not in optimized_ir

    specs_output = qp.analyze(test_ppr_to_ppm_workflow, level=1)()
    gate_types = specs_output.resources.quantum_operations

    assert gate_types["PPR-pi/4-w1"] == 6
    assert gate_types["PPR-pi/4-w2"] == 1
    assert gate_types["PPR-pi/8-w1"] == 1
    assert gate_types["PPM-w1"] == 2


def test_ppr_to_ppm_pauli_corrected():

    pipe = [("pipe", ["quantum-compilation-stage"])]

    @qjit(pipelines=pipe, target="mlir", skip_preprocess=True)
    @ppr_to_ppm(decompose_method="pauli-corrected")
    @to_ppr
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def test_ppr_to_ppm_workflow():
        qp.H(0)
        qp.S(1)
        qp.T(0)
        qp.CNOT([0, 1])
        qp.measure(0)
        qp.measure(1)

    assert 'transform.apply_registered_pass "ppr-to-ppm"' in test_ppr_to_ppm_workflow.mlir
    optimized_ir = test_ppr_to_ppm_workflow.mlir_opt
    assert 'transform.apply_registered_pass "ppr-to-ppm"' not in optimized_ir

    specs_output = qp.analyze(test_ppr_to_ppm_workflow, level=1)()
    gate_types = specs_output.resources.quantum_operations
    assert gate_types["PPR-pi/4-w1"] == 6
    assert gate_types["PPR-pi/4-w2"] == 1
    assert gate_types["PPR-pi/8-w1"] == 1
    assert gate_types["PPM-w1"] == 2


def test_commute_ppr_and_merge_ppr_ppm_with_max_pauli_size():

    pipe = [("pipe", ["quantum-compilation-stage"])]
    device = qp.device("lightning.qubit", wires=3)

    @qjit(pipelines=pipe, target="mlir", skip_preprocess=True)
    @merge_ppr_ppm
    @commute_ppr(max_pauli_size=2)
    @to_ppr
    @qp.qnode(device)
    def f_workflow():
        qp.CNOT([0, 2])
        qp.T(0)
        qp.measure(0)
        qp.measure(1)

    @qjit(pipelines=pipe, target="mlir", skip_preprocess=True)
    @merge_ppr_ppm(max_pauli_size=1)
    @commute_ppr
    @to_ppr
    @qp.qnode(device)
    def g_workflow():
        qp.CNOT([0, 2])
        qp.T(0)
        qp.T(1)
        qp.CNOT([0, 1])
        qp.measure(0)
        qp.measure(1)

    for workflow in (f_workflow, g_workflow):
        assert 'transform.apply_registered_pass "commute-ppr"' in workflow.mlir
        assert 'transform.apply_registered_pass "merge-ppr-ppm"' in workflow.mlir

        optimized_ir = workflow.mlir_opt
        assert 'transform.apply_registered_pass "commute-ppr"' not in optimized_ir
        assert 'transform.apply_registered_pass "merge-ppr-ppm"' not in optimized_ir

    f_specs = qp.analyze(f_workflow, level=3)().resources
    assert f_specs.quantum_operations.get("PPM-w1", 0) == 2
    assert f_specs.quantum_operations.get("PPR-pi/8-w1", 0) == 1
    assert f_specs.any_commuting_depth == 1
    assert f_specs.qubit_disjoint_depth == 2

    g_specs = qp.analyze(g_workflow, level=3)().resources
    gate_types = g_specs.quantum_operations
    assert gate_types.get("PPM-w1", 0) == 2
    assert gate_types.get("PPR-pi/4-w1", 0) == 1
    assert gate_types.get("PPR-pi/4-w2", 0) == 2
    assert gate_types.get("PPR-pi/8-w1", 0) == 2
    assert g_specs.any_commuting_depth == 3
    assert g_specs.qubit_disjoint_depth == 6


def test_merge_rotation_ppr():
    """Test that the merge_rotation pass correctly merges PPRs."""

    my_pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qp.qjit(pipelines=my_pipeline, target="mlir", capture=True, collect_decomp_rules=False)
    def test_merge_rotation_ppr_workflow():
        @qp.transforms.merge_rotations  # have to use qp to be capture-compatible
        @qp_to_ppr
        @qp.qnode(qp.device("lightning.qubit", wires=3))
        def circuit():
            qp.PauliRot(np.pi / 2, pauli_word="XYZ", wires=[0, 1, 2])
            qp.PauliRot(np.pi / 2, pauli_word="XYZ", wires=[0, 1, 2])

        return circuit()

    ir = test_merge_rotation_ppr_workflow.mlir
    ir_opt = test_merge_rotation_ppr_workflow.mlir_opt

    assert 'transform.apply_registered_pass "merge-rotations"' in ir
    assert 'pbc.ppr ["X", "Y", "Z"](4)' not in ir_opt
    assert 'pbc.ppr ["X", "Y", "Z"](2)' in ir_opt


def test_merge_rotation_arbitrary_angle_ppr():
    """Test that the merge_rotation pass correctly merges arbtirary angle PPRs."""

    my_pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qp.qjit(pipelines=my_pipeline, target="mlir", capture=True, collect_decomp_rules=False)
    def test_merge_rotation_ppr_workflow():
        @qp.transforms.merge_rotations
        @qp_to_ppr
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit(x, y):
            qp.PauliRot(x, pauli_word="ZY", wires=[0, 1])
            qp.PauliRot(y, pauli_word="ZY", wires=[0, 1])

        return circuit(2.6, 0.3)

    ir = test_merge_rotation_ppr_workflow.mlir
    ir_opt = test_merge_rotation_ppr_workflow.mlir_opt

    assert 'transform.apply_registered_pass "merge-rotations"' in ir
    assert "pbc.ppr.arbitrary" not in ir
    assert "arith.addf" not in ir

    assert "arith.addf" in ir_opt
    assert ir_opt.count('pbc.ppr.arbitrary ["Z", "Y"]') == 1


def test_clifford_to_ppm():

    @qp.qnode(qp.device("lightning.qubit", wires=6))
    def cir():
        for idx in range(5):
            qp.H(idx)
            qp.CNOT(wires=[idx, idx + 1])
            qp.T(idx)
            qp.T(idx + 1)
        return [qp.expval(qp.PauliZ(idx)) for idx in range(5)]

    to_ppr_transform = qp.transform(pass_name="to-ppr")
    ppr_to_ppm_transform = qp.transform(pass_name="ppr-to-ppm")
    to_ppr_cir = to_ppr_transform(cir)

    auto_corrected_cir = ppr_to_ppm_transform(decompose_method="auto-corrected")(to_ppr_cir)

    clifford_corrected_cir = ppr_to_ppm_transform(
        decompose_method="clifford-corrected", avoid_y_measure=True
    )(to_ppr_cir)

    pauli_corrected_cir = ppr_to_ppm_transform(decompose_method="pauli-corrected")(to_ppr_cir)

    auto_qjit_cir = qp.qjit(auto_corrected_cir, capture=True, collect_decomp_rules=False)
    clifford_qjit_cir = qp.qjit(clifford_corrected_cir, capture=True, collect_decomp_rules=False)
    pauli_qjit_cir = qp.qjit(pauli_corrected_cir, capture=True, collect_decomp_rules=False)

    baseline_cir = cir()

    assert np.allclose(auto_qjit_cir(), baseline_cir)
    assert np.allclose(clifford_qjit_cir(), baseline_cir)
    assert np.allclose(pauli_qjit_cir(), baseline_cir)


def test_decompose_arbitrary_ppr():
    """
    Test the `decompose_arbitrary_ppr` pass.
    """

    my_pipeline = [("pipe", ["quantum-compilation-stage"])]

    @qp.qjit(pipelines=my_pipeline, target="mlir", capture=True, collect_decomp_rules=False)
    def test_decompose_arbitrary_ppr_workflow():
        @qp.transform(pass_name="decompose-arbitrary-ppr")
        @qp.transform(pass_name="to-ppr")
        @qp.qnode(qp.device("lightning.qubit", wires=3))
        def circuit():
            qp.PauliRot(0.123, pauli_word="XYZ", wires=[0, 1, 2])

        return circuit()

    ir = test_decompose_arbitrary_ppr_workflow.mlir
    ir_opt = test_decompose_arbitrary_ppr_workflow.mlir_opt

    assert 'transform.apply_registered_pass "decompose-arbitrary-ppr"' in ir
    assert 'pbc.ppr.arbitrary ["X", "Y", "Z"]' not in ir_opt
    assert 'pbc.ppm ["X", "Y", "Z", "Z"]' in ir_opt
    assert 'pbc.ppr.arbitrary ["Z"]' in ir_opt
    assert 'pbc.ppr ["X", "Y", "Z"](2)' in ir_opt


class TestLowerPBCInitOps:
    """Test that the lower-pbc-init-ops pass correctly lowers fabricate/prepare ops to gates."""

    @pytest.mark.parametrize(
        "gates",
        [
            (lambda: qp.Identity(0)),
            (lambda: qp.PauliX(0)),
            (lambda: (qp.H(0), qp.PauliZ(0))),
            (lambda: qp.H(0)),
            (lambda: (qp.H(0), qp.T(0))),
            (lambda: (qp.H(0), qp.S(0))),
            (lambda: (qp.H(0), qp.adjoint(qp.T(0)))),
            (lambda: (qp.H(0), qp.adjoint(qp.S(0)))),
        ],
    )
    def test_lower_pbc_init_ops_preserves_states(self, gates):
        """Test that lower-pbc-init-ops correctly lowers states through the PPR/PPM pipeline."""

        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def baseline_circuit():
            gates()
            return (
                qp.expval(qp.PauliX(0)),
                qp.expval(qp.PauliY(0)),
                qp.expval(qp.PauliZ(0)),
            )

        to_ppr_circuit = qp.transform(pass_name="to-ppr")(baseline_circuit)
        lowered_circuit = qp.transform(pass_name="ppr-to-ppm")(to_ppr_circuit)

        baseline_circuit = qp.qjit(baseline_circuit, capture=True)
        to_ppr_circuit = qp.qjit(to_ppr_circuit, capture=True)
        lowered_circuit = qp.qjit(lowered_circuit, capture=True)

        baseline_result = baseline_circuit()
        to_ppr_result = to_ppr_circuit()
        lowered_result = lowered_circuit()

        assert np.allclose(baseline_result, to_ppr_result)
        assert np.allclose(to_ppr_result, lowered_result)


if __name__ == "__main__":
    pytest.main(["-x", __file__])
