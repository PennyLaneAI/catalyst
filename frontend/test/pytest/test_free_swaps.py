# Copyright 2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Integration tests for SWAP elimination through qubit relabeling."""

from math import pi

import pennylane2 as qp
import pytest

from catalyst import qjit
from catalyst.utils.exceptions import CompileError


def _compile_relabel(circuit):
    """Isolate relabeling from device decomposition in executable tests."""
    return qjit(
        qp.transform(pass_name="lower-swaps")(circuit),
        capture=True,
        skip_preprocess=True,
        collect_decomp_rules=False,
    )


def test_terminal_wire_order_and_later_gates(backend):
    """Both subsequent gates and observables use the permuted logical wires."""

    @qp.qnode(qp.device(backend, wires=2))
    def circuit(theta):
        qp.RY(theta, 0)
        qp.X(1)
        qp.SWAP([0, 1])
        qp.X(0)
        return qp.probs(wires=[1, 0]), qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

    compiled = _compile_relabel(circuit)
    theta = 0.43
    probabilities, z0, z1 = compiled(theta)

    assert qp.math.allclose(
        probabilities, [qp.math.cos(theta / 2) ** 2, 0, qp.math.sin(theta / 2) ** 2, 0], atol=1e-10
    )
    assert qp.math.allclose([z0, z1], [1, qp.math.cos(theta)], atol=1e-10)
    assert "__catalyst__qis__SWAP" not in compiled.llvmir


@pytest.mark.parametrize("num_aux", [1, 2])
def test_allocation_release_and_reuse(backend, num_aux):
    """Releasing an auxiliary register follows its updated qubit handles."""

    @qp.qnode(qp.device(backend, wires=1))
    def circuit():
        qp.X(0)
        with qp.allocate(num_aux) as aux:
            qp.SWAP([0, aux[0]])
            if num_aux == 2:
                qp.X(aux[1])
                qp.SWAP([0, aux[1]])
        with qp.allocate(1, restored=True) as fresh:
            qp.CNOT([0, fresh[0]])
            qp.CNOT([0, fresh[0]])
        return qp.expval(qp.Z(0))

    compiled = _compile_relabel(circuit)
    assert qp.math.allclose(compiled(), 1 if num_aux == 1 else -1, atol=1e-10)
    assert "__catalyst__qis__SWAP" not in compiled.llvmir


@pytest.mark.parametrize("state", ["zero", "magic-T"])
def test_nested_allocations_preserve_coherence_and_entanglement(backend, state):
    """A state crosses both auxiliary registers while the released qubits return to zero."""

    @qp.qnode(qp.device(backend, wires=2))
    def circuit(theta):
        qp.H(0)
        with qp.allocate(1, state=state, restored=state == "zero") as outer:
            if state == "zero":
                qp.H(outer[0])
            with qp.allocate(1, restored=True) as inner:
                qp.SWAP([outer[0], inner[0]])
                qp.RZ(theta, inner[0])
                qp.CNOT([0, inner[0]])
                qp.SWAP([1, inner[0]])
        return qp.expval(qp.X(1)), qp.expval(qp.Z(0) @ qp.Y(1)), qp.expval(qp.X(0) @ qp.X(1))

    compiled = _compile_relabel(circuit)
    phase = 0.43 + (pi / 4 if state == "magic-T" else 0)
    assert qp.math.allclose(compiled(0.43), [qp.math.cos(phase), qp.math.sin(phase), 1], atol=1e-10)
    assert "__catalyst__qis__SWAP" not in compiled.llvmir


@pytest.mark.parametrize("allocate", [False, True])
def test_dynamic_loop(backend, allocate):
    """Loop-carried mappings survive repeated swaps and optional temporary allocation."""

    @qp.qnode(qp.device(backend, wires=2))
    def circuit(n):
        qp.X(0)

        def body(_):
            if allocate:
                with qp.allocate(1) as aux:
                    qp.SWAP([0, aux[0]])
            else:
                qp.SWAP([0, 1])

        qp.for_loop(0, n, 1)(body)()
        return qp.expval(qp.Z(0))

    compiled = _compile_relabel(circuit)
    for n in (0, 1, 3, 4):
        occupied = n == 0 if allocate else n % 2 == 0
        assert qp.math.allclose(compiled(n), -1 if occupied else 1, atol=1e-10)
    assert "__catalyst__qis__SWAP" not in compiled.llvmir


def test_conditional_dynamic_wire_indices(backend):
    """Both the branch and selected wire indices can depend on runtime values."""

    @qp.qnode(qp.device(backend, wires=3))
    def circuit(flag, index):
        qp.X(0)
        qp.cond(flag, qp.SWAP)(wires=[index, (index + 1) % 3])
        return qp.probs(wires=[0, 1, 2])

    compiled = _compile_relabel(circuit)
    for index, occupied in ((0, 2), (1, 4), (2, 1)):
        for flag in (False, True):
            expected = [0] * 8
            expected[occupied if flag else 4] = 1
            assert qp.math.allclose(compiled(flag, index), expected, atol=1e-10)
    assert "__catalyst__qis__SWAP" not in compiled.llvmir


def test_measurement_reset_and_feed_forward(backend):
    """Measurement, reset, and classical feed-forward consume the remapped qubits."""

    @qp.qnode(qp.device(backend, wires=2))
    def circuit():
        qp.X(0)
        qp.SWAP([0, 1])
        measured = qp.measure(1, reset=True)
        qp.cond(measured, qp.X)(0)
        return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

    assert qp.math.allclose(_compile_relabel(circuit)(), [-1, 1], atol=1e-10)


def test_controlled_swap_is_not_relabeling(backend):
    """A quantum-controlled SWAP remains coherent when the control is superposed."""

    @qp.qnode(qp.device(backend, wires=3))
    def circuit():
        qp.H(0)
        qp.X(1)
        qp.ctrl(qp.SWAP, control=0)(wires=[1, 2])
        return qp.probs(wires=[0, 1, 2])

    expected = [0, 0, 0.5, 0, 0, 0.5, 0, 0]
    compiled = _compile_relabel(circuit)
    assert qp.math.allclose(compiled(), expected, atol=1e-10)


def test_state_return_rejected(backend):
    """A full-state return must not silently expose the physical qubit order."""

    @qp.qnode(qp.device(backend, wires=2))
    def circuit():
        qp.X(0)
        qp.SWAP([0, 1])
        return qp.state()

    with pytest.raises(CompileError, match=r"state\(\) is not supported with qubit relabelling"):
        _compile_relabel(circuit)()


@pytest.mark.parametrize("num_passes, use_qft", [(1, False), (2, False), (1, True)])
def test_pbc_pipeline_preserves_swaps(num_passes, use_qft):
    """Automatic preservation covers early passes and SWAPs introduced by decomposition."""

    @qp.qnode(qp.device("null.qubit", wires=2))
    def circuit():
        if use_qft:
            qp.QFT(wires=[0, 1])
        else:
            qp.X(0)
            qp.SWAP([0, 1])
        return qp.probs(wires=[0, 1])

    gate_set = {"Hadamard", "CNOT", "RZ", "PauliX", "GlobalPhase"}
    pipeline = qp.CompilePipeline(
        *(qp.decompose(gate_set=gate_set) for _ in range(num_passes)),
        qp.transforms.to_ppr,
        qp.transforms.ppr_to_ppm,
    )
    compiled = qjit(pipeline(circuit), capture=True)
    report = qp.analyze(compiled, level="all")()
    for name, resources in report.resources.items():
        if name.startswith("graph-decomposition"):
            operations = resources.quantum_operations
            assert operations.get("SWAP", 0) == 0
            # The QFT's controlled phase needs two CNOTs; its SWAP adds none.
            assert operations.get("CNOT", 0) == (2 if use_qft else 0)
    compiled()
    assert "__catalyst__qis__SWAP" not in compiled.llvmir


def test_ppm_transfer_between_algorithmic_and_allocated_qubits(backend):
    """A measurement-based state transfer can release the old algorithmic support."""

    @qp.qnode(qp.device(backend, wires=1))
    def circuit():
        qp.H(0)
        with qp.allocate(1, state="zero", restored=True) as aux:
            a = aux[0]
            m = qp.pauli_measure("XX", [0, a])
            n = qp.pauli_measure("Z", [0])
            qp.cond(m, qp.Z)(a)
            qp.cond(n, qp.X)(a)
            qp.cond(n, qp.X)(0)
            qp.SWAP([0, a])
        qp.H(0)
        return qp.expval(qp.Z(0))

    pipeline = qp.CompilePipeline(
        qp.decompose(
            gate_set={"Hadamard", "CNOT", "PauliX", "PauliZ", "PauliMeasure", "GlobalPhase"}
        ),
        qp.transforms.to_ppr,
        qp.transforms.ppr_to_ppm,
    )
    compiled = qjit(pipeline(circuit), capture=True)
    assert qp.math.allclose(compiled(), 1, atol=1e-10)
    assert "__catalyst__qis__SWAP" not in compiled.llvmir
