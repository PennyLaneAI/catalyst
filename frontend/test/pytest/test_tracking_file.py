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
"""Tests for tracking resources on any device through ``Device.tracking_file``."""

import json

import numpy as np
import pennylane2 as qp
import pytest

from catalyst import qjit


def _tracked_device(name, tracking_file, wires=2):
    dev = qp.device(name, wires=wires)
    dev.tracking_file = str(tracking_file)
    return dev


def _load(tracking_file):
    with open(tracking_file, encoding="utf-8") as f:
        return json.load(f)


def _device_lines(mlir):
    return [line for line in mlir.splitlines() if "quantum.device " in line]


class TestTrackingFile:
    """Test that a device's tracking file is passed to the runtime and written on execution."""

    def test_tracking_file_in_ir(self, tmp_path):
        """Test that the tracking file is added to the device initialization."""
        tracking_file = tmp_path / "resources.json"

        @qjit
        @qp.qnode(_tracked_device("null.qubit", tracking_file))
        def circuit():
            qp.Hadamard(0)
            return qp.expval(qp.Z(0))

        circuit()

        (device_line,) = _device_lines(circuit.mlir)
        assert f'"{tracking_file}"]' in device_line

    def test_no_tracking_file_in_ir(self):
        """Test that the device initialization has no tracking file by default."""

        @qjit
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            qp.Hadamard(0)
            return qp.expval(qp.Z(0))

        circuit()

        (device_line,) = _device_lines(circuit.mlir)
        assert ".json" not in device_line

    @pytest.mark.parametrize("device_name", ["null.qubit", "lightning.qubit"])
    def test_resources_written(self, tmp_path, device_name):
        """Test that executing writes the resources, including the depth, to the tracking file."""
        tracking_file = tmp_path / "resources.json"

        @qjit
        @qp.qnode(_tracked_device(device_name, tracking_file))
        def circuit(x):
            qp.RX(x, wires=0)
            qp.CNOT(wires=[0, 1])
            qp.Hadamard(wires=1)
            return qp.probs()

        circuit(0.5)

        resources = _load(tracking_file)
        assert resources["num_wires"] == 2
        assert resources["gate_types"] == {"RX": 1, "CNOT": 1, "Hadamard": 1}
        assert resources["measurements"] == {"probs(all wires)": 1}
        assert resources["depth"] == 3

    def test_results_unchanged(self, tmp_path):
        """Test that tracking returns the same results as executing without tracking."""

        def circuit(x):
            qp.RX(x, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.probs()

        tracked = qjit(qp.qnode(_tracked_device("lightning.qubit", tmp_path / "r.json"))(circuit))
        untracked = qjit(qp.qnode(qp.device("lightning.qubit", wires=2))(circuit))

        expected = [np.cos(0.25) ** 2, 0, 0, np.sin(0.25) ** 2]
        assert np.allclose(tracked(0.5), expected)
        assert np.allclose(tracked(0.5), untracked(0.5))

    def test_each_call_replaces_the_file(self, tmp_path):
        """Test that each call of the qjit'd function writes only its own resources."""
        tracking_file = tmp_path / "resources.json"

        @qjit(autograph=True)
        @qp.qnode(_tracked_device("null.qubit", tracking_file))
        def circuit(n: int):
            for _ in range(n):
                qp.Hadamard(0)
            return qp.expval(qp.Z(0))

        circuit(2)
        assert _load(tracking_file)["gate_types"] == {"Hadamard": 2}

        circuit(3)
        assert _load(tracking_file)["gate_types"] == {"Hadamard": 3}

    def test_qnodes_sharing_a_device(self, tmp_path):
        """Test that QNodes sharing a tracked device in one qjit'd function are tracked together."""
        tracking_file = tmp_path / "resources.json"
        dev = _tracked_device("lightning.qubit", tracking_file)

        @qp.qnode(dev)
        def first(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.Z(0))

        @qp.qnode(dev)
        def second(x):
            qp.RY(x, wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.Z(1))

        @qjit
        def workflow(x):
            return first(x) + second(x)

        workflow(0.3)

        resources = _load(tracking_file)
        assert resources["gate_types"] == {"RX": 1, "RY": 1, "CNOT": 1}
        assert resources["measurements"] == {"expval(PauliZ)": 2}
