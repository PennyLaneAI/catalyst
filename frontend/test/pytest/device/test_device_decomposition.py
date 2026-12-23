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

"""Unit test module for catalyst/device/decomposition.py"""

import pennylane2 as qp
import pytest
from pennylane2.devices.capabilities import DeviceCapabilities, OperatorProperties

from catalyst.device.decomposition import catalyst_decomposer


class TestGateAliases:
    """Test the decomposition of gates wich are in fact supported via aliased or equivalent
    op definitions."""

    special_control_ops = (
        qp.CNOT(wires=[0, 1]),
        qp.Toffoli(wires=[0, 1, 2]),
        qp.MultiControlledX(wires=[1, 2, 0], control_values=[True, False]),
        qp.CZ(wires=[0, 1]),
        qp.CCZ(wires=[0, 1, 2]),
        qp.CY(wires=[0, 1]),
        qp.CSWAP(wires=[0, 1, 2]),
        qp.CH(wires=[0, 1]),
        qp.CRX(0.1, wires=[0, 1]),
        qp.CRY(0.1, wires=[0, 1]),
        qp.CRZ(0.1, wires=[0, 1]),
        qp.CRot(0.1, 0.2, 0.3, wires=[0, 1]),
        qp.ControlledPhaseShift(0.1, wires=[0, 1]),
        qp.ControlledQubitUnitary([[1, 0], [0, 1j]], wires=[1, 0]),
    )
    control_base_ops = (
        qp.PauliX,
        qp.PauliX,
        qp.PauliX,
        qp.PauliZ,
        qp.PauliZ,
        qp.PauliY,
        qp.SWAP,
        qp.Hadamard,
        qp.RX,
        qp.RY,
        qp.RZ,
        qp.Rot,
        qp.PhaseShift,
        qp.QubitUnitary,
    )
    assert len(special_control_ops) == len(control_base_ops)

    @pytest.mark.parametrize("gate, base", zip(special_control_ops, control_base_ops))
    def test_control_aliases(self, gate, base):
        """Test the decomposition of specialized control operations."""

        capabilities = DeviceCapabilities(
            operations={base.__name__: OperatorProperties(controllable=True)}
        )
        decomp = catalyst_decomposer(gate, capabilities)

        assert len(decomp) == 1
        expected_type = (
            qp.ops.ControlledOp2 if isinstance(gate, qp.ops.Controlled2) else qp.ops.ControlledOp
        )
        assert type(decomp[0]) is expected_type
        assert type(decomp[0].base) is base


if __name__ == "__main__":
    pytest.main(["-x", __file__])
