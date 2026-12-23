# Copyright 2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test quantum control decomposition in Catalyst."""

# pylint: disable=too-many-public-methods
# pylint: disable=protected-access
# pylint: disable=pointless-statement
# pylint: disable=expression-not-assigned
# pylint: disable=too-many-arguments
# pylint: disable=too-many-lines

from typing import Callable

import jax.numpy as jnp
import numpy as np
import pennylane2 as qp
import pytest
from numpy.testing import assert_allclose


def verify_catalyst_ctrl_against_pennylane(quantum_func: Callable, device, *args):
    """
    A helper function for verifying compiled quantum control against the behaviour of
    PennyLane's quantum control function.
    """

    @qp.qjit
    @qp.qnode(device)
    def catalyst_workflow(*args):
        return quantum_func(*args)

    @qp.qnode(device)
    def pennylane_workflow(*args):
        return quantum_func(*args)

    compare = pennylane_workflow(*args)
    assert_allclose(catalyst_workflow(*args), compare, atol=1e-7)


class TestControlled:
    """Integration tests for Catalyst ctrl functionality."""

    def test_qctrl_op_object(self, backend):
        """Test the quantum control application to an operation object"""

        def circuit(theta, w, cw):
            qp.ctrl(qp.RX(theta, wires=[w]), control=[cw], control_values=[False])
            qp.ctrl(qp.RX, control=[cw], control_values=[False])(theta, wires=[w])
            return qp.state()

        verify_catalyst_ctrl_against_pennylane(circuit, qp.device(backend, wires=3), 0.1, 0, 1)

    def test_qctrl_op_class(self, backend):
        """Test the quantum control application to a single operation class"""

        def circuit(theta, w, cw):
            qp.ctrl(qp.RX, control=[w], control_values=[True])(theta, wires=[cw])
            return qp.state()

        verify_catalyst_ctrl_against_pennylane(circuit, qp.device(backend, wires=3), 0.1, 0, 1)

    def test_qctrl_adjoint_func_simple(self, backend):
        """Test the quantum control distribution over the group of operations"""

        def circuit(arg):
            def _func(theta):
                qp.RX(theta, wires=[0])
                qp.RZ(theta, wires=2)

            qp.ctrl(qp.adjoint(_func), control=[1], control_values=[True])(arg)
            return qp.state()

        verify_catalyst_ctrl_against_pennylane(
            circuit,
            qp.device(backend, wires=3),
            0.1,
        )

    def test_adjoint_qctrl_func_simple(self, backend):
        """Test the quantum control distribution over the group of operations"""
        if backend == "lightning.kokkos":
            pytest.xfail(
                "Waiting for a Lightning nightly release with Operator2 adjoint parameters fix"
            )

        def circuit(arg):
            def _func(theta):
                qp.RX(theta, wires=[0])
                qp.RZ(theta, wires=2)

            qp.adjoint(qp.ctrl(_func, control=[1], control_values=[True]))(arg)
            return qp.state()

        verify_catalyst_ctrl_against_pennylane(
            circuit,
            qp.device(backend, wires=3),
            0.1,
        )

    def test_qctrl_adjoint_hybrid(self, backend):
        """Test the quantum control distribution over the group of operations"""

        def circuit(theta, w2, cw):
            def _func():
                @qp.while_loop(lambda s: s < w2)
                def _while_loop(s):
                    qp.RY(theta, wires=s)
                    return s + 1

                _while_loop(0)  # pylint: disable=no-value-for-parameter

            qp.ctrl(qp.adjoint(_func), control=[cw], control_values=[True])()
            return qp.state()

        verify_catalyst_ctrl_against_pennylane(
            circuit,
            qp.device(backend, wires=3),
            0.1,
            2,
            2,
        )

    def test_qctrl_func_simple(self, backend):
        """Test the quantum control distribution over the group of operations"""

        def circuit(arg):
            def _func(theta):
                qp.RX(theta, wires=[0])
                qp.RZ(theta, wires=2)

            qp.ctrl(_func, control=[1], control_values=[True])(arg)
            return qp.state()

        verify_catalyst_ctrl_against_pennylane(circuit, qp.device(backend, wires=3), 0.1)

    def test_qctrl_func_hybrid(self, backend):
        """Test the quantum control distribution over the Catalyst hybrid operation"""

        def circuit(theta, w1, w2, cw):
            def _func():
                qp.RX(theta, wires=[w1])

                s = 0

                @qp.while_loop(lambda s: s < w2)
                def _while_loop(s):
                    qp.RY(theta, wires=s)
                    return s + 1

                s = _while_loop(s)  # pylint: disable=no-value-for-parameter

                @qp.for_loop(0, w2, 1)
                def _for_loop(i, s):
                    qp.RY(theta, wires=i)
                    return s + 1

                s = _for_loop(s)  # pylint: disable=no-value-for-parameter

                @qp.cond(True)
                def _branch():
                    qp.RZ(theta, wires=w2 - 1)
                    return 1

                @_branch.otherwise
                def _branch():
                    qp.RZ(theta, wires=w2 - 1)
                    return 0

                x = _branch()

                qp.RZ((s + x) * theta, wires=w1)

            qp.ctrl(_func, control=[cw], control_values=[True])()
            return qp.state()

        verify_catalyst_ctrl_against_pennylane(
            circuit,
            qp.device(backend, wires=3),
            0.1,
            0,
            2,
            2,
        )

    def test_qctrl_func_nested(self, backend):
        """Test the quantum control distribution over the nested control operations"""

        def circuit(theta, w1, w2, cw1, cw2):
            def _func1():
                qp.RX(theta, wires=[w1])

                def _func2():
                    qp.RY(theta, wires=[w2])

                qp.ctrl(_func2, control=[cw2], control_values=[True])()

                qp.RZ(theta, wires=w1)

            qp.ctrl(_func1, control=[cw1], control_values=[True])()
            return qp.state()

        verify_catalyst_ctrl_against_pennylane(
            circuit,
            qp.device(backend, wires=4),
            0.1,
            0,
            1,
            2,
            3,
        )

    def test_qctrl_func_work_wires(self, backend):
        """Test the quantum control distribution over the nested control operations"""

        def circuit(theta):
            def _func1():
                qp.RX(theta, wires=[0])

                def _func2():
                    qp.RY(theta, wires=[0])

                qp.ctrl(_func2, control=[3], work_wires=[4])()

                qp.RZ(theta, wires=[0])

            qp.ctrl(_func1, control=[1], work_wires=[2])()
            return qp.state()

        verify_catalyst_ctrl_against_pennylane(circuit, qp.device(backend, wires=5), 0.1)

    def test_qctrl_valid_input_types(self, backend):
        """Test the quantum control input types"""

        def circuit(theta, w, cw):
            qp.ctrl(qp.RX(theta, wires=[w]), control=[cw])
            qp.ctrl(qp.RX(theta, wires=[w]), control=cw)
            qp.ctrl(qp.RX(theta, wires=[w]), control=[cw], control_values=[True])
            qp.ctrl(qp.RX(theta, wires=[w]), control=[cw], control_values=True)
            qp.ctrl(qp.RX(theta, wires=[w]), control=[cw], control_values=0)
            # FIXME: fails if work_wires is not None and other values are tracers
            # qp.ctrl(qp.RX(theta, wires=[0]), control=[1], work_wires=[2])
            return qp.state()

        verify_catalyst_ctrl_against_pennylane(circuit, qp.device(backend, wires=3), 0.1, 0, 1)

    def test_native_controlled_custom(self):
        """Test native control of a custom operation."""
        dev = qp.device("lightning.qubit", wires=4)

        @qp.qnode(dev)
        def native_controlled():
            qp.ctrl(qp.PauliZ(wires=[0]), control=[1, 2, 3])
            return qp.state()

        compiled = qp.qjit(native_controlled)
        assert all(sign in compiled.mlir for sign in ["ctrls", "ctrlvals"])
        result = compiled()
        expected = native_controlled()
        assert_allclose(result, expected, atol=1e-5, rtol=1e-5)

    def test_native_controlled_unitary(self):
        """Test native control of a custom operation."""
        dev = qp.device("lightning.qubit", wires=4)

        @qp.qnode(dev)
        def native_controlled():
            qp.ctrl(
                qp.QubitUnitary(
                    jnp.array(
                        [
                            [0.70710678 + 0.0j, 0.70710678 + 0.0j],
                            [0.70710678 + 0.0j, -0.70710678 + 0.0j],
                        ],
                        dtype=jnp.complex128,
                    ),
                    wires=[0],
                ),
                control=[1, 2, 3],
            )
            return qp.state()

        compiled = qp.qjit(native_controlled)
        result = compiled()
        expected = native_controlled()
        assert_allclose(result, expected, atol=1e-5, rtol=1e-5)
