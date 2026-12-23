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
"""Integration tests for PennyLane adjoint with Catalyst."""

from functools import partial

import jax.numpy as jnp
import numpy as np
import pennylane2 as qp
import pytest
from numpy.testing import assert_allclose
from pennylane2 import adjoint, cond, for_loop, while_loop

from catalyst import qjit

# pylint: disable=too-many-lines,missing-class-docstring,missing-function-docstring,too-many-public-methods


class TestCatalyst:
    """Integration tests for Catalyst adjoint functionality."""

    def verify_catalyst_adjoint_against_pennylane(self, quantum_func, device, *args):
        """
        A helper function for verifying compiled adjoint against the behaviour of
        PennyLane's adjoint function. This is specialized to verifying the behaviour of a single
        function that has its adjoint computed.
        """

        @qjit
        @qp.qnode(device)
        def catalyst_workflow(*args):
            adjoint(quantum_func)(*args)
            return qp.state()

        @qp.qnode(device)
        def pennylane_workflow(*args):
            qp.adjoint(quantum_func)(*args)
            return qp.state()

        pl_res = pennylane_workflow(*args)
        assert_allclose(catalyst_workflow(*args), pl_res)

    def test_adjoint_func(self, backend):
        """Ensures that qp.adjoint accepts simple Python functions as argument. Makes sure
        that simple quantum gates are adjointed correctly."""

        def func():
            qp.PauliX(wires=0)
            qp.PauliY(wires=0)
            qp.PauliZ(wires=1)

        device = qp.device(backend, wires=2)

        @qjit
        @qp.qnode(device)
        def C_workflow():
            qp.PauliX(wires=0)
            adjoint(func)()
            qp.PauliY(wires=0)
            return qp.state()

        @qp.qnode(device)
        def PL_workflow():
            qp.PauliX(wires=0)
            qp.adjoint(func)()
            qp.PauliY(wires=0)
            return qp.state()

        actual = C_workflow()
        desired = PL_workflow()
        assert_allclose(actual, desired)

    @pytest.mark.parametrize("theta, val", [(jnp.pi, 0), (-100.0, 1)])
    def test_adjoint_op(self, theta, val, backend):
        """Ensures that qp.adjoint accepts single PennyLane operators classes as argument."""
        if backend == "lightning.kokkos":
            pytest.xfail(
                "Waiting for a Lightning nightly release with Operator2 adjoint parameters fix"
            )

        device = qp.device(backend, wires=2)

        @qjit
        @qp.qnode(device)
        def C_workflow(theta, val):
            adjoint(qp.RY)(jnp.pi, val)
            adjoint(qp.RZ)(theta, val)
            return qp.state()

        @qp.qnode(device)
        def PL_workflow(theta, val):
            qp.adjoint(qp.RY)(jnp.pi, val)
            qp.adjoint(qp.RZ)(theta, val)
            return qp.state()

        actual = C_workflow(theta, val)
        desired = PL_workflow(theta, val)
        assert_allclose(actual, desired)

    @pytest.mark.parametrize("theta, val", [(np.pi, 0), (-100.0, 2)])
    def test_adjoint_bound_op(self, theta, val, backend):
        """Ensures that qp.adjoint accepts single PennyLane operators objects as argument."""
        if backend == "lightning.kokkos":
            pytest.xfail(
                "Waiting for a Lightning nightly release with Operator2 adjoint parameters fix"
            )

        device = qp.device(backend, wires=3)

        @qjit
        @qp.qnode(device)
        def C_workflow(theta, val):
            adjoint(qp.RX(jnp.pi, val))
            adjoint(qp.PauliY(val))
            adjoint(qp.RZ(theta, wires=val))
            return qp.state()

        @qp.qnode(device)
        def PL_workflow(theta, val):
            qp.adjoint(qp.RX(jnp.pi, val))
            qp.adjoint(qp.PauliY(val))
            qp.adjoint(qp.RZ(theta, wires=val))
            return qp.state()

        actual = C_workflow(theta, val)
        desired = PL_workflow(theta, val)
        assert_allclose(actual, desired, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("w, p", [(0, 0.5), (0, -100.0), (1, 123.22)])
    def test_adjoint_param_fun(self, w, p, backend):
        """Ensures that qp.adjoint accepts parameterized Python functions as arguments."""
        if backend == "lightning.kokkos":
            pytest.xfail(
                "Waiting for a Lightning nightly release with Operator2 adjoint parameters fix"
            )

        def func(w, theta1, theta2, theta3=1):
            qp.RX(theta1 * np.pi / 2, wires=w)
            qp.RY(theta2 / 2, wires=w)
            qp.RZ(theta3, wires=1)

        device = qp.device(backend, wires=2)

        @qjit
        @qp.qnode(device)
        def C_workflow(w, theta):
            qp.PauliX(wires=0)
            adjoint(func)(w, theta, theta)
            qp.PauliY(wires=0)
            return qp.state()

        @qp.qnode(device)
        def PL_workflow(w, theta):
            qp.PauliX(wires=0)
            qp.adjoint(func)(w, theta, theta)
            qp.PauliY(wires=0)
            return qp.state()

        actual = C_workflow(w, p)
        desired = PL_workflow(w, p)
        assert_allclose(actual, desired)

    def test_adjoint_nested_fun(self, backend):
        """Ensures that qp.adjoint allows arbitrary nesting."""

        def func(A, I):
            qp.RX(I, wires=1)
            qp.RY(I, wires=1)
            if I < 5:
                I = I + 1
                A(partial(func, A=A, I=I))()

        @qjit
        @qp.qnode(qp.device(backend, wires=2))
        def C_workflow():
            qp.RX(np.pi / 2, wires=0)
            adjoint(partial(func, A=adjoint, I=0))()
            qp.RZ(np.pi / 2, wires=0)
            return qp.state()

        @qp.qnode(qp.device("default.qubit", wires=2))
        def PL_workflow():
            qp.RX(np.pi / 2, wires=0)
            qp.adjoint(partial(func, A=qp.adjoint, I=0))()
            qp.RZ(np.pi / 2, wires=0)
            return qp.state()

        assert_allclose(C_workflow(), PL_workflow())

    def test_adjoint_qubitunitary(self, backend):
        """Ensures that qp.adjoint supports QubitUnitary oprtations."""

        def func():
            qp.QubitUnitary(
                jnp.array(
                    [
                        [0.99500417 - 0.09983342j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                        [0.0 + 0.0j, 0.99500417 + 0.09983342j, 0.0 + 0.0j, 0.0 + 0.0j],
                        [0.0 + 0.0j, 0.0 + 0.0j, 0.99500417 + 0.09983342j, 0.0 + 0.0j],
                        [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.99500417 - 0.09983342j],
                    ]
                ),
                wires=[0, 1],
            )

        self.verify_catalyst_adjoint_against_pennylane(func, qp.device(backend, wires=2))

    def test_adjoint_qubitunitary_dynamic_variable_loop(self, backend):
        """Ensures that qp.adjoint supports QubitUnitary oprtations."""

        def func(gate):
            @for_loop(0, 4, 1)
            def loop_body(_i, s):
                # Nonsensical, but good enough
                gate_modified = gate + s
                qp.QubitUnitary(gate_modified, wires=[0, 1])
                return s + 1

            loop_body(1)  # pylint: disable=no-value-for-parameter

        _input = jnp.array(
            [
                [0.99500417 - 0.09983342j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
                [0.0 + 0.0j, 0.99500417 + 0.09983342j, 0.0 + 0.0j, 0.0 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.99500417 + 0.09983342j, 0.0 + 0.0j],
                [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.99500417 - 0.09983342j],
            ]
        )

        self.verify_catalyst_adjoint_against_pennylane(func, qp.device(backend, wires=2), _input)

    def test_adjoint_multirz(self, backend):
        """Ensures that qp.adjoint supports MultiRZ operations."""
        if backend == "lightning.kokkos":
            pytest.xfail(
                "Waiting for a Lightning nightly release with Operator2 adjoint parameters fix"
            )

        def func():
            qp.PauliX(0)
            qp.MultiRZ(theta=np.pi / 2, wires=[0, 1])

        self.verify_catalyst_adjoint_against_pennylane(func, qp.device(backend, wires=2))

    def test_adjoint_pcphase(self, backend):
        """Ensures that qp.adjoint supports PCPhase operations."""
        if backend == "lightning.qubit":
            pytest.xfail(
                reason="Waiting for https://github.com/PennyLaneAI/pennylane-lightning/pull/1420"
            )

        def func():
            qp.PauliX(0)
            qp.PCPhase(np.pi / 2, dim=0, wires=[0, 1])

        self.verify_catalyst_adjoint_against_pennylane(func, qp.device(backend, wires=2))

    def test_adjoint_classical_loop(self, backend):
        """Checks that qp.adjoint supports purely-classical Control-flows."""

        def func(w=0):
            @for_loop(0, 2, 1)
            def loop(_i, s):
                return s + 1

            qp.PauliX(wires=loop(w))  # pylint: disable=no-value-for-parameter
            qp.RX(np.pi / 2, wires=w)

        self.verify_catalyst_adjoint_against_pennylane(func, qp.device(backend, wires=3), 0)

    @pytest.mark.parametrize("pred", [True, False])
    def test_adjoint_cond(self, backend, pred):
        """Tests that the correct gates are applied in reverse in a conditional branch"""

        def func(pred, theta):
            @cond(pred)
            def cond_fn():
                qp.RX(theta, wires=0)

            cond_fn()

        dev = qp.device(backend, wires=1)
        self.verify_catalyst_adjoint_against_pennylane(func, dev, pred, jnp.pi)

    def test_adjoint_while_loop(self, backend):
        """
        Tests that the correct gates are applied in reverse in a while loop with a statically
        unknown number of iterations.
        """
        if backend == "lightning.kokkos":
            pytest.xfail(
                "Waiting for a Lightning nightly release with Operator2 adjoint parameters fix"
            )

        def func(limit):
            qp.PauliY(wires=0)

            @while_loop(lambda carried: carried < limit)
            def loop_body(carried):
                qp.RX(carried, wires=0)
                return carried * 2

            final = loop_body(1)  # pylint: disable=no-value-for-parameter
            qp.RZ(final, wires=0)

        dev = qp.device(backend, wires=1)
        self.verify_catalyst_adjoint_against_pennylane(func, dev, 10)

    # Fail if capture falls back to Python unrolling, which would make the control values
    # constant and let the test pass without exercising dynamic control-value caching. This
    # should never happen in practice, but adding this just ensures the validity of the test.
    @pytest.mark.filterwarnings("error:Structured capture")
    def test_adjoint_dynamic_control_values(self):
        """Test that loop-local control values stay paired with their angles when reversing
        the loop.
        """

        @qjit
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit(theta):
            @for_loop(2)
            def body(i):
                qp.ctrl(qp.RX, control=0, control_values=[i == 1])((i + 1) * theta, wires=1)

            qp.adjoint(body)()
            return qp.expval(qp.Y(1))

        # The control remains |0>, so only i=0 contributes RX(theta). Its
        # adjoint gives cos(theta/2)|0> + i sin(theta/2)|1> on wire 1, hence
        # <Y(1)> = 2 cos(theta/2) sin(theta/2) = sin(theta)
        theta = 0.3
        assert_allclose(circuit(theta), np.sin(theta), atol=1e-12)

    def test_adjoint_for_loop(self, backend):
        """Tests the correct application of gates (with dynamic wires)"""

        def func(ub):
            @for_loop(0, ub, 1)
            def loop_body(i):
                qp.CNOT(wires=(i, i + 1))

            loop_body()  # pylint: disable=no-value-for-parameter

        dev = qp.device(backend, wires=5)
        self.verify_catalyst_adjoint_against_pennylane(func, dev, 4)

    def test_adjoint_while_nested(self, backend):
        """Tests the correct handling of nested while loops."""
        if backend == "lightning.kokkos":
            pytest.xfail(
                "Waiting for a Lightning nightly release with Operator2 adjoint parameters fix"
            )

        def func(limit, inner_iters):
            @while_loop(lambda carried: carried < limit)
            def loop_outer(carried):
                qp.RX(carried, wires=0)

                @while_loop(lambda counter: counter < inner_iters[carried])
                def loop_inner(counter):
                    @cond(counter > 3)
                    def cond_fn():
                        qp.RY(counter, wires=0)

                    @cond_fn.otherwise
                    def cond_otherwise():
                        qp.RZ(counter / jnp.pi, wires=0)

                    cond_fn()
                    return counter + 1

                loop_inner(0)  # pylint: disable=no-value-for-parameter
                return carried + 2

            final = loop_outer(1)  # pylint: disable=no-value-for-parameter
            qp.MultiRZ(final / 30, wires=(0, 1))

        dev = qp.device(backend, wires=2)
        self.verify_catalyst_adjoint_against_pennylane(
            func,
            dev,
            10,
            jnp.array([2, 4, 3, 5, 1, 7, 4, 6, 9, 10]),
        )

    def test_adjoint_nested_with_control_flow(self, backend):
        """
        Tests that nested adjoint ops produce correct results in the presence of nested control
        flow.
        """

        def c_quantum_func(theta):
            @for_loop(0, 4, 1)
            def loop_outer(_):
                qp.PauliX(wires=0)

                def inner_func():
                    @for_loop(0, 4, 1)
                    def loop_inner(_):
                        qp.RX(theta, wires=0)

                    loop_inner()  # pylint: disable=no-value-for-parameter

                adjoint(inner_func)()

            loop_outer()  # pylint: disable=no-value-for-parameter

        def pl_quantum_func(theta):
            @for_loop(0, 4, 1)
            def loop_outer(_):
                qp.PauliX(wires=0)

                def inner_func():
                    @for_loop(0, 4, 1)
                    def loop_inner(_):
                        qp.RX(theta, wires=0)

                    loop_inner()  # pylint: disable=no-value-for-parameter

                qp.adjoint(inner_func)()

            loop_outer()  # pylint: disable=no-value-for-parameter

        dev = qp.device(backend, wires=1)

        @qjit
        @qp.qnode(dev)
        def catalyst_workflow(*args):
            adjoint(c_quantum_func)(*args)
            return qp.state()

        @qp.qnode(dev)
        def pennylane_workflow(*args):
            qp.adjoint(pl_quantum_func)(*args)
            return qp.state()

        assert_allclose(catalyst_workflow(jnp.pi), pennylane_workflow(jnp.pi))

    def test_adjoint_for_nested(self, backend):
        """
        Tests the adjoint op with nested and interspersed for/while loops that produce classical
        values in addition to quantum ones
        """
        if backend == "lightning.kokkos":
            pytest.xfail(
                "Waiting for a Lightning nightly release with Operator2 adjoint parameters fix"
            )

        def func(theta):
            @for_loop(0, 6, 1)
            def loop_outer(iv):
                qp.RX(theta / 2, wires=0)

                @for_loop(0, iv, 2)
                def loop_inner(jv, ub):
                    qp.RY(theta, wires=0)
                    return ub + jv

                ub = loop_inner(1)  # pylint: disable=no-value-for-parameter

                qp.RX(theta / ub, wires=0)

                @while_loop(lambda counter: counter < ub)
                def while_loop_inner(counter):
                    qp.RZ(ub / 5, wires=0)
                    return counter + 1

                final = while_loop_inner(0)  # pylint: disable=no-value-for-parameter

                qp.RX(theta / final, wires=0)

            loop_outer()  # pylint: disable=no-value-for-parameter

        dev = qp.device(backend, wires=1)
        self.verify_catalyst_adjoint_against_pennylane(func, dev, jnp.pi)

    def test_adjoint_ctrl_ctrl_subroutine(self, backend):
        """https://github.com/PennyLaneAI/catalyst/issues/589"""

        def subsubroutine():
            qp.ctrl(qp.PhaseShift, control=2)(0.1, wires=3)

        def subroutine():
            subsubroutine()
            qp.adjoint(qp.ctrl(subsubroutine, control=0))()

        dev = qp.device(backend, wires=4)

        @qp.set_shots(shots=500)
        @qp.qnode(dev)
        def circuit():
            qp.adjoint(subroutine)()
            return qp.probs(wires=dev.wires)

        expected = circuit()
        observed = qjit(circuit)()
        assert_allclose(expected, observed)

    def test_adjoint_subroutine_with_classical_args(self, backend):
        """Test an adjoint on a subroutine, with classical arguments"""

        @qp.templates.Subroutine
        def f(x, wires):
            qp.IsingXX(x, wires)

        dev = qp.device(backend, wires=4)

        @qp.qnode(dev)
        def circuit():
            qp.adjoint(f)(0.5, (0, 1))
            return qp.probs(wires=0)

        expected = circuit()
        observed = qjit(circuit)()
        assert_allclose(expected, observed)

    def test_adjoint_outside_qjit(self, backend):
        """Test that an adjoint operator can be used from outside qjit & qnode."""

        adj_op = adjoint(qp.RY(np.pi / 2, wires=0))

        @qjit
        @qp.qnode(qp.device(backend, wires=1))
        def circuit():
            qp.Hadamard(0)
            qp.apply(adj_op)
            return qp.probs()

        assert_allclose(circuit(), [1.0, 0.0], atol=1e-7)


class TestMidCircuitMeasurementAfterAdjoint:
    def test_issue_1055(self, backend):
        """See https://github.com/PennyLaneAI/catalyst/issues/1055"""

        def subroutine():
            qp.Hadamard(wires=1)

        @qjit
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit():
            # Comment/uncomment to toggle bug
            adjoint(subroutine)()

            qp.measure(0)

            # This call is just to show that it works after the measurement
            adjoint(subroutine)()

            return qp.probs(wires=0)

        assert_allclose(circuit(), [1.0, 0.0])
