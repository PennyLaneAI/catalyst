# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Integration tests for quantum subroutine"""

from functools import partial

import jax
import numpy as np
import pennylane2 as qp
import pytest
from pennylane2.capture import subroutine

pytestmark = pytest.mark.usefixtures("disable_capture")


class TestSubroutineHOP:
    """Integration tests for qp.capture.subroutine"""

    def test_classical_subroutine(self):
        """Dummy test"""

        @subroutine
        def identity(x):
            return x

        @qp.qjit(capture=True, collect_decomp_rules=False)
        def subroutine_test():
            return identity(1)

        assert subroutine_test() == 1

    def test_quantum_subroutine(self):
        """Test quantum subroutine"""

        @subroutine
        def Hadamard0(wire):
            qp.Hadamard(wire)

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def subroutine_test(c: int):
            Hadamard0(c)
            return qp.state()

        expected = jax.numpy.array([0.70710678 + 0.0j, 0.70710678 + 0.0j])
        assert np.allclose(subroutine_test(0), expected)

    def test_quantum_subroutine_self_inverses(self):
        """Test quantum subroutine multiple calls"""

        @subroutine
        def Hadamard0(wire):
            qp.Hadamard(wire)

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def subroutine_test(c: int):
            Hadamard0(c)
            Hadamard0(c)
            return qp.state()

        assert np.allclose(
            subroutine_test(0), jax.numpy.array([complex(1.0, 0), complex(0.0, 0.0)], dtype=complex)
        )

    def test_quantum_subroutine_different_constants(self):
        """Test quantum subroutines with different constants"""

        A = jax.numpy.array([0.1, 0.2])
        B = jax.numpy.array([1.1, 1.2])

        @subroutine
        def RotA(wire):
            qp.RX(A[0], wire)
            qp.RY(A[1], wire)

        @subroutine
        def RotB(wire):
            qp.RX(B[0], wire)
            qp.RY(B[1], wire)

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def subroutine_test():
            RotA(0)
            RotB(1)
            return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))

        expected = jax.numpy.array([np.cos(0.1) * np.cos(0.2), np.cos(1.1) * np.cos(1.2)])
        assert np.allclose(subroutine_test(), expected)

    def test_quantum_subroutine_error_message(self):
        """Test error message for quantum operations outside of qnode."""

        @subroutine
        def Hadamard0():
            qp.Hadamard(wires=[0])

        msg = "inside subroutine"

        @qp.qjit(autograph=False, capture=True, collect_decomp_rules=False)
        def subroutine_test():
            Hadamard0()

        with pytest.raises(NotImplementedError, match=msg):
            subroutine_test()

    def test_quantum_subroutine_conditional(self):
        """Test quantum subroutine control flow"""

        @subroutine
        def Hadamard0(wire):
            def true_path():
                qp.Hadamard(wires=[0])

            def false_path(): ...

            qp.cond(wire != 0, true_path, false_path)()

        @qp.qjit(autograph=False, capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def subroutine_test(c: int):
            Hadamard0(c)
            return qp.state()

        assert np.allclose(subroutine_test(0), jax.numpy.array([1.0, 0.0], dtype=complex))
        assert np.allclose(
            subroutine_test(1), jax.numpy.array([0.70710678 + 0.0j, 0.70710678 + 0.0j])
        )

    @pytest.mark.parametrize("depth", [1, 12])
    def test_quantum_subroutine_nested_mid_circuit_measurement(self, depth):
        """Test a mid-circuit measurement nested deeply inside subroutines.

        Every subroutine becomes its own function, so the measurement sits at the bottom of a call
        chain of length ``depth``. Chains of 10 and more used to make the
        annotate-invalid-gradient-functions pass fail to converge.
        """

        def measure_one(wire):
            qp.X(wire)
            return qp.measure(wire)

        def wrap(inner):
            @subroutine
            def level(wire):
                return inner(wire)

            return level

        nested = measure_one
        for _ in range(depth):
            nested = wrap(nested)

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def subroutine_test(wire: int):
            nested(wire)
            return qp.expval(qp.Z(wire))

        assert np.allclose(subroutine_test(0), -1.0)


class TestSubroutineClass:
    """integration tests for qp.templates.Subroutine"""

    def test_basic_subroutine(self):
        """Test the execution of a simple subroutine."""

        @qp.templates.Subroutine
        def f(x, wires):
            qp.RX(x, wires)

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=3))
        def c(x):
            f(x, 0)
            f(2 * x, 1)
            f(x + 1, 2)
            return [qp.expval(qp.Z(i)) for i in range(3)]

        r1, r2, r3 = c(0.5)
        assert qp.math.allclose(r1, np.cos(0.5))
        assert qp.math.allclose(r2, np.cos(1))
        assert qp.math.allclose(r3, np.cos(1.5))

    def test_subroutine_with_metadata(self):
        """Test that catalyst can handle a subroutine with metadata."""

        @partial(qp.templates.Subroutine, static_argnames="kind")
        def f(wires, kind):
            if kind == "X":
                qp.X(wires)
            else:
                qp.Z(wires)

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=3))
        def c():
            f(0, "X")
            f(1, "X")
            f(2, "Z")
            return [qp.expval(qp.Z(i)) for i in range(3)]

        r1, r2, r3 = c()
        assert qp.math.allclose(r1, -1)
        assert qp.math.allclose(r2, -1)
        assert qp.math.allclose(r3, 1)

    def test_different_wire_name(self):
        """Test that the input for wires can be named something different."""

        @partial(qp.templates.Subroutine, wire_argnames="register")
        def f(register):
            @qp.for_loop(register.shape[0])
            def l(i):
                qp.X(register[i])

            l()

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("lightning.qubit", wires=4))
        def c():
            f(register=(0, 1, 3))
            return [qp.expval(qp.Z(i)) for i in range(4)]

        r0, r1, r2, r3 = c()
        assert qp.math.allclose(r0, -1)
        assert qp.math.allclose(r1, -1)
        assert qp.math.allclose(r2, 1)
        assert qp.math.allclose(r3, -1)
