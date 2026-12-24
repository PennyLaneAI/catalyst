# Copyright 2022-2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test built-in differentiation support in Catalyst."""

from functools import partial

import jax
import numpy as np
import pennylane2 as qp
import pytest
from jax import numpy as jnp
from jax.tree_util import tree_all, tree_flatten, tree_map, tree_structure
from pennylane2 import for_loop, qjit

import catalyst
from catalyst import CompileError, pure_callback, vmap
from catalyst.device.op_support import (
    _are_param_frequencies_same_as_catalyst,
    _has_grad_recipe,
    _has_parameter_frequencies,
    _is_grad_recipe_same_as_catalyst,
    _paramshift_op_checker,
)
from catalyst.jax_tracer import HybridOp

LegacyOperator = getattr(qp.operation, "LegacyOperator", None) or qp.operation.Operator


@pytest.mark.parametrize("name", ["grad", "jacobian", "value_and_grad", "jvp", "vjp"])
def test_catalyst_derivative_removed(name):
    """Catalyst no longer exports its own derivative APIs."""
    assert name not in catalyst.__all__
    assert not hasattr(catalyst, name)
    assert not hasattr(catalyst.api_extensions, name)


# pylint: disable=too-many-lines,missing-function-docstring,missing-class-docstring


def test_gradient_generate_once():
    """Test that gradients are only generated once even if
    they are called multiple times. This is already tested
    in lit tests, but lit tests are not counted in coverage
    """

    def identity(x):
        return x

    @qjit
    def wrap(x: float):
        diff = qp.grad(identity)
        return diff(x) + diff(x)

    assert "@identity_0" not in wrap.mlir


@pytest.mark.parametrize("derivative", [qp.grad, qp.jacobian])
@pytest.mark.parametrize("closed_over", [True, False])
def test_classical_derivative_with_constants(derivative, closed_over):
    """Derivative callees receive both fixed and traced closure arrays as operands."""
    coefficients = np.array([2.0, 3.0])

    @qjit
    def workflow(value, dynamic_coefficients):
        coeffs = coefficients if closed_over else dynamic_coefficients

        def loss(inner_value):
            return jnp.sum(coeffs * jnp.stack([inner_value, inner_value**2]))

        return derivative(loss)(value)

    assert np.allclose(workflow(0.4, coefficients), 4.4)


def test_grad_outside_qjit():
    """Test that grad can be used outside of a jitting context."""

    def f(x):
        return x**2

    x = 4.0

    expected = jax.grad(f)(x)
    result = qp.grad(f)(x)

    assert np.allclose(expected, result)


@pytest.mark.parametrize("argnums", (None, 0, [1], (0, 1)))
def test_grad_outside_qjit_argnum(argnums):
    """Test that argnums work correctly outside of a jitting context."""

    def f(x, y):
        return x**2 + y**2

    x, y = 4.0, 4.0

    expected = jax.grad(f, argnums=argnums if argnums is not None else 0)(x, y)
    result = qp.grad(f, argnums=argnums)(x, y)

    assert np.allclose(expected, result)


def test_jacobian_outside_qjit():
    """Test that jacobian can be used outside of a jitting context."""

    def f(x):
        return x**2, 2 * x

    x = jnp.array([4.0, 5.0])

    expected = jax.jacobian(f)(x)
    result = qp.jacobian(f)(x)

    assert len(expected) == len(result) == 2
    assert np.allclose(expected[0], result[0])
    assert np.allclose(expected[1], result[1])


@pytest.mark.parametrize("argnums", (None, 0, [1], (0, 1)))
def test_jacobian_outside_qjit_argnums(argnums):
    """Test that argnums work correctly outside of a jitting context."""

    def f(x, y):
        return x**2 + y**2, 2 * x + 2 * y

    x, y = jnp.array([4.0, 5.0]), jnp.array([4.0, 5.0])

    expected = jax.jacobian(f, argnums=argnums if argnums is not None else 0)(x, y)
    result = qp.jacobian(f, argnums=argnums)(x, y)

    assert len(expected) == len(result) == 2
    assert np.allclose(expected[0], result[0])
    assert np.allclose(expected[1], result[1])


def test_value_and_grad_on_qjit_classical():
    """Check that value_and_grad works when called on an qjit object that does not wrap a QNode.
    We ignore nested qjit's with program capture till [sc-114222] fixing nested qjit's is resolved.
    """

    def f1(x: float):
        return x * x

    result = qjit(qp.value_and_grad(f1))(3.0)
    expected = (9.0, 6.0)
    assert np.allclose(result, expected)

    def f2(x: float):
        return [x * x]

    result = qjit(qp.value_and_grad(f2))(3.0)
    expected = ([9.0], [6.0])
    assert np.allclose(result, expected)

    def f3(x: float):
        return {"helloworld": x * x}

    result = qjit(qp.value_and_grad(f3))(3.0)
    expected = ({"helloworld": 9.0}, {"helloworld": 6.0})
    assert np.allclose(result[0]["helloworld"], expected[0]["helloworld"])
    assert np.allclose(result[1]["helloworld"], expected[1]["helloworld"])

    def f4(x: float, y: float, z: float):
        return 100 * x + 200 * y + 300 * z

    result = qjit(qp.value_and_grad(f4))(0.1, 0.2, 0.3)
    expected = (140, 100)
    assert np.allclose(result, expected)

    def f5(x: float, y: float, z: float):
        return 100 * x + 200 * y + 300 * z

    result = qjit(qp.value_and_grad(f5, argnums=(0, 1, 2)))(0.1, 0.2, 0.3)
    expected = (140, (100, 200, 300))
    assert np.allclose(result[0], expected[0])
    assert np.allclose(result[1], expected[1])


def test_value_and_grad_on_qjit_classical_vector():
    """Check that value_and_grad works when called on an qjit object that does not wrap a QNode
    and takes in a vector.
    We ignore nested qjit's with program capture till [sc-114222] fixing nested qjit's is resolved.
    """

    def f(vec):
        # Takes in a 2D vector (x,y) and computes 30x+40y
        prod = jnp.array([30, 40]) * vec
        return prod[0] + prod[1]

    x = jnp.array([1.0, 1.0])
    result = qjit(qp.value_and_grad(f))(x)
    expected = (70.0, [30.0, 40.0])

    assert np.allclose(result[0], expected[0])
    assert np.allclose(result[1], expected[1])


def test_value_and_grad_on_qjit_classical_dict():
    """Check that value_and_grad works when called on an qjit object that does not wrap a QNode
    and takes in a dictionary.

    We ignore nested qjit's with program capture till [sc-114222] fixing nested qjit's is resolved.
    """

    def f(tree):
        # Takes in two 2D vectors (x1, x2) and (y1, y2) and computes x1y1+x2y2
        hello = tree["hello"]  # (x1, x2)
        world = tree["world"]  # (y1, y2)
        return (hello * world).sum()

    x = {"hello": jnp.array([1.0, 2.0]), "world": jnp.array([3.0, 4.0])}
    result = qjit(qp.value_and_grad(f))(x)
    expected = (11.0, {"hello": jnp.array([3.0, 4.0]), "world": jnp.array([1.0, 2.0])})

    assert np.allclose(result[0], expected[0])
    assert np.allclose(result[1]["hello"], expected[1]["hello"])
    assert np.allclose(result[1]["world"], expected[1]["world"])


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_value_and_grad_on_qjit_quantum(diff_method):
    """Check that value_and_grad works when called on an qjit object that does wrap a QNode.

    We ignore nested qjit's with program capture till [sc-114222] fixing nested qjit's is resolved.
    """

    if diff_method == "adjoint":
        pytest.xfail("No validation yet.")

    def workflow(x: float):
        @qp.qnode(qp.device("lightning.qubit", wires=3), diff_method=diff_method)
        def circuit():
            qp.CNOT(wires=[0, 1])
            qp.RX(0, wires=[2])
            return qp.probs()  # This is [1, 0, 0, ...]

        return x * (circuit()[0])

    if diff_method == "adjoint":
        with pytest.raises(
            CompileError,
            match=r"The adjoint method can only be used for QNodes which return .*\.expval",
        ):
            qjit(qp.value_and_grad(workflow))(3.0)
    else:
        result = qjit(qp.value_and_grad(workflow))(3.0)
        expected = (3.0, 1.0)
        assert np.allclose(result, expected)


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_value_and_grad_on_qjit_quantum_variant(diff_method):
    """
    Check that value_and_grad works when called on a QNode with trainable parameters.
    """

    if diff_method == "adjoint":
        pytest.xfail("No validation yet.")

    def workflow_variant(x: float):
        @qp.qnode(qp.device("lightning.qubit", wires=1), diff_method=diff_method)
        def circuit(xx):
            qp.PauliX(wires=0)
            qp.RX(xx, wires=0)
            return qp.probs()

        return circuit(x)[0]

    if diff_method == "adjoint":
        with pytest.raises(
            CompileError,
            match=r"The adjoint method can only be used for QNodes which return .*\.expval",
        ):
            qjit(qp.value_and_grad(workflow_variant))(1.1)
    else:
        result = qjit(qp.value_and_grad(workflow_variant))(1.1)
        expected = (
            workflow_variant(1.1),
            qjit(qp.grad(workflow_variant))(1.1),
        )
        assert np.allclose(result, expected)


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
@pytest.mark.parametrize(
    "argnum", [(0, 1, 2), (0), (1), (2), (0, 1), (0, 2), (1, 2), (1, 0, 2), (2, 0, 1)]
)
def test_value_and_grad_on_qjit_quantum_variant_argnum(argnum, diff_method):
    """
    Check that value_and_grad works when called on a QNode with multiple trainable parameters.
    """
    if diff_method == "adjoint":
        pytest.xfail("No validation yet.")

    def workflow_variant(x: float, y: float, z: float):
        @qp.qnode(qp.device("lightning.qubit", wires=1), diff_method=diff_method)
        def circuit(xx, yy, zz):
            qp.PauliX(wires=0)
            qp.RX(xx, wires=0)
            qp.RY(yy, wires=0)
            qp.RZ(zz, wires=0)
            return qp.probs()

        return circuit(x, y, z)[0]

    if diff_method == "adjoint":
        with pytest.raises(
            CompileError,
            match=r"The adjoint method can only be used for QNodes which return .*\.expval",
        ):
            qjit(qp.value_and_grad(workflow_variant, argnums=argnum))(1.1, 2.2, 3.3)
    else:
        result = qjit(qp.value_and_grad(workflow_variant, argnums=argnum))(1.1, 2.2, 3.3)
        expected = (
            workflow_variant(1.1, 2.2, 3.3),
            qjit(qp.grad(workflow_variant, argnums=argnum))(1.1, 2.2, 3.3),
        )
        assert np.allclose(result[0], expected[0])
        assert np.allclose(result[1], expected[1])


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_value_and_grad_on_qjit_quantum_variant_tree(diff_method):
    """
    Check that value_and_grad works when called on an qjit object that does wrap a QNode
    with trainable parameters and a general pytree input.

    We ignore nested qjit's with program capture till [sc-114222] fixing nested qjit's is resolved.
    """
    if diff_method == "adjoint":
        pytest.xfail("No validation yet.")

    def workflow_variant_tree(params):
        @qp.qnode(qp.device("lightning.qubit", wires=1), diff_method=diff_method)
        def circuit(params):
            qp.RX(params["x"], wires=0)
            qp.RY(params["y"], wires=0)
            return qp.probs()

        return circuit(params)[0]

    params = {"x": 0.12, "y": 0.34}

    if diff_method == "adjoint":
        with pytest.raises(
            CompileError,
            match=r"The adjoint method can only be used for QNodes which return .*\.expval",
        ):

            qjit(qp.value_and_grad(workflow_variant_tree))(params)
    else:
        result = qjit(qp.value_and_grad(workflow_variant_tree))(params)
        expected = (
            workflow_variant_tree(params),
            qjit(qp.grad(workflow_variant_tree))(params),
        )
        assert np.allclose(result[0], expected[0])
        assert np.allclose(result[1]["x"], expected[1]["x"])
        assert np.allclose(result[1]["y"], expected[1]["y"])


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_finite_diff(inp, backend):
    """Test finite diff."""

    def f(x):
        qp.RX(x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_default(x: float):
        g = qp.qnode(qp.device(backend, wires=1))(f)
        h = qp.grad(g, method="fd")
        return h(x)

    def interpretted_grad_default(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f, device, diff_method="finite-diff")
        h = jax.grad(g, argnums=0)
        return h(x)

    assert np.allclose(compiled_grad_default(inp), interpretted_grad_default(inp))


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_finite_diff_mul(inp, backend):
    """Test finite diff with mul."""

    def f(x):
        qp.RX(3 * x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_default(x: float):
        g = qp.qnode(qp.device(backend, wires=1))(f)
        h = qp.grad(g, method="fd")
        return h(x)

    def interpretted_grad_default(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f, device, diff_method="finite-diff")
        h = jax.grad(g, argnums=0)
        return h(x)

    assert np.allclose(compiled_grad_default(inp), interpretted_grad_default(inp))


@pytest.mark.parametrize("inp", [1.0, 2.0, 3.0, 4.0])
def test_finite_diff_in_loop(inp, backend):
    """Test finite diff in loop."""

    @qp.qnode(qp.device(backend, wires=1))
    def f(x):
        qp.RX(3 * x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_default(params, ntrials):
        diff = qp.grad(f, argnums=0, method="fd")

        def fn(i, g):
            return diff(params)

        return qp.for_loop(0, ntrials, 1)(fn)(params)

    def interpretted_grad_default(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f, device, diff_method="finite-diff")
        h = jax.grad(g, argnums=0)
        return h(x)

    expected = interpretted_grad_default(inp)

    assert np.allclose(compiled_grad_default(inp, 5), expected)


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_adj(inp, backend):
    """Test the adjoint method."""

    def f(x):
        qp.RX(x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled(x: float):
        g = qp.qnode(qp.device(backend, wires=1), diff_method="adjoint")(f)
        h = qp.grad(g, method="auto")
        return h(x)

    def interpreted(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f, device, diff_method="backprop")
        h = jax.grad(g, argnums=0)
        return h(x)

    assert np.allclose(compiled(inp), interpreted(inp))


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_adj_mult(inp, backend):
    """Test the adjoint method with mult."""

    def f(x):
        qp.RX(x * 2, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled(x: float):
        g = qp.qnode(qp.device(backend, wires=1), diff_method="adjoint")(f)
        h = qp.grad(g, method="auto")
        return h(x)

    def interpreted(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f, device, diff_method="backprop")
        h = jax.grad(g, argnums=0)
        return h(x)

    assert np.allclose(compiled(inp), interpreted(inp))


@pytest.mark.parametrize("inp", [1.0, 2.0, 3.0, 4.0])
def test_adj_in_loop(inp, backend):
    """Test the adjoint method in loop."""

    @qp.qnode(qp.device(backend, wires=1), diff_method="adjoint")
    def f(x):
        qp.RX(3 * x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_default(params, ntrials):
        diff = qp.grad(f, argnums=0, method="auto")

        def fn(i, g):
            return diff(params)

        return qp.for_loop(0, ntrials, 1)(fn)(params)

    def interpretted_grad_default(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f, device, diff_method="backprop")
        h = jax.grad(g, argnums=0)
        return h(x)

    expected = interpretted_grad_default(inp)
    assert np.allclose(compiled_grad_default(inp, 5), expected)


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_ps(inp, backend):
    """Test the ps method."""

    def f(x):
        qp.RX(x * 2, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled(x: float):
        g = qp.qnode(qp.device(backend, wires=1), diff_method="parameter-shift")(f)
        h = qp.grad(g, method="auto")
        return h(x)

    def interpreted(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f, device, diff_method="backprop")
        h = jax.grad(g, argnums=0)
        return h(x)

    assert np.allclose(compiled(inp), interpreted(inp))


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_ps_conditionals(inp, backend):
    """Test the ps method and conditionals."""

    def f_compiled(x, y):
        @qp.cond(y > 1.5)
        def true_path():
            qp.RX(x * 2, wires=0)

        @true_path.otherwise
        def false_path():
            qp.RX(x, wires=0)

        true_path()
        return qp.expval(qp.PauliY(0))

    def f_interpreted(x, y):
        if y > 1.5:
            qp.RX(x * 2, wires=0)
        else:
            qp.RX(x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled(x: float, y: float):
        g = qp.qnode(qp.device(backend, wires=1), diff_method="parameter-shift")(f_compiled)
        h = qp.grad(g, method="auto", argnums=0)
        return h(x, y)

    def interpreted(x, y):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f_interpreted, device, diff_method="backprop")
        h = jax.grad(g, argnums=0)
        return h(x, y)

    expected0 = interpreted(inp, 0.0)
    expected2 = interpreted(inp, 2.0)

    assert np.allclose(compiled(inp, 0.0), expected0)
    assert np.allclose(compiled(inp, 2.0), expected2)


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_ps_for_loops(inp, backend):
    """Test the ps method with for loops."""

    def f_compiled(x, y):
        @qp.for_loop(0, y, 1)
        def loop_fn(i):
            qp.RX(x * i * 1.5, wires=0)

        loop_fn()  # pylint: disable=no-value-for-parameter
        return qp.expval(qp.PauliY(0))

    def f_interpreted(x, y):
        for i in range(0, y, 1):
            qp.RX(x * i * 1.5, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled(x: float, y: int):
        g = qp.qnode(qp.device(backend, wires=1), diff_method="parameter-shift")(f_compiled)
        h = qp.grad(g, method="auto", argnums=0)
        return h(x, y)

    def interpreted(x, y):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f_interpreted, device, diff_method="backprop")
        h = jax.grad(g, argnums=0)
        return h(x, y)

    expected1 = interpreted(inp, 1)
    expected2 = interpreted(inp, 2)
    expected3 = interpreted(inp, 3)
    expected4 = interpreted(inp, 4)

    assert np.allclose(compiled(inp, 1), expected1)
    assert np.allclose(compiled(inp, 2), expected2)
    assert np.allclose(compiled(inp, 3), expected3)
    assert np.allclose(compiled(inp, 4), expected4)


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_ps_for_loops_entangled(inp, backend):
    """Test the ps method with for loops and entangled."""

    def f_compiled(x, y, z):
        qp.RX(x, wires=0)
        qp.Hadamard(wires=0)

        @qp.for_loop(1, y, 1)
        def loop_fn(i):
            qp.RX(x, wires=i)
            qp.CNOT(wires=[0, i])

        loop_fn()  # pylint: disable=no-value-for-parameter
        return qp.expval(qp.PauliY(z))

    def f_interpreted(x, y, z):
        qp.RX(x, wires=0)
        qp.Hadamard(wires=0)
        for i in range(1, y, 1):
            qp.RX(x, wires=i)
            qp.CNOT(wires=[0, i])
        return qp.expval(qp.PauliY(z))

    @qjit
    def compiled(x: float, y: int, z: int):
        g = qp.qnode(qp.device(backend, wires=3), diff_method="parameter-shift")(f_compiled)
        h = qp.grad(g, method="auto", argnums=0)
        return h(x, y, z)

    def interpreted(x, y, z):
        device = qp.device("default.qubit", wires=3)
        g = qp.QNode(f_interpreted, device, diff_method="backprop")
        h = jax.grad(g, argnums=0)
        return h(x, y, z)

    expected11 = interpreted(inp, 1, 1)
    expected22 = interpreted(inp, 2, 2)

    assert np.allclose(compiled(inp, 1, 1), expected11)
    assert np.allclose(compiled(inp, 2, 2), expected22)


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_ps_qft(inp, backend):
    """Test the ps method in QFT."""

    def qft_compiled(x, n, z):
        # Input state: equal superposition
        @qp.for_loop(0, n, 1)
        def init(i):
            qp.Hadamard(wires=i)

        # QFT
        @qp.for_loop(0, n, 1)
        def qft(i):
            qp.Hadamard(wires=i)

            @qp.for_loop(i + 1, n, 1)
            def inner(j):
                qp.RY(x, wires=j)
                qp.ControlledPhaseShift(jnp.pi / 2 ** (n - j + 1), [i, j])

            inner()  # pylint: disable=no-value-for-parameter

        init()  # pylint: disable=no-value-for-parameter
        qft()  # pylint: disable=no-value-for-parameter

        # Expected output: |100...>
        return qp.expval(qp.PauliZ(z))

    def qft_interpreted(x, n, z):
        # Input state: equal superposition
        for i in range(0, n, 1):
            qp.Hadamard(wires=i)

        for i in range(0, n, 1):
            qp.Hadamard(wires=i)

            for j in range(i + 1, n, 1):
                qp.RY(x, wires=j)
                qp.ControlledPhaseShift(jnp.pi / 2 ** (n - j + 1), [i, j])

        return qp.expval(qp.PauliZ(z))

    @qjit
    def compiled(x: float, y: int, z: int):
        g = qp.qnode(qp.device(backend, wires=3), diff_method="parameter-shift")(qft_compiled)
        h = qp.grad(g, method="auto", argnums=0)
        return h(x, y, z)

    def interpreted(x, y, z):
        device = qp.device("default.qubit", wires=3)
        g = qp.QNode(qft_interpreted, device, diff_method="backprop")
        h = jax.grad(g, argnums=0)
        return h(x, y, z)

    expected = interpreted(inp, 2, 2)

    print("finish interpreted")

    assert np.allclose(compiled(inp, 2, 2), expected)


def test_ps_probs(backend):
    """Check that the parameter-shift method works for qp.probs."""

    @qp.qnode(qp.device(backend, wires=1), diff_method="parameter-shift")
    def func(p):
        qp.RY(p, wires=0)
        return qp.probs(wires=0)

    @qjit
    def workflow(p: float):
        return qp.jacobian(func, method="auto")(p)

    result = workflow(0.5)
    reference = jax.jacobian(func, argnums=0)(jnp.array(0.5))
    print(result, reference)
    assert np.allclose(result, reference)


@pytest.mark.xfail(
    strict=True, reason="Capture does not yet decompose four-term parameter-shift gates."
)
@pytest.mark.parametrize("gate_n_inputs", [(qp.CRX, [1]), (qp.CRot, [1, 2, 3])])
def test_ps_four_term_rule(backend, gate_n_inputs):
    """Operations with the 4-term shift rule need to be decomposed to be differentiated."""
    gate, inputs = gate_n_inputs

    @qp.qnode(qp.device(backend, wires=2), diff_method="parameter-shift")
    def f(x):
        qp.RY(0.321, wires=0)
        gate(*(x * i for i in inputs), wires=[0, 1])
        return qp.expval(0.5 * qp.Z(1) @ qp.X(0) - 0.4 * qp.Y(1) @ qp.H(0))

    @qjit
    def main(x: float):
        return qp.grad(f)(x)

    result = main(0.1)
    reference = jax.grad(f)(jnp.array(0.1))

    assert np.allclose(result, reference)


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_finite_diff_h(inp, backend):
    """Test finite diff."""

    def f(x):
        qp.RX(x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_h(x: float):
        g = qp.qnode(qp.device(backend, wires=1))(f)
        h = qp.grad(g, method="fd", h=0.1)
        return h(x)

    def interpretted_grad_h(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f, device, diff_method="finite-diff", gradient_kwargs={"h": 0.1})
        h = jax.grad(g, argnums=0)
        return h(x)

    assert np.allclose(compiled_grad_h(inp), interpretted_grad_h(inp))


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_finite_diff_argnum(inp, backend):
    """Test finite diff."""

    def f2(x, y):
        qp.RX(x**y, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_argnum(x: float):
        g = qp.qnode(qp.device(backend, wires=1))(f2)
        h = qp.grad(g, method="fd", argnums=1)
        return h(x, 2.0)

    def interpretted_grad_argnum(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f2, device, diff_method="finite-diff")
        h = jax.grad(g, argnums=1)
        return h(x, 2.0)

    assert np.allclose(compiled_grad_argnum(inp), interpretted_grad_argnum(inp))


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_finite_diff_argnum_list(inp, backend):
    """Test finite diff."""

    def f2(x, y):
        qp.RX(x**y, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_argnum_list(x: float):
        g = qp.qnode(qp.device(backend, wires=1))(f2)
        h = qp.grad(g, method="fd", argnums=[1])
        return h(x, 2.0)

    def interpretted_grad_argnum_list(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f2, device, diff_method="finite-diff")
        h = jax.grad(g, argnums=[1])
        # Slightly different behaviour. If argnums is a list
        # it doesn't matter if it is a single number,
        # the return value will be a n-tuple of size of the
        # argnums list.
        return h(x, 2.0)[0]

    assert np.allclose(compiled_grad_argnum_list(inp), interpretted_grad_argnum_list(inp))


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_finite_grad_range_change(inp, backend):
    """Test finite diff."""

    def f2(x, y):
        qp.RX(x**y, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_range_change(x: float):
        g = qp.qnode(qp.device(backend, wires=1))(f2)
        h = qp.grad(g, method="fd", argnums=[0, 1])
        return h(x, 2.0)

    def interpretted_grad_range_change(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f2, device, diff_method="finite-diff")
        h = jax.grad(g, argnums=[0, 1])
        return h(x, 2.0)

    assert np.allclose(compiled_grad_range_change(inp), interpretted_grad_range_change(inp))


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_ps_grad_range_change(inp, backend):
    """Test param shift."""

    def f2(x, y):
        qp.RX(x**y, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_range_change(x: float):
        g = qp.qnode(qp.device(backend, wires=1), diff_method="parameter-shift")(f2)
        h = qp.grad(g, method="auto", argnums=[0, 1])
        return h(x, 2.0)

    def interpretted_grad_range_change(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f2, device, diff_method="backprop")
        h = jax.grad(g, argnums=[0, 1])
        return h(x, 2.0)

    assert np.allclose(compiled_grad_range_change(inp), interpretted_grad_range_change(inp))


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_ps_tensorinp(inp, backend):
    """Test param shift."""

    def f2(x, y):
        qp.RX(x[0] ** y, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled(x: jax.core.ShapedArray([1], float)):
        g = qp.qnode(qp.device(backend, wires=1), diff_method="parameter-shift")(f2)
        h = qp.grad(g, method="auto", argnums=[0, 1])
        return h(x, 2.0)

    def interpretted(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f2, device, diff_method="backprop")
        h = jax.grad(g, argnums=[0, 1])
        return h(x, 2.0)

    for dydx_c, dydx_i in zip(compiled(jnp.array([inp])), interpretted(np.array([inp]))):
        assert np.allclose(dydx_c, dydx_i)


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_adjoint_grad_range_change(inp, backend):
    """Test adjoint."""

    def f2(x, y):
        qp.RX(x**y, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_range_change(x: float):
        g = qp.qnode(qp.device(backend, wires=1), diff_method="adjoint")(f2)
        h = qp.grad(g, method="auto", argnums=[0, 1])
        return h(x, 2.0)

    def interpretted_grad_range_change(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f2, device, diff_method="backprop")
        h = jax.grad(g, argnums=[0, 1])
        return h(x, 2.0)

    assert np.allclose(compiled_grad_range_change(inp), interpretted_grad_range_change(inp))


def test_assert_invalid_diff_method():
    """Test invalid diff method detection"""

    def f(x):
        qp.RX(x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def workflow(x: float):
        g = qp.qnode(qp.device("lightning.qubit", wires=1))(f)
        h = qp.grad(g, method="non-existent method")
        return h(x)

    with pytest.raises(ValueError, match="Got unrecognized method"):
        workflow(1.0)


def test_assert_invalid_h_type():
    """Test invalid h type detection"""

    def f(x):
        qp.RX(x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def workflow(x: float):
        g = qp.qnode(qp.device("lightning.qubit", wires=1))(f)
        h = qp.grad(g, method="fd", h="non-integer")
        return h(x)

    with pytest.raises(ValueError, match="Invalid h value"):
        workflow(1.0)


def test_assert_non_differentiable():
    """Test non-differentiable parameter detection"""

    def workflow(x: float):
        h = qp.grad("string!", method="fd")
        return h(x)

    workflow = qjit(workflow)

    with pytest.raises(TypeError, match="'string!' is not a callable object"):
        workflow(1.0)


def test_finite_diff_arbitrary_functions():
    """Test gradients on non-qnode functions."""

    @qjit
    def workflow(x):
        def _f(x):
            return 2 * x

        return qp.grad(_f, method="fd")(x)

    assert workflow(0.0) == 2.0


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_finite_diff_higher_order(inp, backend):
    """Test finite diff."""

    def f(x):
        qp.RX(x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad2_default(x: float):
        g = qp.qnode(qp.device(backend, wires=1))(f)
        h = qp.grad(g, method="fd")
        i = qp.grad(h, method="fd")
        return i(x)

    def interpretted_grad2_default(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f, device, diff_method="backprop", max_diff=2)
        h = jax.grad(g, argnums=0)
        i = jax.grad(h, argnums=0)
        return i(x)

    expected = interpretted_grad2_default(inp)

    assert np.allclose(compiled_grad2_default(inp), expected, rtol=0.1)


@pytest.mark.parametrize("g_method", ["fd", "auto"])
@pytest.mark.parametrize(
    "h_coeffs", [[0.2, -0.53], np.array([0.2, -0.53]), jnp.array([0.2, -0.53])]
)
def test_jax_consts(h_coeffs, g_method, backend):
    """Test jax constants."""

    def circuit(params):
        qp.H(0)
        qp.CRX(params[0], wires=[0, 1])
        qp.CRX(params[0], wires=[0, 2])
        h_obs = [qp.PauliX(0) @ qp.PauliZ(1), qp.PauliZ(0) @ qp.Hadamard(2)]
        return qp.expval(qp.Hamiltonian(h_coeffs, h_obs))

    @qjit
    def compile_grad(params):
        diff_method = "adjoint" if g_method == "auto" else "finite-diff"
        g = qp.qnode(qp.device(backend, wires=3), diff_method=diff_method)(circuit)
        h = qp.grad(g, method=g_method)
        return h(params)

    def interpret_grad(params):
        device = qp.device("default.qubit", wires=3)
        g = qp.QNode(circuit, device, diff_method="backprop")
        h = jax.grad(g, argnums=0)
        return h(params)

    inp = jnp.array([1.0, 2.0])

    expected = interpret_grad(inp)

    assert np.allclose(compile_grad(jnp.array(inp)), expected)


@pytest.mark.parametrize("diff_method", ["fd", "auto"])
@pytest.mark.parametrize("inp", [(1.0), (2.0)])
def test_finite_diff_multiple_devices(inp, diff_method, backend):
    """Test gradient methods using multiple backend devices."""
    qnode_diff_method = "adjoint" if diff_method == "auto" else "finite-diff"

    @qp.qnode(qp.device(backend, wires=1), diff_method=qnode_diff_method)
    def f(x):
        qp.RX(3 * x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qp.qnode(qp.device("lightning.qubit", wires=1), diff_method=qnode_diff_method)
    def g(x):
        qp.RX(3 * x, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled_grad_default(params, ntrials):
        d_f = qp.grad(f, argnums=0, method=diff_method)

        def fn_f(_i, _g):
            return d_f(params)

        d_g = qp.grad(g, argnums=0, method=diff_method)

        def fn_g(_i, _g):
            return d_g(params)

        d1 = qp.for_loop(0, ntrials, 1)(fn_f)(params)
        d2 = qp.for_loop(0, ntrials, 1)(fn_g)(params)
        return d1, d2

    result = compiled_grad_default(inp, 5)
    assert np.allclose(result[0], result[1])


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_multiple_grad_invocations(backend, diff_method):
    """Test a function that uses grad multiple times."""

    @qp.qnode(qp.device(backend, wires=2), diff_method=diff_method)
    def f(x, y):
        qp.RX(3 * x, wires=0)
        qp.RX(y, wires=0)
        return qp.expval(qp.PauliZ(0))

    @qjit
    def compiled(x: float, y: float):
        g1 = qp.grad(f, argnums=0, method="auto")(x, y)
        g2 = qp.grad(f, argnums=1, method="auto")(x, y)
        return jnp.array([g1, g2])

    actual = compiled(0.1, 0.2)
    expected = jax.jacobian(f, argnums=(0, 1))(0.1, 0.2)
    for actual_entry, expected_entry in zip(actual, expected):
        assert actual_entry == pytest.approx(expected_entry)


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_loop_with_dyn_wires(backend, diff_method):
    """Test the gradient on a function with a loop and modular wire arithmetic."""
    num_wires = 4
    dev = qp.device(backend, wires=num_wires)

    @qp.qnode(dev, diff_method=diff_method)
    def cat(phi):
        @qp.for_loop(0, 3, 1)
        def loop(i):
            qp.RY(phi, wires=jnp.mod(i, num_wires))

        loop()  # pylint: disable=no-value-for-parameter

        return qp.expval(qp.prod(*[qp.PauliZ(i) for i in range(num_wires)]))

    @qp.qnode(dev, diff_method=diff_method)
    def pl(phi):
        @qp.for_loop(0, 3, 1)
        def loop(i):
            qp.RY(phi, wires=i % num_wires)

        loop()  # pylint: disable=no-value-for-parameter

        return qp.expval(qp.prod(*[qp.PauliZ(i) for i in range(num_wires)]))

    arg = 0.75
    result = qjit(qp.grad(cat))(arg)
    expected = jax.grad(pl, argnums=0)(jnp.array(arg))

    assert np.allclose(result, expected)


def test_classical_kwargs():
    """Test the gradient on a classical function with keyword arguments"""

    def f1(x, y, z):
        return x * (y - z)

    def g(*args, **kwargs):
        return qp.grad(f1, argnums=0)(*args, **kwargs)

    result = qjit(g)(3.0, y=1.0, z=2.0)
    expected = qjit(g)(3.0, 1.0, 2.0)
    assert np.allclose(expected, result)


def test_classical_kwargs_switched_arg_order():
    """Test the gradient on classical function with keyword arguments and switched argument order"""

    def f1(x, y, z):
        return x * (y - z)

    def g(*args, **kwargs):
        return qp.grad(f1, argnums=0)(*args, **kwargs)

    result = qjit(g)(3.0, z=2.0, y=1.0)
    expected = qjit(g)(3.0, 1.0, 2.0)
    assert np.allclose(expected, result)


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_qnode_kwargs(backend, diff_method):
    """Test the gradient on a qnode with keyword arguments"""
    num_wires = 1
    dev = qp.device(backend, wires=num_wires)

    @qp.qnode(dev, diff_method=diff_method)
    def circuit(x, y, z):
        qp.RY(x, wires=0)
        qp.RX(y, wires=0)
        qp.RX(z, wires=0)
        return qp.expval(qp.PauliZ(0))

    result = qjit(qp.jacobian(circuit, argnums=[0]))(0.1, y=0.2, z=0.3)
    expected = qjit(qp.jacobian(circuit, argnums=[0]))(0.1, 0.2, 0.3)
    assert np.allclose(expected, result)
    result = qjit(qp.grad(circuit, argnums=[0]))(0.1, y=0.2, z=0.3)
    expected = qjit(qp.grad(circuit, argnums=[0]))(0.1, 0.2, 0.3)
    assert np.allclose(expected, result)

    result_val, result_grad = qjit(qp.value_and_grad(circuit, argnums=[0]))(0.1, y=0.2, z=0.3)
    expected_val = qjit(circuit)(0.1, 0.2, 0.3)
    expected_grad = qjit(qp.grad(circuit, argnums=[0]))(0.1, 0.2, 0.3)

    assert np.allclose(expected_val, result_val)
    assert np.allclose(expected_grad, result_grad)


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_qnode_kwargs_switched_arg_order(backend, diff_method):
    """Test the gradient on a qnode with keyword arguments and switched argument order"""
    num_wires = 1
    dev = qp.device(backend, wires=num_wires)

    @qp.qnode(dev, diff_method=diff_method)
    def circuit(x, y, z):
        qp.RY(x, wires=0)
        qp.RX(y, wires=0)
        qp.RX(z, wires=0)
        return qp.expval(qp.PauliZ(0))

    switched_order = qjit(qp.jacobian(circuit, argnums=[0]))(0.1, z=0.3, y=0.2)
    expected = qjit(qp.jacobian(circuit, argnums=[0]))(0.1, 0.2, 0.3)
    assert np.allclose(expected[0], switched_order[0])
    switched_order = qjit(qp.grad(circuit, argnums=[0]))(0.1, z=0.3, y=0.2)
    expected = qjit(qp.grad(circuit, argnums=[0]))(0.1, 0.2, 0.3)
    assert np.allclose(expected[0], switched_order[0])

    switched_order_val, switched_order_grad = qjit(qp.value_and_grad(circuit, argnums=[0]))(
        0.1, z=0.3, y=0.2
    )
    expected_val = qjit(circuit)(0.1, 0.2, 0.3)
    expected_grad = qjit(qp.grad(circuit, argnums=[0]))(0.1, 0.2, 0.3)
    assert np.allclose(expected_val, switched_order_val)
    assert np.allclose(expected_grad, switched_order_grad)


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_pytrees_return_classical_function(backend, diff_method):
    """Test the jacobian on a qnode with a return including list and dictionaries."""
    num_wires = 1
    dev = qp.device(backend, wires=num_wires)

    @qp.qnode(dev, diff_method=diff_method)
    def circuit(phi, psi):
        qp.RY(phi, wires=0)
        qp.RX(psi, wires=0)
        return [{"expval0": qp.expval(qp.PauliZ(0))}, qp.expval(qp.PauliZ(0))]

    psi = 0.1
    phi = 0.2

    if diff_method == "adjoint":
        pytest.xfail("TODO")
    else:
        result = qjit(qp.jacobian(circuit, argnums=[0, 1]))(psi, phi)

        assert isinstance(result, list)
        assert len(result) == 2
        assert isinstance(result[0], dict)
        assert isinstance(result[0]["expval0"], tuple)
        assert len(result[0]["expval0"]) == 2
        assert isinstance(result[1], tuple)
        assert len(result[1]) == 2


@pytest.mark.xfail(reason="issue #1335 in lightning")
@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_multiple_expval_cost_fun(backend, diff_method):
    """Test that we produce correct results with multiple results being differentiated."""

    @qp.qnode(qp.device(backend, wires=2), diff_method=diff_method)
    def circuit(weights, data):

        qp.RY(weights[0], wires=0)
        qp.RX(data[0], wires=0)
        qp.RY(weights[1], wires=1)
        qp.RX(data[1], wires=1)

        return qp.expval(qp.Z(0)), qp.expval(qp.Z(0))

    def loss_fn(weights, data):
        return jnp.array(circuit(weights, data))

    result = qjit(qp.grad(loss_fn, argnums=[0, 1]))(jnp.array([0.1, 0.2]), jnp.array([0.3, 0.4]))
    expected = jax.grad(loss_fn, argnums=[0, 1])(jnp.array([0.1, 0.2]), jnp.array([0.3, 0.4]))

    assert np.allclose(result[0], expected[0])
    assert np.allclose(result[1], expected[1])


def test_pytrees_return_classical():
    """Test the jacobian on a function with a return including list and dictionaries."""

    def f(x, y):
        return [x, {"a": x**2}, x + y]

    x = 0.4
    y = 0.2

    jax_expected_results = jax.jit(jax.jacobian(f, argnums=[0, 1]))(x, y)
    catalyst_results = qjit(qp.jacobian(f, argnums=[0, 1]))(x, y)

    flatten_res_jax, tree_jax = tree_flatten(jax_expected_results)
    flatten_res_catalyst, tree_catalyst = tree_flatten(catalyst_results)

    assert tree_jax == tree_catalyst
    assert np.allclose(flatten_res_jax, flatten_res_catalyst)


def test_pytrees_args_classical():
    """Test the jacobian on a function with a return including list and dictionaries."""

    def f(x, y):
        return x["res1"], x["res2"] + y

    x = {"res1": 0.3, "res2": 0.4}
    y = 0.2

    jax_expected_results = jax.jit(jax.jacobian(f, argnums=[0, 1]))(x, y)
    catalyst_results = qjit(qp.jacobian(f, argnums=[0, 1]))(x, y)

    flatten_res_jax, tree_jax = tree_flatten(jax_expected_results)
    flatten_res_catalyst, tree_catalyst = tree_flatten(catalyst_results)

    assert tree_jax == tree_catalyst
    assert np.allclose(flatten_res_jax, flatten_res_catalyst)


def test_pytrees_args_return_classical():
    """Test the jacobian on a function with a args and return including list and dictionnaries."""

    def f(x, y):
        return [{"res": x["args1"], "res2": x["args2"] + y}, x["args1"] + y]

    x = {"args1": 0.3, "args2": 0.4}
    y = 0.2

    jax_expected_results = jax.jit(jax.jacobian(f, argnums=[0, 1]))(x, y)
    catalyst_results = qjit(qp.jacobian(f, argnums=[0, 1]))(x, y)

    flatten_res_jax, tree_jax = tree_flatten(jax_expected_results)
    flatten_res_catalyst, tree_catalyst = tree_flatten(catalyst_results)

    assert tree_jax == tree_catalyst
    assert np.allclose(flatten_res_jax, flatten_res_catalyst)


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_non_parametrized_circuit(backend, diff_method):
    """Test that the derivate of non parametrized circuit is null."""
    dev = qp.device(backend, wires=1)

    def cost(x):
        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x):  # pylint: disable=unused-argument
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliZ(wires=0))

        return circuit(x)

    assert np.allclose(qjit(qp.grad(cost))(1.1), 0.0)


@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_adj_qubitunitary(inp, backend):
    """Test the adjoint method."""

    def f(x):
        qp.RX(x, wires=0)
        U1 = np.array([[0.5 + 0.5j, -0.5 - 0.5j], [0.5 - 0.5j, 0.5 - 0.5j]], dtype=complex)
        qp.QubitUnitary(U1, wires=0)
        return qp.expval(qp.PauliY(0))

    @qjit
    def compiled(x: float):
        g = qp.qnode(qp.device(backend, wires=1), diff_method="adjoint")(f)
        h = qp.grad(g, method="auto")
        return h(x)

    def interpreted(x):
        device = qp.device("default.qubit", wires=1)
        g = qp.QNode(f, device, diff_method="backprop")
        h = jax.grad(g, argnums=0)
        return h(x)

    assert np.allclose(compiled(inp), interpreted(inp))


@pytest.mark.xfail(reason="Need PR 332.")
@pytest.mark.parametrize("inp", [(1.0), (2.0), (3.0), (4.0)])
def test_preprocessing_outside_qnode(inp, backend):
    """Test the preprocessing outside qnode."""

    @qp.qnode(qp.device(backend, wires=1))
    def f(y):
        qp.RX(y, wires=0)
        return qp.expval(qp.PauliZ(0))

    @qjit
    def g(x):
        return qp.grad(lambda y: f(jnp.cos(y)) ** 2)(x)

    def h(x):
        return jax.grad(lambda y: f(jnp.cos(y)) ** 2)(x)

    assert np.allclose(g(inp), h(inp))


def test_gradient_slice(backend):
    """Test the differentation when the qnode generates memref with non identity layout."""
    n_wires = 5
    data = jnp.sin(jnp.mgrid[-2:2:0.2].reshape(n_wires, -1)) ** 3

    weights = jnp.ones([n_wires, 3])

    bias = jnp.array(0.0)
    params = {"weights": weights, "bias": bias}

    dev = qp.device(backend, wires=n_wires)

    @qp.qnode(dev)
    def circuit(data, weights):
        """Quantum circuit ansatz"""

        for i in range(n_wires):
            qp.RY(data[i], wires=i)

        for i in range(n_wires):
            qp.RX(weights[i, 0], wires=i)
            qp.RY(weights[i, 1], wires=i)
            qp.RX(weights[i, 2], wires=i)
            qp.CNOT(wires=[i, (i + 1) % n_wires])

        return qp.expval(qp.sum(*[qp.PauliZ(i) for i in range(n_wires)]))

    def my_model(data, weights, bias):
        return circuit(data[:, 0], weights) + bias

    cat_res = qjit(
        qp.jacobian(
            my_model,
            argnums=1,
        ),
    )(data, params["weights"], params["bias"])
    jax_res = jax.jacobian(my_model, argnums=1)(data, params["weights"], params["bias"])
    assert np.allclose(cat_res, jax_res)


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_ellipsis_differentiation(backend, diff_method):
    """Test circuit diff with ellipsis in the preprocessing."""
    dev = qp.device(backend, wires=3)

    @qp.qnode(dev, diff_method=diff_method)
    def circuit(weights):
        r = weights[..., 1, 2, 0]
        qp.RY(r, wires=0)
        return qp.expval(qp.PauliZ(0))

    weights = jnp.ones([5, 3, 3])

    cat_res = qjit(qp.grad(circuit, argnums=0))(weights)
    jax_res = jax.grad(circuit, argnums=0)(weights)
    assert np.allclose(cat_res, jax_res)


@pytest.mark.xfail(reason="First need #332, then Vmap yields wrong results when differentiated")
def test_vmap_worflow_derivation(backend):
    """Check the gradient of a vmap workflow"""
    n_wires = 5
    data = jnp.sin(jnp.mgrid[-2:2:0.2].reshape(n_wires, -1)) ** 3

    targets = jnp.array([-0.2, 0.4, 0.35, 0.2], dtype=jax.numpy.float64)

    dev = qp.device(backend, wires=n_wires)

    @qp.qnode(dev, diff_method="adjoint")
    def circuit(data, weights):
        """Quantum circuit ansatz"""

        @for_loop(0, n_wires, 1)
        def data_embedding(i):
            qp.RY(data[i], wires=i)

        data_embedding()  # pylint: disable=no-value-for-parameter

        @for_loop(0, n_wires, 1)
        def ansatz(i):
            qp.RX(weights[i, 0], wires=i)
            qp.RY(weights[i, 1], wires=i)
            qp.RX(weights[i, 2], wires=i)
            qp.CNOT(wires=[i, (i + 1) % n_wires])

        ansatz()  # pylint: disable=no-value-for-parameter

        return qp.expval(qp.sum(*[qp.PauliZ(i) for i in range(n_wires)]))

    circuit = vmap(circuit, in_axes=(1, None))

    def my_model(data, weights, bias):
        return circuit(data, weights) + bias

    def loss_fn(params, data, targets):
        predictions = my_model(data, params["weights"], params["bias"])
        loss = jnp.sum((targets - predictions) ** 2 / len(data))
        return loss

    weights = jnp.ones([n_wires, 3])
    bias = jnp.array(0.0, dtype=jax.numpy.float64)
    params = {"weights": weights, "bias": bias}

    results_cat = qjit(qp.grad(loss_fn))(params, data, targets)
    results_jax = jax.grad(loss_fn)(params, data, targets)

    data_cat, pytree_enzyme = tree_flatten(results_cat)
    data_jax, pytree_fd = tree_flatten(results_jax)

    assert pytree_enzyme == pytree_fd
    assert jnp.allclose(data_cat[0], data_jax[0])
    assert jnp.allclose(data_cat[1], data_jax[1])


@pytest.mark.xfail(reason="First need #332, then Vmap yields wrong results when differentiated")
def test_forloop_vmap_worflow_derivation(backend):
    """Test a forloop vmap."""
    n_wires = 5
    data = jnp.sin(jnp.mgrid[-2:2:0.2].reshape(n_wires, -1)) ** 3
    weights = jnp.ones([n_wires, 3])

    bias = jnp.array(0.0)
    params = {"weights": weights, "bias": bias}

    dev = qp.device(backend, wires=n_wires)

    @qp.qnode(dev)
    def circuit(data, weights):
        """Quantum circuit ansatz"""

        for i in range(n_wires):
            qp.RY(data[i], wires=i)

        for i in range(n_wires):
            qp.RX(weights[i, 0], wires=i)
            qp.RY(weights[i, 1], wires=i)
            qp.RX(weights[i, 2], wires=i)
            qp.CNOT(wires=[i, (i + 1) % n_wires])

        return qp.expval(qp.sum(*[qp.PauliZ(i) for i in range(n_wires)]))

    def my_model(data, weights):
        transposed_data = jnp.transpose(data, [1, 0])
        result_0 = circuit(transposed_data[0], weights)

        transposed_result = jnp.empty((data.shape[1], *result_0.shape), result_0.dtype)
        transposed_result = transposed_result.at[0].set(result_0)

        @for_loop(1, data.shape[1], 1)
        def body(i, result_array):
            result_i = circuit(transposed_data[i], weights)
            return result_array.at[i].set(result_i)

        return body(transposed_result)  # pylint: disable=no-value-for-parameter

    cat_res = qjit(
        qp.jacobian(
            my_model,
            argnums=1,
        ),
    )(data, params["weights"])
    jax_res = jax.jacobian(my_model, argnums=1)(data, params["weights"])

    data_cat, pytree_enzyme = tree_flatten(jax_res)
    data_jax, pytree_fd = tree_flatten(cat_res)

    assert pytree_enzyme == pytree_fd

    assert jnp.allclose(data_cat[0], data_jax[0])
    assert jnp.allclose(data_cat[1], data_jax[1])


@pytest.mark.parametrize(
    "gate,state",
    [
        (qp.BasisState, np.array([1])),
        (qp.StatePrep, np.array([0, 1])),
    ],
)
def test_paramshift_with_gates(gate, state):
    """Test parameter shift works with a variety of gates present in the circuit."""

    if gate is qp.BasisState:
        pytest.xfail("param shift is incompatible with subroutines")

    dev = qp.device("lightning.qubit", wires=1)

    @partial(qp.grad, argnums=0)
    @qp.qnode(dev, diff_method="parameter-shift")
    def cost(x):
        gate(state, wires=0)
        qp.RY(x, wires=0)
        return qp.expval(qp.PauliZ(0))

    param = 0.1
    observed = qjit(cost)(param)
    expected = cost(param)
    assert np.allclose(expected, observed)


class TestGradientErrors:
    """Test errors when an operation which does not have a valid gradient is reachable
    from the grad op"""

    def test_callback_error(self):
        """Test with callback"""

        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def f(x):
            y = pure_callback(jnp.sin, float)(x)
            qp.RX(y, wires=0)
            return qp.expval(qp.PauliX(0))

        @qjit
        def cir(x: float):
            return qp.grad(f)(x)

        with pytest.raises(CompileError, match=".*Compilation failed.*"):
            cir(1.0)


@pytest.mark.parametrize("argnums", [0, 1, (0, 1)])
def test_grad_argnums(argnums):
    """Tests https://github.com/PennyLaneAI/catalyst/issues/1477"""

    @qp.qnode(device=qp.device("lightning.qubit", wires=4), interface="jax")
    def circuit(inputs, weights):
        for wire in range(3):
            qp.RX(inputs[wire], wires=wire)
        for i in range(1, 4):
            qp.CRX(weights[i - 1], wires=[i, 0])
        return qp.expval(qp.PauliZ(wires=0))

    weights = jnp.array([3.0326467, 0.98860157, 1.9887222])
    inputs = jnp.array([0.9653214, 0.31468165, 0.63302994])

    def compare_structure_and_value(o1, o2):
        return tree_structure(o1) == tree_structure(o2) and tree_all(tree_map(jnp.allclose, o1, o2))

    result = qjit(qp.grad(circuit, argnums=argnums))(weights, inputs)
    expected = jax.grad(circuit, argnums=argnums)(weights, inputs)
    assert compare_structure_and_value(result, expected)

    _, result = qjit(qp.value_and_grad(circuit, argnums=argnums))(weights, inputs)
    _, expected = jax.value_and_grad(circuit, argnums=argnums)(weights, inputs)
    assert compare_structure_and_value(result, expected)


class TestParameterShiftVerificationUnitTests:
    """Unit tests for parameter shift verification"""

    def test_check_grad_recipe_no_grad_recipe(self):
        """Check that if grad recipe is not defined, no exception gets triggered"""

        # a family of ops that do not have grad recipe are control flow ops
        class DummyOp(LegacyOperator): ...

        assert not _has_grad_recipe(DummyOp(wires=[0]))

    def test_check_grad_recipe_empty(self):
        """Some grad recipes are defined but are filled with Nones"""

        class DummyOp(LegacyOperator):
            @property
            def grad_recipe(self):
                return [None]

        assert not _has_grad_recipe(DummyOp(wires=[0]))

    def test_check_grad_recipe_different_size(self):
        """len(grad_recipe) != len(op.data)"""

        class DummyOp(LegacyOperator):
            def __init__(self, wires=None):
                param = 0.0
                super().__init__(param, wires=wires)

            @property
            def num_params(self):
                return 1

            @property
            def grad_recipe(self):
                return (
                    [[0.5, 1.0, np.pi / 2], [-0.5, 1.0, -np.pi / 2]],
                    [[0.5, 1.0, np.pi / 2], [-0.5, 1.0, -np.pi / 2]],
                )

        assert not _is_grad_recipe_same_as_catalyst(DummyOp(wires=[0]))

    def test_check_grad_recipe_different(self):
        """Check exception is raised when invalid grad_recipe is found"""

        class DummyOp(LegacyOperator):
            def __init__(self, wires=None):
                param = 0.0
                super().__init__(param, wires=wires)

            @property
            def num_params(self):
                return 1

            @property
            def grad_recipe(self):
                return ([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],)

        assert not _is_grad_recipe_same_as_catalyst(DummyOp(wires=[0]))

    def test_check_grad_recipe_dynamic(self):
        """Check exception is raised when dynamic grad recipe is found"""

        class DummyOp(LegacyOperator):
            def __init__(self, param, wires=None):
                self.param = param
                super().__init__(param, wires=wires)

            @property
            def num_params(self):
                return 1

            @property
            def grad_recipe(self):
                return ([[0.5, self.param, jnp.pi / 2], [-0.5, 1.0, -jnp.pi / 2]],)

        def program(x):
            assert not _is_grad_recipe_same_as_catalyst(DummyOp(x, wires=[0]))

        jax.make_jaxpr(program)(0.0)

    def test_check_param_frequencies(self):
        """No param frequencies attr"""

        class DummyOp(LegacyOperator): ...

        assert not hasattr(DummyOp, "parameter_frequencies")
        assert not _has_parameter_frequencies(DummyOp(wires=[0]))

    def test_check_param_frequencies_different_length(self):
        """Check exception is raised when frequencies length mismatches parameter length"""

        class DummyOp(qp.operation.Operation):
            def __init__(self, wires=None):
                super().__init__(0.0, wires=wires)

            @property
            def num_params(self):
                return 1

            @property
            def parameter_frequencies(self):
                return [1.0, 1.0]

        assert not _are_param_frequencies_same_as_catalyst(DummyOp(wires=[0]))

    def test_check_invalid_frequencies(self):
        """Check exception is raised when invalid frequencies are found"""

        class DummyOp(qp.operation.Operation):
            def __init__(self, wires=None):
                super().__init__(0.0, wires=wires)

            @property
            def num_params(self):
                return 1

            @property
            def parameter_frequencies(self):
                return [(0.0,)]

        assert not _are_param_frequencies_same_as_catalyst(DummyOp(wires=[0]))

    def test_undefined_frequencies(self):
        """Test ParameterFrequenciesUndefinedError"""

        class DummyOp(qp.operation.Operation):
            def __init__(self, wires=None):
                super().__init__(0.0, wires=wires)

            @property
            def num_params(self):
                return 1

            @property
            def parameter_frequencies(self):
                raise qp.operation.ParameterFrequenciesUndefinedError()

        assert not _has_parameter_frequencies(DummyOp(wires=[0]))

    def test_qubit_unitary(self):
        """QubitUnitary is not a differentiable gate in Catalyst"""
        op = qp.QubitUnitary(jnp.array([[1, 1], [1, -1]]), wires=0)
        assert not _paramshift_op_checker(op)

    def test_no_grad_recipe_no_param_frequencies(self):
        """No grad recipe, no param shift, not hybrid op => no grad"""

        class DummyOp(LegacyOperator):
            def __init__(self, wires=None):
                super().__init__(0.0, wires=wires)

            @property
            def num_params(self):
                return 1

        assert not _paramshift_op_checker(DummyOp(wires=[0]))

    def test_hybrid_op(self):
        """HybridOp => grad"""

        class DummyOp(HybridOp):
            def __init__(self):
                super().__init__([], [], [])

        assert _paramshift_op_checker(DummyOp())


class TestParameterShiftVerificationIntegrationTests:
    """Test to verify operations / observables / measurements when doing parameter shift.

    Source of truth obtained from shortcut story: 84819
    """

    def test_all_arguments_are_constant(self, backend):
        """When all arguments are constant they do not contribute to the gradient"""
        device = qp.device(backend, wires=1)

        # Yes, this test does not have an assertion.
        # The test is that this does not produce an assertion.

        @qjit
        @qp.grad
        @qp.qnode(device, diff_method="parameter-shift")
        def circuit(_: float):
            qp.RX(0.0, wires=[0])
            return qp.expval(qp.PauliZ(wires=0))


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_closure_variable_grad(diff_method):
    """Test that grad can take closure variables"""

    @qp.qjit
    def workflow_closure(x, y):

        dev = qp.device("lightning.qubit", wires=1)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x):
            qp.RX(jnp.pi * x, wires=0)
            qp.RX(jnp.pi * y, wires=0)
            return qp.expval(qp.PauliY(0))

        g = qp.grad(circuit)
        return g(x)

    @qp.qjit
    def workflow_no_closure(x, y):

        dev = qp.device("lightning.qubit", wires=1)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x, y):
            qp.RX(jnp.pi * x, wires=0)
            qp.RX(jnp.pi * y, wires=0)
            return qp.expval(qp.PauliY(0))

        g = qp.grad(circuit)
        return g(x, y)

    expected = workflow_no_closure(1.0, 0.25)
    observed = workflow_closure(1.0, 0.25)
    assert np.allclose(expected, observed)


@pytest.mark.parametrize("diff_method", ["parameter-shift", "adjoint"])
def test_closure_variable_value_and_grad(diff_method):
    """Test that value and grad can take closure variables"""

    @qp.qjit
    def workflow_closure(x, y):

        dev = qp.device("lightning.qubit", wires=1)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x):
            qp.RX(jnp.pi * x, wires=0)
            qp.RX(jnp.pi * y, wires=0)
            return qp.expval(qp.PauliY(0))

        g = qp.value_and_grad(circuit)
        return g(x)

    @qp.qjit
    def workflow_no_closure(x, y):

        dev = qp.device("lightning.qubit", wires=1)

        @qp.qnode(dev, diff_method=diff_method)
        def circuit(x, y):
            qp.RX(jnp.pi * x, wires=0)
            qp.RX(jnp.pi * y, wires=0)
            return qp.expval(qp.PauliY(0))

        g = qp.value_and_grad(circuit)
        return g(x, y)

    x, y = 1.0, 0.25
    expected = workflow_no_closure(x, y)
    observed = workflow_closure(x, y)
    assert np.allclose(expected, observed)


def test_bufferization_inside_tensor_generate(backend):
    """This tests specifically for an bug already
    filed in LLVM: https://github.com/llvm/llvm-project/issues/141667
    The issue is that linalg structured operations cannot be nested
    but finite differences will generate code like:

    ```
    %h_val
    %arg
    tensor.generate {
      %shifted = arith.addf %h_val, %arg
      func.call @func(%shifted)
    }
    ```

    which during bufferization will be:

    ```
    linalg.map {
      memref.store %arg0, %shifted
      func.call @func(arg0)
    }
    ```

    which means the value of arg0 will be modified
    after each iteration of linalg.map

    To prevent this, we inserted copies. See
    https://github.com/PennyLaneAI/catalyst/pull/1769
    for the implementation.
    """

    inp = np.array([2.0, 1.0])

    @qjit
    def workflow(x):
        @qp.qnode(qp.device(backend, wires=1))
        def circuit(x):
            qp.RX(np.pi * x[0], wires=0)
            qp.RY(x[1], wires=0)
            return qp.probs()

        g = qp.jacobian(circuit, method="fd", h=0.3)
        return g(x)

    result = workflow(inp)
    reference = np.array([[-0.37120096, -0.45467246], [0.37120096, 0.45467246]])
    assert np.allclose(result, reference)
    # Also check that the input has not been modified
    assert np.allclose([2.0, 1.0], inp)


def test_best_diff_method_single_expval():
    """Test the diff_method for differentiating a single expval."""
    num_wires = 1
    dev = qp.device("lightning.qubit", wires=num_wires)

    @qp.qnode(dev, diff_method="best")
    def circuit(phi, psi):
        qp.RY(phi, wires=0)
        qp.RX(psi, wires=0)
        return qp.expval(qp.PauliZ(0))

    qjit_grad = qjit(qp.grad(circuit, argnums=[0, 1]))
    _ = qjit_grad(0.1, 0.2)

    assert "adjoint" in qjit_grad.mlir
    assert "parameter-shift" not in qjit_grad.mlir


def test_best_diff_method_multi_expval():
    """Test the diff_method for differentiating multiple expval."""
    num_wires = 1
    dev = qp.device("lightning.qubit", wires=num_wires)

    @qp.qnode(dev, diff_method="best")
    def circuit(phi, psi):
        qp.RY(phi, wires=0)
        qp.RX(psi, wires=0)
        return [qp.expval(qp.PauliZ(0)), qp.expval(qp.PauliY(0))]

    qjit_jacobian = qjit(qp.jacobian(circuit, argnums=[0, 1]))
    _ = qjit_jacobian(0.1, 0.2)

    assert "parameter-shift" not in qjit_jacobian.mlir
    assert "adjoint" in qjit_jacobian.mlir


if __name__ == "__main__":
    pytest.main(["-x", __file__])
