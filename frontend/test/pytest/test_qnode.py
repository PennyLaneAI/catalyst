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

"""Test cases relating to quantum functions represented via :class:`qp.QNode.`"""

import jax.numpy as jnp
import pennylane2 as qp
import pytest

import catalyst
from catalyst import CompileError, qjit
from catalyst.jax_tracer import _make_execution_config, mark_gradient_tracing


@pytest.mark.parametrize("_in,_out", [(0, False), (1, True)])
def test_variable_capture(_in, _out):
    """Test closures (outer-scope variable capture) for quantum functions."""

    @qjit
    def workflow(n: int):
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def f(x: float):
            qp.RX(n * x, wires=n)
            return qp.probs(wires=n)

        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def g(x: float):
            qp.RX(x, wires=1)
            return qp.probs(wires=1)

        return jnp.allclose(f(jnp.pi), g(jnp.pi))

    assert workflow(_in) == _out


@pytest.mark.parametrize(
    "_in,_out",
    [
        (0, False),
        (1, True),
    ],
)
def test_variable_capture_multiple_devices(_in, _out, backend):
    """Test variable capture using multiple backend devices."""

    @qjit
    def workflow(n: int):
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def f(x: float):
            qp.RX(n * x, wires=n)
            return qp.probs(wires=n)

        @qp.qnode(qp.device(backend, wires=2))
        def g(x: float):
            qp.RX(x, wires=1)
            return qp.probs(wires=1)

        return jnp.allclose(f(jnp.pi), g(jnp.pi))

    assert workflow(_in) == _out


def test_unsupported_device():
    """Test unsupported device."""

    @qp.qnode(qp.device("default.qubit", wires=2))
    def func():
        return qp.probs()

    regex = "Attempting to compile program for incompatible device.*"
    qjitted = qjit(func)

    with pytest.raises(CompileError, match=regex):
        qjitted()


def test_qfunc_output_shape_scalar():
    """Check that scalar outputs of QNodes are not wrapped in a list/tuple.
    Note that qjit separately unwraps length-1 return values from the jitted function."""

    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit(x):
        qp.RX(x, wires=0)
        return qp.expval(qp.PauliZ(0))

    @qjit
    def cost_fn(x: float):
        res = circuit(x)

        assert not isinstance(res, (list, tuple))

        return res * 1j


def test_qfunc_output_shape_list():
    """Check that length-1 list outputs of QNodes are preserved."""

    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit(x):
        qp.RX(x, wires=0)
        return [qp.expval(qp.PauliZ(0))]

    @qjit
    def cost_fn(x: float):
        res = circuit(x)

        assert isinstance(res, list)
        assert len(res) == 1

        return res[0] * 1j


# pylint: disable=protected_access
def test_execution_config_grad_method_with_no_qnode():
    """Test that if qnode is None (default value on ``trace_quantum_function``) when
    ``_make_execution_config`` is called, an appropriate ExecutionConfig is returned"""

    config = catalyst.jax_tracer._make_execution_config(None)

    assert isinstance(config, qp.devices.ExecutionConfig)
    assert config.gradient_method is None


if __name__ == "__main__":
    pytest.main(["-x", __file__])
