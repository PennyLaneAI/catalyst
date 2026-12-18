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

"""Execution options reuse a QJIT and configure only its selected runtime invocation."""

import json
from dataclasses import FrozenInstanceError

import jax
import jax.numpy as jnp
import numpy as np
import pennylane2 as qp
import pytest

from catalyst import debug_assert, qjit
from catalyst.compiled_functions import CompiledFunction, SharedObjectManager
from catalyst.runtime_options import RuntimeOptions
from catalyst.utils import wrapper


@pytest.fixture
def circuit():
    """A directly wrapped QNode with a result supplied by its real backend."""

    @qjit(capture=True)
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def compiled(angle):
        qp.RX(jnp.sum(angle), wires=0)
        return qp.expval(qp.Z(0))

    return compiled


@pytest.mark.parametrize("tracked_first", [False, True])
def test_cache_reuse(circuit, tmp_path, mocker, tracked_first):
    """Cold and warm tracked calls, normal calls, and changed files share the original cache."""
    capture = mocker.spy(circuit, "capture")
    compile_program = mocker.spy(circuit, "compile")
    first = tmp_path / "first report, λ.json"
    second = tmp_path / "second.json"
    tracked = circuit.with_runtime_options(tracking_file=first)
    assert capture.call_count == compile_program.call_count == 0
    assert circuit.compiled_function is None

    initial = tracked if tracked_first else circuit
    assert np.allclose(initial(0.4), np.cos(0.4))
    artifact = circuit.compiled_function
    if not tracked_first:
        assert np.allclose(tracked(0.6), np.cos(0.6))
    assert np.allclose(circuit(0.7), np.cos(0.7))
    assert np.allclose(circuit.with_runtime_options(tracking_file=second)(0.8), np.cos(0.8))
    assert np.allclose(circuit.with_runtime_options(tracking_file=None)(0.9), np.cos(0.9))
    assert circuit.compiled_function is artifact
    assert capture.call_count == compile_program.call_count == 1
    assert str(first) not in circuit.mlir
    assert str(second) not in circuit.mlir
    assert "tracking_file" not in circuit.mlir
    report = json.loads(first.read_text())
    assert json.loads(second.read_text()) == report
    assert report["num_gates"] == 1
    assert report["num_wires"] == 1
    assert report["total_allocations"] == 1
    assert report["gate_types"] == {"RX": 1}
    assert report["depth"] == 1


def test_runtime_options_immutable(tmp_path):
    """Execution settings retain an immutable text path after normalization."""
    output = tmp_path / "resources.json"
    options = RuntimeOptions(tracking_file=output)
    assert options.tracking_file == str(output)
    with pytest.raises(FrozenInstanceError):
        options.tracking_file = str(tmp_path / "other.json")


def test_promotion_and_recompilation(circuit, tmp_path, mocker):
    """Tracking follows normal argument promotion and signature changes."""
    circuit(jnp.float64(0.5))
    first_artifact = circuit.compiled_function
    capture = mocker.spy(circuit, "capture")
    compile_program = mocker.spy(circuit, "compile")
    tracked = circuit.with_runtime_options(tracking_file=tmp_path / "promoted.json")
    assert np.allclose(tracked(jnp.float32(0.25)), np.cos(0.25))
    assert circuit.compiled_function is first_artifact
    assert capture.call_count == compile_program.call_count == 0

    # A distinct shape creates another specialization in the same QJIT.
    assert np.allclose(
        circuit.with_runtime_options(tracking_file=tmp_path / "new-shape.json")(
            jnp.array([0.25, 0.5])
        ),
        np.cos(0.75),
    )
    assert circuit.compiled_function is not first_artifact
    assert capture.call_count == compile_program.call_count == 1
    new_artifact = circuit.compiled_function
    assert np.allclose(circuit(jnp.array([0.5, 0.75])), np.cos(1.25))
    assert circuit.compiled_function is new_artifact
    assert capture.call_count == compile_program.call_count == 1


def test_static_argument_cache_restoration(tmp_path, mocker):
    """Reopening a cached static specialization resolves its runtime hooks again."""

    @qjit(capture=True, static_argnums=1)
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def compiled(angle, repetitions):
        for _ in range(repetitions):
            qp.RX(angle, wires=0)
        return qp.expval(qp.Z(0))

    capture = mocker.spy(compiled, "capture")
    compile_program = mocker.spy(compiled, "compile")
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    assert np.allclose(compiled.with_runtime_options(tracking_file=first)(0.4, 1), np.cos(0.4))
    artifact = compiled.compiled_function
    assert np.allclose(compiled(0.4, 2), np.cos(0.8))
    assert compiled.compiled_function is not artifact
    assert np.allclose(compiled.with_runtime_options(tracking_file=second)(0.5, 1), np.cos(0.5))
    assert compiled.compiled_function is artifact
    assert capture.call_count == compile_program.call_count == 2
    assert json.loads(first.read_text()) == json.loads(second.read_text())


def test_selected_runtime(circuit, tmp_path, monkeypatch):
    """Configuration uses the loaded program's dependency, independently of current search paths."""
    circuit(0.5)
    monkeypatch.setenv("RUNTIME_LIB_DIR", str(tmp_path / "unrelated-runtime"))
    output = tmp_path / "resources.json"
    assert np.allclose(circuit.with_runtime_options(tracking_file=output)(0.25), np.cos(0.25))
    assert json.loads(output.read_text())["num_gates"] == 1


def test_circuit_parameter_names(tmp_path):
    """Circuit keyword parameters never become invocation settings."""

    @qjit(capture=True)
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def compiled(tracking_file, runtime_options):
        qp.RX(tracking_file + runtime_options, wires=0)
        return qp.expval(qp.Z(0))

    tracked = compiled.with_runtime_options(tracking_file=tmp_path / "resources.json")
    assert np.allclose(tracked(tracking_file=0.2, runtime_options=0.3), np.cos(0.5))
    assert np.allclose(compiled(tracking_file=0.2, runtime_options=0.3), np.cos(0.5))


def test_seeded_shots(tmp_path):
    """Tracking preserves shots, random seeding, and the real backend's samples."""

    @qjit(capture=True, seed=42)
    @qp.set_shots(31)
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def compiled():
        qp.Hadamard(0)
        return qp.sample(wires=0)

    expected = compiled()
    output = tmp_path / "samples.json"
    actual = compiled.with_runtime_options(tracking_file=output)()
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(compiled(), expected)
    assert actual.shape == (31, 1)
    assert set(np.asarray(actual).flatten()) == {0, 1}
    assert json.loads(output.read_text())["num_gates"] == 1


@pytest.mark.parametrize("path", ["", "bad\x00path"])
def test_invalid_path(circuit, path):
    """Reject paths that cannot designate a report before runtime execution."""
    with pytest.raises(ValueError, match="non-empty path without null characters"):
        circuit.with_runtime_options(tracking_file=path)


@pytest.mark.parametrize("path", [23, b"bytes.json"])
def test_invalid_path_type(circuit, path):
    """The developer interface accepts text paths and pathlib-style paths."""
    with pytest.raises(TypeError):
        circuit.with_runtime_options(tracking_file=path)


@pytest.mark.parametrize("nested_qnode", [False, True])
def test_requires_direct_qnode(tmp_path, nested_qnode):
    """Use the same single-QNode structural validation as analyze and estimate."""

    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def qnode():
        return qp.expval(qp.Z(0))

    @qjit(capture=True)
    def compiled():
        return qnode() if nested_qnode else 0

    with pytest.raises(ValueError, match="can only be applied to a qjit'd QNode"):
        compiled.with_runtime_options(tracking_file=tmp_path / "resources.json")
    assert compiled.with_runtime_options()() == (1 if nested_qnode else 0)


def test_async_tracking_rejected(tmp_path, mocker):
    """Reject tracking before compilation without changing ordinary async dispatch."""

    @qjit(capture=True, async_qnodes=True)
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def compiled():
        return qp.expval(qp.Z(0))

    compile_program = mocker.spy(compiled, "jit_compile")
    with pytest.raises(NotImplementedError, match="asynchronous QNodes"):
        compiled.with_runtime_options(tracking_file=tmp_path / "resources.json")
    compile_program.assert_not_called()
    # Exercise normal call dispatch without requiring the platform's optional async runtime.
    mocker.patch.object(compiled, "jit_compile", return_value=False)
    run = mocker.patch.object(compiled, "run", return_value=1)
    assert compiled() == 1
    run.assert_called_once_with((), {}, runtime_options=None)


@pytest.mark.parametrize(
    "node_options",
    [{"remote": True}, {"executor": object()}, {"executor_options": {}}],
)
def test_remote_tracking_rejected(circuit, tmp_path, mocker, node_options):
    """A local setter must never silently configure an executor's separate runtime."""
    dev = qp.Backline(controller=qp.backline.Controller(**node_options), transport="none")
    circuit.original_function.device = dev
    compile_program = mocker.spy(circuit, "jit_compile")
    with pytest.raises(NotImplementedError, match="remote or executor-dispatched"):
        circuit.with_runtime_options(tracking_file=tmp_path / "resources.json")
    compile_program.assert_not_called()
    mocker.patch.object(circuit, "jit_compile", return_value=False)
    run = mocker.patch.object(circuit, "run", return_value=1)
    assert circuit() == 1
    run.assert_called_once_with((), {}, runtime_options=None)


def test_tracking_revalidated(circuit, tmp_path):
    """Mutating a QJIT's compile settings cannot bypass a wrapper's supported scope."""
    tracked = circuit.with_runtime_options(tracking_file=tmp_path / "resources.json")
    circuit.compile_options.async_qnodes = True
    with pytest.raises(NotImplementedError, match="asynchronous QNodes"):
        tracked(0.5)


@pytest.mark.parametrize("transform", [jax.jit, jax.grad])
def test_jax_transform_rejected(circuit, tmp_path, transform):
    """Do not silently drop settings through JAX callbacks or derivative compilation."""
    tracked = circuit.with_runtime_options(tracking_file=tmp_path / "resources.json")
    with pytest.raises(NotImplementedError, match="direct synchronous call"):
        transform(tracked)(0.5)
    assert circuit.compiled_function is None


def test_nested_tracking_rejected(circuit, tmp_path):
    """An inner compiled invocation cannot carry host runtime settings into its caller's IR."""
    tracked = circuit.with_runtime_options(tracking_file=tmp_path / "resources.json")

    @qjit(capture=True)
    def outer(angle):
        return tracked(angle)

    with pytest.raises(NotImplementedError, match="direct synchronous call"):
        outer(0.5)


def test_body_failure_cleanup(tmp_path):
    """A failing native body discards its report and leaves the next invocation usable."""

    @qjit(capture=True)
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def compiled(angle):
        qp.RX(angle, wires=0)
        debug_assert(angle > 0, "body failed")
        return qp.expval(qp.Z(0))

    output = tmp_path / "failed.json"
    with pytest.raises(RuntimeError, match="body failed"):
        compiled.with_runtime_options(tracking_file=output)(-0.5)
    assert not output.exists()
    assert np.allclose(compiled(0.5), np.cos(0.5))
    assert not output.exists()
    assert np.allclose(compiled.with_runtime_options(tracking_file=output)(0.5), np.cos(0.5))
    assert output.exists()


def test_output_failure_cleanup(circuit, tmp_path):
    """Exclusive-creation errors propagate through native translation and clear tracking state."""
    output = tmp_path / "existing.json"
    output.write_text("keep this file")
    with pytest.raises(RuntimeError, match="Error opening file"):
        circuit.with_runtime_options(tracking_file=output)(0.5)
    assert output.read_text() == "keep this file"
    assert np.allclose(circuit(0.5), np.cos(0.5))
    fresh = tmp_path / "fresh.json"
    assert np.allclose(circuit.with_runtime_options(tracking_file=fresh)(0.5), np.cos(0.5))
    assert fresh.exists()


def test_native_configuration_exception(circuit, tmp_path):
    """The generic setup bridge translates a native configuration error."""
    circuit(0.5)
    library = circuit.compiled_function.shared_object.shared_object
    configure = library["__catalyst__rt__set_runtime_options"]
    options = RuntimeOptions(tracking_file=tmp_path / "unused.json").to_native()
    # The prior invocation has torn down its runtime.
    with pytest.raises(RuntimeError, match="before initialization"):
        wrapper.invoke_setup(configure, options)
    assert np.allclose(circuit(0.5), np.cos(0.5))


@pytest.mark.parametrize("failure", [None, "setup", "body", "teardown"])
@pytest.mark.parametrize("direct_context", [False, True])
def test_invocation_lifecycle(mocker, failure, direct_context):
    """Pass generic options to setup and execution status to teardown, preserving failures."""
    events = []

    def step(name, result=None):
        def invoke(*_args):
            events.append(name)
            if name == failure or (failure is not None and name == "teardown"):
                raise RuntimeError(f"{name} failed")
            return result

        return invoke

    manager = object.__new__(SharedObjectManager)
    manager.setup = object()
    manager.teardown = object()
    manager.function = object()
    manager.mem_transfer = object()
    setup = mocker.patch.object(wrapper, "invoke_setup", side_effect=step("setup"))
    mocker.patch.object(wrapper, "wrap", side_effect=step("body", []))
    teardown = mocker.patch.object(wrapper, "invoke_teardown", side_effect=step("teardown"))

    def execute():
        if direct_context:
            with manager as lib:
                assert lib is manager
                return wrapper.wrap(lib.function, (), None, lib.mem_transfer, {})
        return CompiledFunction._exec(
            manager, False, None, {}, runtime_options=RuntimeOptions(tracking_file="report.json")
        )

    if failure is None:
        assert execute() == []
    else:
        with pytest.raises(RuntimeError, match=f"^{failure} failed$"):
            execute()
    expected = ["setup", "body", "teardown"]
    if failure == "setup":
        expected = ["setup", "teardown"]
    assert events == expected
    setup.assert_called_once()
    assert setup.call_args.args[0] is manager.setup
    if direct_context:
        assert setup.call_args.args[1] is None
    else:
        assert setup.call_args.args[1].tracking_file == b"report.json"
    teardown.assert_called_once_with(manager.teardown, failure not in ("setup", "body"))


def test_native_teardown_failure_cleanup(circuit, tmp_path):
    """Native teardown destroys its context even when publishing a report fails."""
    circuit(0.5)
    manager = circuit.compiled_function.shared_object
    output = tmp_path / "no-device.json"
    with pytest.raises(RuntimeError, match="No device was executed"):
        with manager.with_runtime_options(RuntimeOptions(tracking_file=output)):
            pass
    assert not output.exists()
    with pytest.raises(RuntimeError, match="before initialization"):
        wrapper.invoke_setup(
            manager.shared_object["__catalyst__rt__set_runtime_options"],
            RuntimeOptions().to_native(),
        )
    assert np.allclose(circuit(0.5), np.cos(0.5))
