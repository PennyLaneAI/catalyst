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
"""
Test suite for device preprocessing with program capture.
"""

from functools import partial

import jax
import pennylane2 as qp
import pytest
from pennylane2.devices import NullQubit
from pennylane2.devices.capabilities import (
    DeviceCapabilities,
    ExecutionCondition,
    OperatorProperties,
)
from pennylane2.testing import find_eqns

from catalyst.debug import get_compilation_stage
from catalyst.device.decomposition import measurements_from_counts, measurements_from_samples
from catalyst.from_plxpr import from_plxpr
from catalyst.jax_primitives import quantum_kernel_p
from catalyst.utils.exceptions import CompileError

pytestmark = pytest.mark.usefixtures("use_capture")
from_plxpr_no_warn = partial(from_plxpr, _preprocess_warn=False)


class CapabilitiesDevice(NullQubit):
    """Device class that allows setting capabilities on a per-instance basis."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._capabilities = super().capabilities

    @property
    def capabilities(self) -> DeviceCapabilities:
        """Capabilities."""
        return self._capabilities

    @capabilities.setter
    def capabilities(self, obj: DeviceCapabilities):
        """Capabilities setter."""
        self._capabilities = obj
        self._capabilities.qjit_compatible = True

    @property
    def qjit_capabilities(self):
        """qjit_capabilities alias to capabilities. Used to override Catalyst behaviour
        where it prioritizes the TOML file over device.capabilities."""
        return self._capabilities


def get_pipelines(f, skip_preprocess=False):
    """Utility to get the transform pipelines for a QNode from jaxpr."""
    jaxpr = jax.make_jaxpr(f)()
    cjaxpr = from_plxpr_no_warn(jaxpr, skip_preprocess=skip_preprocess)()
    kernel_eqn = find_eqns(cjaxpr, quantum_kernel_p)[0]
    pipelines = kernel_eqn.params.get("pipelines", None)

    assert pipelines is not None
    return pipelines


class TestGeneralPreprocessing:
    """Tests for general preprocessing."""

    @pytest.mark.parametrize("skip_preprocess", [True, False])
    def test_skip_preprocess(self, skip_preprocess):
        """Test that skip_preprocess=True causes device preprocessing to be skipped."""
        dev = qp.device("null.qubit", wires=4)

        # mcm_method="one-shot" should trigger at least one device preprocessing transform,
        # which is qp.transform(pass_name="dynamic-one-shot")
        @qp.qnode(dev, shots=1, mcm_method="one-shot")
        def f():
            _ = qp.measure(0)
            return qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=skip_preprocess)

        if skip_preprocess:
            assert len(pipelines) == 2
            assert pipelines[0][0] == "main"
            assert pipelines[1][0] == "post-device"
        else:
            assert len(pipelines) == 3
            assert pipelines[0][0] == "main"
            assert pipelines[1][0] == "device"
            assert pipelines[2][0] == "post-device"

    def test_finite_shots_only(self):
        """Test that an error is raised if trying to do an analytic execution with
        a finite-shots-only device."""
        dev = CapabilitiesDevice(wires=4)
        dev.capabilities = DeviceCapabilities(
            observables={"PauliZ": OperatorProperties()},
            measurement_processes={
                "ExpectationMP": [ExecutionCondition.FINITE_SHOTS_ONLY],
                "SampleMP": [ExecutionCondition.FINITE_SHOTS_ONLY],
                "CountsMP": [ExecutionCondition.FINITE_SHOTS_ONLY],
            },
        )

        @qp.qnode(dev, shots=None)
        def f():
            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(f)()
        interpreter = from_plxpr_no_warn(jaxpr, skip_preprocess=False)

        with pytest.raises(CompileError, match="only supports finite shot measurements"):
            _ = interpreter()

    def test_unimplemented_transforms_warning(self):
        """Test that a warning is raised if device preprocessing requires transforms that
        are not yet available as MLIR/xDSL transforms."""
        dev = qp.device("null.qubit", wires=4)

        # Adjoint will cause an unsupported transform to be added to device preprocessing
        @qp.qnode(dev, diff_method="adjoint")
        def f():
            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(f)()
        interpreter = from_plxpr(jaxpr, skip_preprocess=False)

        with pytest.warns(
            UserWarning,
            match="The following device-preprocessing transforms are currently not supported",
        ):
            _ = interpreter()


class TestMCMPreprocessing:
    """Tests for preprocessing related to mid-circuit measurements."""

    @pytest.mark.parametrize("supported_mcm_methods", [[], ["device"]])
    def test_unsupported_one_shot_device(self, supported_mcm_methods):
        """Reject one-shot when the device does not declare support for it."""
        dev = CapabilitiesDevice(wires=1)
        dev.capabilities = DeviceCapabilities(
            measurement_processes={"SampleMP": [ExecutionCondition.FINITE_SHOTS_ONLY]},
            supported_mcm_methods=supported_mcm_methods,
        )

        @qp.qnode(dev, shots=10, mcm_method="one-shot")
        def circuit():
            return qp.sample()

        jaxpr = jax.make_jaxpr(circuit)()
        interpreter = from_plxpr_no_warn(jaxpr, skip_preprocess=False)

        with pytest.raises(ValueError, match="'one-shot' is not supported in the chosen device"):
            interpreter()

    def test_one_shot_analytic_error(self):
        """Test than an error is raised if trying to use mcm_method="one-shot"
        with shots=None."""

        dev = qp.device("null.qubit", wires=4)

        @qp.qnode(dev, shots=None, mcm_method="one-shot")
        def f():
            _ = qp.measure(0)
            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(f)()
        interpreter = from_plxpr_no_warn(jaxpr, skip_preprocess=False)

        with pytest.raises(
            CompileError, match="Cannot use mcm_method='one-shot' with analytic mode"
        ):
            _ = interpreter()

    @pytest.mark.parametrize("mcm_method", ["deferred", "device"])
    def test_unusupported_mcm_method_error(self, mcm_method):
        """Test that an error is raised if an unsupported mcm_method is used."""

        dev = qp.device("null.qubit", wires=4)

        @qp.qnode(dev, shots=None, mcm_method=mcm_method)
        def f():
            _ = qp.measure(0)
            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(f)()
        interpreter = from_plxpr_no_warn(jaxpr, skip_preprocess=False)

        with pytest.raises(CompileError, match=f"mcm_method='{mcm_method}' is not supported"):
            _ = interpreter()

    @pytest.mark.parametrize("postselect_mode", ["hw-like", "pad-invalid-samples"])
    @pytest.mark.parametrize("mcm_method", ["one-shot", "single-branch-statistics", None])
    def test_invalid_postselect_mode_error(self, postselect_mode, mcm_method):
        """Test that an error is raised if postselect_mode other than "fill-shots" or
        None is used."""

        dev = qp.device("null.qubit", wires=4)

        @qp.qnode(dev, shots=1, mcm_method=mcm_method, postselect_mode=postselect_mode)
        def f():
            _ = qp.measure(0)
            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(f)()
        interpreter = from_plxpr_no_warn(jaxpr, skip_preprocess=False)

        with pytest.raises(
            CompileError, match=f"postselect_mode='{postselect_mode} is not supported"
        ):
            _ = interpreter()

    def test_dynamic_one_shot(self):
        """Test that the MLIR dynamic-one-shot transform is added to the pipeline if
        mcm_method="one-shot"."""

        dev = qp.device("null.qubit", wires=4)

        @qp.qnode(dev, shots=1, mcm_method="one-shot")
        def f():
            _ = qp.measure(0)
            return qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=False)
        device_pipeline = pipelines[1][1]
        assert any(t.pass_name == "dynamic-one-shot" for t in device_pipeline)


class TestMeasurementPreprocessing:
    """Tests for preprocessing related to terminal measurements."""

    @staticmethod
    def assert_transform_presence(pipeline, transform, transform_needed, is_empty_transform):
        """Utility function to assert whether a transform is present in the pipeline
        only when necessary."""
        if is_empty_transform:

            def cond_fn(t):
                return t.pass_name == "empty" and t.kwargs["key"] == transform.__name__

        else:

            def cond_fn(t):
                return t.pass_name == transform.pass_name

        has_transform = any(cond_fn(t) for t in pipeline)

        if transform_needed:
            assert has_transform
        else:
            assert not has_transform

    @pytest.mark.parametrize(
        "capabilities,needs_split_non_commuting",
        [
            (
                # Non-commuting observables unsupported
                DeviceCapabilities(
                    non_commuting_observables=False,
                    measurement_processes={"SampleMP": [], "CountsMP": []},
                ),
                True,
            ),
            (  # No observables supported
                DeviceCapabilities(
                    non_commuting_observables=True,
                    observables={},
                    measurement_processes={"SampleMP": [], "CountsMP": []},
                ),
                True,
            ),
            (  # No non-sample/counts observables supported
                DeviceCapabilities(
                    non_commuting_observables=True,
                    observables={
                        "PauliX": OperatorProperties(),
                        "PauliY": OperatorProperties(),
                        "PauliZ": OperatorProperties(),
                        "Hadamard": OperatorProperties(),
                    },
                    measurement_processes={"SampleMP": [], "CountsMP": []},
                ),
                True,
            ),
            (  # Not all named observables supported
                DeviceCapabilities(
                    non_commuting_observables=True,
                    observables={"PauliZ": OperatorProperties()},
                    measurement_processes={"ExpectationMP": [], "SampleMP": [], "CountsMP": []},
                ),
                True,
            ),
            (
                DeviceCapabilities(
                    non_commuting_observables=True,
                    observables={
                        "PauliX": OperatorProperties(),
                        "PauliY": OperatorProperties(),
                        "PauliZ": OperatorProperties(),
                        "Hadamard": OperatorProperties(),
                    },
                    measurement_processes={"ExpectationMP": [], "SampleMP": []},
                ),
                False,
            ),
        ],
    )
    def test_split_non_commuting(self, capabilities, needs_split_non_commuting):
        """Test that split_non_commuting is added to the pipeline when needed."""
        dev = CapabilitiesDevice(wires=4)
        dev.capabilities = capabilities

        @qp.qnode(dev, shots=1)
        def f():
            qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=False)
        device_pipeline = pipelines[1][1]
        self.assert_transform_presence(
            device_pipeline,
            transform=qp.transforms.split_non_commuting,
            transform_needed=needs_split_non_commuting,
            is_empty_transform=True,
        )

    @pytest.mark.parametrize(
        "split_non_commuting_present,sum_supported,needs_split_to_single_terms",
        [(True, False, False), (True, True, False), (False, True, False), (False, False, True)],
    )
    def test_split_to_single_terms(
        self, split_non_commuting_present, sum_supported, needs_split_to_single_terms
    ):
        """Test that split_to_single_terms is added to the pipeline when needed."""
        observables = {
            "PauliX": OperatorProperties(),
            "PauliY": OperatorProperties(),
            "PauliZ": OperatorProperties(),
            "Hadamard": OperatorProperties(),
        }
        if sum_supported:
            observables["Sum"] = OperatorProperties()

        dev = CapabilitiesDevice(wires=4)
        dev.capabilities = DeviceCapabilities(
            non_commuting_observables=not split_non_commuting_present,
            observables=observables,
            measurement_processes={"ExpectationMP": [], "SampleMP": [], "CountsMP": []},
        )

        @qp.qnode(dev, shots=1)
        def f():
            qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=False)
        device_pipeline = pipelines[1][1]
        self.assert_transform_presence(
            device_pipeline,
            transform=qp.transforms.split_to_single_terms,
            transform_needed=needs_split_to_single_terms,
            is_empty_transform=False,
        )

    @pytest.mark.parametrize("only_samples_supported", [True, False])
    def test_measurements_from_samples(self, only_samples_supported):
        """Test that measurements_from_samples is added to the pipeline when needed."""
        measurements = {"SampleMP": []}
        if not only_samples_supported:
            measurements["ExpectationMP"] = []

        dev = CapabilitiesDevice(wires=4)
        dev.capabilities = DeviceCapabilities(
            observables={
                "PauliX": OperatorProperties(),
                "PauliY": OperatorProperties(),
                "PauliZ": OperatorProperties(),
                "Hadamard": OperatorProperties(),
            },
            measurement_processes=measurements,
        )

        @qp.qnode(dev, shots=1)
        def f():
            qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=False)
        device_pipeline = pipelines[1][1]
        self.assert_transform_presence(
            device_pipeline,
            transform=measurements_from_samples,
            transform_needed=only_samples_supported,
            is_empty_transform=True,
        )

    @pytest.mark.parametrize("only_counts_supported", [True, False])
    def test_measurements_from_counts(self, only_counts_supported):
        """Test that measurements_from_counts is added to the pipeline when needed."""
        measurements = {"CountsMP": []}
        if not only_counts_supported:
            measurements["SampleMP"] = []

        dev = CapabilitiesDevice(wires=4)
        dev.capabilities = DeviceCapabilities(
            observables={
                "PauliX": OperatorProperties(),
                "PauliY": OperatorProperties(),
                "PauliZ": OperatorProperties(),
                "Hadamard": OperatorProperties(),
            },
            measurement_processes=measurements,
        )

        @qp.qnode(dev, shots=1)
        def f():
            qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=False)
        device_pipeline = pipelines[1][1]
        self.assert_transform_presence(
            device_pipeline,
            transform=measurements_from_counts,
            transform_needed=only_counts_supported,
            is_empty_transform=True,
        )

    def test_unsupported_samples_counts_observables_error(self):
        """Test that an error is raised if a device doesn't support any observables,
        samples, or counts."""

        dev = CapabilitiesDevice(wires=4)
        dev.capabilities = DeviceCapabilities(observables={}, measurement_processes={})

        @qp.qnode(dev, shots=1)
        def f():
            qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(f)()
        interpreter = from_plxpr_no_warn(jaxpr, skip_preprocess=False)

        with pytest.raises(CompileError, match="does not support observables or samples/counts"):
            _ = interpreter()

    @pytest.mark.parametrize(
        "supported_obs,expected_pass",
        [
            (["PauliX", "PauliZ"], "diagonalize-final-measurements"),
            (["PauliX", "PauliY", "Hadamard"], "empty"),
            (["PauliX", "PauliY", "PauliZ", "Hadamard"], None),
        ],
    )
    def test_diagonalize_measurements(self, supported_obs, expected_pass):
        """Test that diagonalize_measurements is added to the pipeline when needed."""

        dev = CapabilitiesDevice(wires=4)
        dev.capabilities = DeviceCapabilities(
            observables={obs: OperatorProperties() for obs in supported_obs},
            measurement_processes={"ExpectationMP": [], "SampleMP": []},
        )

        @qp.qnode(dev, shots=1)
        def f():
            qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=False)
        device_pipeline = pipelines[1][1]
        diagonalization = next(
            (
                t
                for t in device_pipeline
                if t.pass_name == "diagonalize-final-measurements"
                or t.kwargs.get("key") == "diagonalize_measurements"
            ),
            None,
        )
        assert (diagonalization.pass_name if diagonalization else None) == expected_pass
        if expected_pass == "diagonalize-final-measurements":
            assert set(diagonalization.kwargs["device_observables"]) == set(supported_obs)

    @pytest.mark.parametrize(
        "supports_product,allows_overlap,sample_wire,rotations",
        [
            pytest.param(True, True, 2, 2, id="compatible"),
            pytest.param(True, True, 0, 0, id="conflicting-basis"),
            pytest.param(True, False, 2, 0, id="overlap-unsupported"),
            pytest.param(False, True, 2, 0, id="product-unsupported"),
        ],
    )
    def test_diagonalize_terminal_measurements(
        self, supports_product, allows_overlap, sample_wire, rotations, monkeypatch, tmp_path
    ):
        """A compatible group shares its basis rotations before the first readout."""
        monkeypatch.chdir(tmp_path)
        dev = CapabilitiesDevice(wires=3)
        observables = {"PauliZ": OperatorProperties()}
        if supports_product:
            observables["Prod"] = OperatorProperties()
        dev.capabilities = DeviceCapabilities(
            operations={"Hadamard": OperatorProperties()},
            observables=observables,
            overlapping_observables=allows_overlap,
            measurement_processes={"ExpectationMP": [], "VarianceMP": [], "SampleMP": []},
        )

        @qp.qjit(keep_intermediate=True)
        @qp.qnode(dev, shots=10)
        def circuit():
            return (
                qp.sample(wires=[sample_wire]),
                qp.expval(qp.X(0) @ qp.Z(2)),
                qp.var(qp.X(0)),
                qp.expval(qp.X(1)),
            )

        circuit()
        ir = get_compilation_stage(circuit, "QuantumCompilationStage")
        assert ("PauliX]" not in ir) == bool(rotations)
        assert ir.count('quantum.custom "Hadamard"') == rotations
        if rotations:
            assert ir.rindex('quantum.custom "Hadamard"') < ir.index("quantum.sample ")


class TestOperationPreprocessing:
    """Tests for preprocessing related to operations."""

    def test_validation_transforms(self):
        """Test that transforms for validating operations and measurements are
        added to the pipeline."""
        dev = qp.device("null.qubit", wires=4)

        @qp.qnode(dev)
        def f():
            return qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=False)
        device_pipeline = pipelines[1][1]
        assert any(
            t.pass_name == "empty" and t.kwargs["key"] == "verify_operations"
            for t in device_pipeline
        )
        assert any(
            t.pass_name == "empty" and t.kwargs["key"] == "validate_measurements"
            for t in device_pipeline
        )


class TestGradientPreprocessing:
    """Tests for preprocessing related to gradients."""

    @pytest.mark.parametrize("diff_method", ["adjoint", "parameter-shift", None])
    def test_gradient_obs_validation(self, diff_method):
        """Test that a transform for validating return types is added to the pipeline
        if gradients are requested."""
        dev = qp.device("lightning.qubit", wires=4)

        @qp.qnode(dev, diff_method=diff_method)
        def f():
            return qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=False)
        device_pipeline = pipelines[1][1]

        if diff_method is not None:
            assert any(
                t.pass_name == "empty" and t.kwargs["key"] == "verify_no_state_variance_returns"
                for t in device_pipeline
            )
        else:
            assert not any(
                t.pass_name == "empty" and t.kwargs["key"] == "verify_no_state_variance_returns"
                for t in device_pipeline
            )

    @pytest.mark.parametrize("diff_method", ["adjoint", "parameter-shift", None])
    def test_adjoint_with_shots_error(self, diff_method):
        """Test that an error is raised if diff_method="adjoint" with finite shots."""
        dev = qp.device("lightning.qubit", wires=4)

        @qp.qnode(dev, diff_method=diff_method, shots=1)
        def f():
            return qp.expval(qp.Z(0))

        jaxpr = jax.make_jaxpr(f)()
        interpreter = from_plxpr_no_warn(jaxpr, skip_preprocess=False)

        if diff_method == "adjoint":
            with pytest.raises(
                CompileError, match="Cannot use diff_method='adjoint' with finite shots"
            ):
                _ = interpreter()
        else:
            _ = interpreter()

    @pytest.mark.parametrize("diff_method", ["adjoint", "parameter-shift", None])
    def test_parameter_shift_validation(self, diff_method):
        """Test that a transform for validating observables is added to the pipeline
        if diff_method="parameter-shift"."""
        dev = qp.device("lightning.qubit", wires=4)

        @qp.qnode(dev, diff_method=diff_method)
        def f():
            return qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=False)
        device_pipeline = pipelines[1][1]

        if diff_method == "adjoint":
            assert any(
                t.pass_name == "empty" and t.kwargs["key"] == "validate_observables_adjoint_diff"
                for t in device_pipeline
            )
        else:
            assert not any(
                t.pass_name == "empty" and t.kwargs["key"] == "validate_observables_adjoint_diff"
                for t in device_pipeline
            )

    @pytest.mark.parametrize("diff_method", ["adjoint", "parameter-shift", None])
    def test_adjoint_validation(self, diff_method):
        """Test that a transform for validating observables is added to the pipeline
        if diff_method="adjoint"."""
        dev = qp.device("lightning.qubit", wires=4)

        @qp.qnode(dev, diff_method=diff_method)
        def f():
            return qp.expval(qp.Z(0))

        pipelines = get_pipelines(f, skip_preprocess=False)
        device_pipeline = pipelines[1][1]

        if diff_method == "parameter-shift":
            assert any(
                t.pass_name == "empty" and t.kwargs["key"] == "validate_observables_parameter_shift"
                for t in device_pipeline
            )
        else:
            assert not any(
                t.pass_name == "empty" and t.kwargs["key"] == "validate_observables_parameter_shift"
                for t in device_pipeline
            )


class TestGatesetPreprocessing:
    """Tests for preprocessing related to invoking `graph-decomposition` pass with target gateset
    as described by dveice TOML file."""

    def test_gateset_obs_validation(self):
        """Tests that the transforms for graph decomposition are added to the pipeline"""
        dev = qp.device("null.qubit", wires=4)

        @qp.qnode(dev)
        def f():
            return qp.expval(qp.Z(0))

        device_pipelines = get_pipelines(f, skip_preprocess=False)[1][1]

        # `graph-decomposition` must exist in the device pipeline
        assert any(t.pass_name == "graph-decomposition" for t in device_pipelines)

    def test_gateset_matches_device_capabilities(self):
        """Test that device operations and their C/Adjoint expansions are in the
        graph-decomposition gate_set."""
        dev = CapabilitiesDevice(wires=4)
        dev.capabilities = DeviceCapabilities(
            operations={
                "PauliX": OperatorProperties(invertible=False, controllable=False),
                "PauliY": OperatorProperties(invertible=False, controllable=True),
                "PauliZ": OperatorProperties(invertible=True, controllable=False),
                "Hadamard": OperatorProperties(invertible=True, controllable=True),
            },
            measurement_processes={"ExpectationMP": [], "SampleMP": [], "CountsMP": []},
        )

        @qp.qnode(dev, shots=1)
        def f():
            qp.expval(qp.Z(0))

        device_pipelines = get_pipelines(f, skip_preprocess=False)[1][1]
        gate_set = next(
            t.kwargs["gate_set"] for t in device_pipelines if t.pass_name == "graph-decomposition"
        )

        assert (
            "PauliX" in gate_set
            and "Adjoint(PauliX)" not in gate_set
            and "C(PauliX)" not in gate_set
        )
        assert (
            "PauliY" in gate_set and "Adjoint(PauliY)" not in gate_set and "C(PauliY)" in gate_set
        )
        assert (
            "PauliZ" in gate_set and "Adjoint(PauliZ)" in gate_set and "C(PauliZ)" not in gate_set
        )
        assert (
            "Hadamard" in gate_set and "Adjoint(Hadamard)" in gate_set and "C(Hadamard)" in gate_set
        )


class TestIntegration:
    """Integration tests for device preprocessing with program capture."""

    @pytest.mark.parametrize("skip_preprocess", [True, False, None])
    def test_qjit_skip_preprocess(self, skip_preprocess, recwarn):
        """Test that device preprocessing is added to the pass pipeline only if requested."""
        qjit_args = {"target": "mlir", "capture": True}
        if skip_preprocess is not None:
            qjit_args["skip_preprocess"] = skip_preprocess

        dev = qp.device("null.qubit", wires=4)

        @qp.transforms.merge_rotations
        @qp.qnode(dev, shots=1, mcm_method="one-shot", diff_method="parameter-shift")
        def f1():
            _ = qp.measure(0)
            return qp.expval(qp.Z(0))

        @qp.transforms.cancel_inverses
        @qp.qnode(dev, shots=None, diff_method="adjoint")
        def f2():
            return qp.expval(qp.Z(0))

        @qp.qjit(**qjit_args)
        def workflow():
            return f1() + f2()

        cjaxpr = workflow.jaxpr
        f1_pipelines = None
        f2_pipelines = None
        for eqn in find_eqns(cjaxpr, quantum_kernel_p):
            if eqn.params["qnode"].__name__ == "f1":
                f1_pipelines = eqn.params["pipelines"]
            elif eqn.params["qnode"].__name__ == "f2":
                f2_pipelines = eqn.params["pipelines"]

        assert f1_pipelines
        assert f2_pipelines

        assert f1_pipelines[0][1][0].pass_name == "merge-rotations"
        assert f2_pipelines[0][1][0].pass_name == "cancel-inverses"

        if skip_preprocess:
            assert len(f1_pipelines) == 2
            assert len(f2_pipelines) == 2
            assert len(recwarn) == 0
        else:
            assert len(f1_pipelines) > 1
            assert len(f2_pipelines) > 1

            f1_device_pipeline = f1_pipelines[1][1]
            f2_device_pipeline = f2_pipelines[1][1]

            assert any(t.pass_name == "dynamic-one-shot" for t in f1_device_pipeline)
            assert any(
                t.pass_name == "empty" and t.kwargs["key"] == "verify_no_state_variance_returns"
                for t in f1_device_pipeline
            )
            assert any(
                t.pass_name == "empty" and t.kwargs["key"] == "validate_observables_parameter_shift"
                for t in f1_device_pipeline
            )

            assert any(
                t.pass_name == "empty" and t.kwargs["key"] == "verify_no_state_variance_returns"
                for t in f2_device_pipeline
            )
            assert any(
                t.pass_name == "empty" and t.kwargs["key"] == "validate_observables_adjoint_diff"
                for t in f2_device_pipeline
            )

            # 2 warnings for 2 QNodes
            assert len(recwarn) == 2
            for _ in range(2):
                w = recwarn.pop()
                assert w.category == UserWarning
                assert (
                    "The following device-preprocessing transforms are currently not supported"
                    in str(w.message)
                )

    def test_insertion_of_device_and_post_device_transforms(self):
        """
        Integration test that checks for modification of the IR caused by
        insertion of device and post-device transforms.
        """

        dev = CapabilitiesDevice(wires=2)
        dev.capabilities = DeviceCapabilities(
            operations={"Hadamard": OperatorProperties()},
            non_commuting_observables=True,
            observables={
                "PauliX": OperatorProperties(),
                "PauliY": OperatorProperties(),
                "PauliZ": OperatorProperties(),
                "Hadamard": OperatorProperties(),
            },
            measurement_processes={"ExpectationMP": [], "SampleMP": [], "CountsMP": []},
        )

        # Device Preprocessing should perform split to single terms
        @qp.qjit(capture=True)
        @qp.qnode(dev)
        def circuit(x):
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=0)
            return qp.expval(qp.sum(qp.H(0), qp.Z(1)))

        # This is the expected approach to insert a post-device transform into the pipeline
        circuit.original_function._post_device_pipeline = qp.CompilePipeline(
            qp.transforms.cancel_inverses
        )

        # JIT compile the circuit
        _ = circuit(0.1)

        # cancel_inverses (device)
        assert "Hadamard" in circuit.mlir
        assert "Hadamard" not in circuit.mlir_opt

        # split_to_single_terms (post-device)
        assert "hamiltonian" in circuit.mlir
        assert "Hamiltonian" not in circuit.mlir_opt


if __name__ == "__main__":
    pytest.main(["-x", __file__])
