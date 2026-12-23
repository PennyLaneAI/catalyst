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

"""Test program verification routines"""

import platform
from copy import deepcopy
from unittest.mock import patch

import pennylane2 as qp
import pytest
from pennylane2.devices.capabilities import OperatorProperties
from pennylane2.measurements import ExpectationMP, VarianceMP

from catalyst import CompileError, qjit
from catalyst.compiler import get_lib_path
from catalyst.device import get_device_capabilities
from catalyst.device.qjit_device import get_qjit_device_capabilities
from catalyst.device.verification import validate_measurements, verify_operations

LegacyOperator = getattr(qp.operation, "LegacyOperator", None) or qp.operation.Operator

# pylint: disable = unused-argument, unnecessary-lambda-assignment, unnecessary-lambda


def get_custom_device(
    non_differentiable_gates=frozenset(),
    non_differentiable_obs=frozenset(),
    native_gates=frozenset(),
    **kwargs,
):
    """Generate a custom device where certain gates are marked as non-differensiable."""

    lightning_device = qp.device("lightning.qubit", wires=0)

    class CustomDevice(qp.devices.Device):
        """Custom Gate Set Device"""

        name = lightning_device.name
        author = "Tester"

        config = None
        backend_name = "default"
        backend_lib = "default"
        backend_kwargs = {}

        def __init__(self, shots=None, wires=None):
            super().__init__(wires=wires, shots=shots)
            lightning_capabilities = get_device_capabilities(lightning_device, shots=shots)
            custom_capabilities = deepcopy(lightning_capabilities)
            for gate in native_gates:
                custom_capabilities.operations[gate] = OperatorProperties(True, True, True)
            for gate in non_differentiable_gates:
                custom_capabilities.operations[gate].differentiable = False
            for obs in non_differentiable_obs:
                custom_capabilities.observables[obs].differentiable = False
            self.qjit_capabilities = custom_capabilities

        def preprocess(self, execution_config=None):
            """Device preprocessing function."""
            return lightning_device.preprocess(execution_config)

        @staticmethod
        def get_c_interface():
            """Returns a tuple consisting of the device name, and
            the location to the shared object with the C/C++ device implementation.
            """

            system_extension = ".dylib" if platform.system() == "Darwin" else ".so"
            # Borrowing the NullQubit library:
            lib_path = (
                get_lib_path("runtime", "RUNTIME_LIB_DIR") + "/librtd_null_qubit" + system_extension
            )
            return "NullQubit", lib_path

        def execute(self, _circuits, _execution_config):
            """
            Raises: RuntimeError
            """
            raise RuntimeError("QJIT devices cannot execute tapes.")

        def supports_derivatives(self, config, circuit=None):  # pylint: disable=unused-argument
            """Pretend we support any derivatives"""
            return True

    return CustomDevice(**kwargs)


@qp.transform
def null_transform(tape, *args, **kwargs):
    """A null transform that passes on the tape and the null post processing function.
    Used to overwrite transforms in the device preprocess with mocker when we want to
    skip them for testing purproses"""

    return (tape,), lambda x: x[0]


class PauliX2(qp.PauliX):
    """Test operation without the analytic gradient"""

    name = "PauliX2"
    grad_method = "F"

    def __repr__(self):
        return "PauliX2"


@pytest.mark.old_frontend
@patch("catalyst.device.qjit_device.catalyst_decompose", null_transform)
def test_unsupported_ops_raise_an_error():
    """Test that an unsupported op raises an error"""

    class MyOp(LegacyOperator):
        """An unsupported operation"""

        @property
        def name(self):
            """name of MyOp"""
            return "UnsupportedOp"

        def decomposition(self):
            """No decomposition is implemented"""
            raise NotImplementedError()

    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def f(_):
        MyOp(wires=0)
        return qp.expval(qp.PauliX(0))

    with pytest.raises(CompileError, match="UnsupportedOp is not supported"):
        qjit(f, capture=False)(1.2)


class TestObservableValidation:
    """Tests the general validation of observables (independent of gradient method)"""

    @pytest.mark.old_frontend
    def test_unsupported_observable_raises_error(self):
        """Test that including an unsupported observable in a measurement raises an
        error when jitting the circuit"""

        dev = qp.device("lightning.qubit", wires=1)

        @qp.qnode(dev)
        def f():
            qp.RX(1.23, 0)
            return qp.expval(qp.RX(1.2, 0))

        with pytest.raises(CompileError, match="RX.*not supported as an observable"):
            qjit(f, capture=False)()

    @pytest.mark.parametrize(
        "measurements, invalid_op",
        [
            ([qp.expval(qp.X(0))], None),  # single obs
            ([qp.expval(qp.RX(1.2, 0))], "RX"),
            ([qp.var(qp.X(0) @ qp.Y(2))], None),  # prod
            ([qp.var(qp.X(0) @ qp.RY(1.23, 2))], "RY"),
            (
                [qp.var((2 * qp.X(0) @ qp.Y(2)) @ (2 * qp.X(3)) @ qp.Y(1))],
                None,
            ),  # nested prod+sprod
            ([qp.var((2 * qp.X(0) @ qp.Y(2)) @ (2 * qp.RY(1.2, 3)) @ qp.Y(1))], "RY"),
            ([qp.var((2 * qp.X(0) @ qp.RY(1.2, 2)) @ (2 * qp.X(3)) @ qp.Y(1))], "RY"),
            ([qp.var(qp.X(1) + qp.Y(2))], None),  # sum
            ([qp.var(qp.RX(1.23, 1) + qp.Y(2))], "RX"),
            ([qp.expval(2 * qp.Z(1))], None),  # sprod
            ([qp.expval(2 * qp.RZ(1.23, 1))], "RZ"),
            ([qp.expval(qp.Hamiltonian([2, 3], [qp.X(0), qp.Y(1)]))], None),  # hamiltonian
            ([qp.expval(qp.Hamiltonian([2, 3], [qp.X(0), qp.RY(2.3, 1)]))], "RY"),
            ([qp.expval(qp.Hamiltonian([2, 3], [qp.Y(0), PauliX2(1)]))], "PauliX2"),
            ([qp.sample(), qp.expval(qp.X(0))], None),  # with empty sample
            ([qp.sample(), qp.expval(qp.RX(1.2, 0))], "RX"),
            # sample with observable is currently unsupported
            # ([qp.sample(qp.X(0)), qp.expval(qp.X(0))], None),
            # ([qp.sample(qp.RX(1.2, 0)), qp.expval(qp.X(0))], "RX"),
            ([qp.probs(wires=0), qp.var(qp.X(1) + qp.Y(2))], None),  # with probs
            ([qp.probs(wires=0), qp.var(qp.RX(1.23, 1) + qp.Y(2))], "RX"),
            ([qp.counts(), qp.expval(qp.X(0))], None),  # with empty counts
            ([qp.counts(), qp.expval(qp.RX(1.2, 0))], "RX"),
            # counts with observable is currently unsupported
            # ([qp.counts(qp.Y(0)), qp.expval(qp.X(0))], None),  # with counts with observable
            # ([qp.counts(qp.RX(1.23, 0)), qp.expval(qp.X(0))], "RX"),
        ],
    )
    def test_validate_measurements_transform(self, backend, measurements, invalid_op):
        """Test that the validate_measurements transform raises an error (or not) as expected
        for different base observables."""

        dev = qp.device(backend, wires=3)
        qjit_capabilities = get_device_capabilities(dev, shots=2048)

        tape = qp.tape.QuantumScript([], measurements=measurements, shots=2048)

        if invalid_op:
            with pytest.raises(CompileError, match=f"{invalid_op}.*not supported as an observable"):
                validate_measurements(tape, qjit_capabilities, dev.name, tape.shots)
        else:
            validate_measurements(tape, qjit_capabilities, dev.name, tape.shots)

    @pytest.mark.parametrize(
        "obs, obs_type",
        [
            (qp.X(0) @ qp.Y(1), "Prod"),
            (2 * qp.Y(1), "SProd"),
            (qp.Hamiltonian([2, 3], [qp.X(0), qp.Y(1)]), "LinearCombination"),
            (qp.X(0) + 2 * qp.Y(1), "Sum"),
        ],
    )
    def test_arithmetic_ops_validation(self, obs, obs_type, backend):
        """Test that the validate_measurements transform raises an error (or not) as expected
        for different observables composed of other base observables, when the overall observable
        type is supported/unsupported."""

        dev = qp.device(backend, wires=1)
        dev_capabilities = get_device_capabilities(dev, shots=None)
        qjit_capabilities = get_qjit_device_capabilities(dev_capabilities)

        tape = qp.tape.QuantumScript([], measurements=[qp.expval(obs)])

        # all good
        validate_measurements(tape, qjit_capabilities, dev.name, tape.shots)

        del qjit_capabilities.observables[obs_type]
        with pytest.raises(CompileError, match="not supported as an observable"):
            validate_measurements(tape, qjit_capabilities, dev.name, tape.shots)

    def test_non_qjit_observables_raise_error(self, backend):
        """Test that an observable that is supported by the backend according to the
        TOML file, but is not supported by Catalyst, raises an error in validation"""

        dev = qp.device(backend, wires=1)
        dev_capabilities = get_device_capabilities(dev)

        dev_capabilities.observables.update(
            {"PauliX2": OperatorProperties(invertible=True, controllable=True, differentiable=True)}
        )

        qjit_capabilities = get_qjit_device_capabilities(dev_capabilities)

        tape = qp.tape.QuantumScript([], measurements=[qp.expval(PauliX2(0))])

        with pytest.raises(CompileError, match="PauliX2 is not supported as an observable"):
            validate_measurements(tape, qjit_capabilities, dev.name, tape.shots)

    @pytest.mark.parametrize(
        "measurement", [qp.expval(qp.X(0)), qp.var(qp.X(0)), qp.sample(qp.X(0))]
    )
    def test_only_expval_and_var_allow_observables(self, measurement):
        """Test that the validate_measurements transform catches measurements other
        than expval and var that include observables, and raises an error"""

        dev = qp.device("lightning.qubit", wires=1)
        dev_capabilities = get_device_capabilities(dev, shots=None)
        qjit_capabilities = get_qjit_device_capabilities(dev_capabilities)

        tape = qp.tape.QuantumScript([], measurements=[measurement])

        if isinstance(measurement, (ExpectationMP, VarianceMP)):
            validate_measurements(tape, qjit_capabilities, dev.name, tape.shots)
        else:
            with pytest.raises(
                CompileError,
                match="Only expectation value and variance measurements can accept observables",
            ):
                validate_measurements(tape, qjit_capabilities, dev.name, tape.shots)


class TestMeasurementTypeValidation:
    """Test validation of measurement processes versus the a device's supported
    measurement types"""

    @pytest.mark.parametrize(
        "measurement, shots, msg",
        [
            (qp.state(), 100, "Please specify shots=None."),
            (qp.sample(), None, "Please specify a finite number of shots."),
            (qp.expval(qp.X(0)), 100, "is not a supported measurement process"),
            (qp.expval(qp.X(0)), None, "is not a supported measurement process"),
        ],
    )
    def test_validate_measurements_works_on_measurement_processes(self, measurement, shots, msg):
        """Test that the validate_measurements transform raises a CompileError as
        expected for an unsupported MeasurementProcess"""

        dev = qp.device("lightning.qubit", wires=1)
        tape = qp.tape.QuantumScript([], measurements=[measurement])

        qjit_capabilities = get_device_capabilities(dev)
        qjit_capabilities.measurement_processes.pop("ExpectationMP")

        with pytest.raises(CompileError, match=msg):
            validate_measurements(tape, qjit_capabilities, dev.name, shots)

    @pytest.mark.old_frontend
    def test_state_measurements_rejected_with_shots(self):
        """Test that trying to measure a state on a device with finite shots
        raises a CompileError informing the user that shots must be None for
        state based measurements"""

        dev = qp.device("lightning.qubit", wires=1)

        @qp.set_shots(100)
        @qp.qnode(dev)
        def f():
            qp.RX(1.23, 0)
            return qp.state()

        with pytest.raises(CompileError, match="Please specify shots=None."):
            qjit(f, capture=False)()

    @pytest.mark.old_frontend
    @pytest.mark.parametrize("measurement", [qp.sample, qp.counts])
    def test_sample_measurements_rejected_without_shots(self, measurement):
        """Test that trying to take a sample-based measurement on a device
        without shots raises a CompileError informing the user that a
        finite number of shots is needed for sampling"""

        dev = qp.device("lightning.qubit", wires=1)

        @qp.set_shots(None)
        @qp.qnode(dev)
        def f():
            qp.RX(1.23, 0)
            return measurement()

        with pytest.raises(CompileError, match="Please specify a finite number of shots."):
            qjit(f, capture=False)()

    @pytest.mark.old_frontend
    def test_unsupported_measurement_types_rejected(self):
        """Test that trying to use a measurement type that is generally unsupported by
        the device raises a CompileError"""

        dev = qp.device("lightning.qubit", wires=1)

        class MyMeasurement(qp.measurements.SampleMeasurement):
            """A custom measurement (not supported on lightning.qubit)"""

            def __init__(self, obs=None, wires=None):
                super().__init__(obs=obs, wires=wires, eigvals=None)

            def process_samples(self, samples, wire_order, shot_range, bin_size):
                """overwrite ABC method"""
                raise NotImplementedError

            def process_counts(self, counts, wire_order):
                """overwrite ABC method"""
                raise NotImplementedError

        @qp.set_shots(100)
        @qp.qnode(dev)
        def f():
            qp.RX(1.23, 0)
            return MyMeasurement()

        with pytest.raises(CompileError, match="is not a supported measurement process"):
            qjit(f, capture=False)()


@patch("catalyst.device.qjit_device.catalyst_decompose", null_transform)
class TestAdjointMethodVerification:
    """Test the verification of operators and observables when the adjoint diff method
    is used for differentiation"""

    def test_empty_observable(self):
        """Test that taking the adjoint diff of a circuit with an empyt observable with adjoint
        adjoint passes the validation."""

        @qp.qnode(
            get_custom_device(non_differentiable_obs={"PauliX"}, wires=[0]), diff_method="adjoint"
        )
        def f(x):
            qp.RX(x, wires=0)
            return qp.probs()

        qjit(f)(1.2)


class TestDynamicQubitAllocationVerification:
    """Test verify_operations handling of Allocate/Deallocate and qjit capability override."""

    def test_qjit_compatible_devices_enable_dynamic_qubit_management(self, backend):
        """qjit-compatible backends expose Catalyst dynamic allocation even if TOML is false."""
        dev = qp.device(backend, wires=1)
        dev_capabilities = get_device_capabilities(dev)
        qjit_capabilities = get_qjit_device_capabilities(dev_capabilities)

        assert dev_capabilities.qjit_compatible
        assert qjit_capabilities.dynamic_qubit_management

    def test_non_qjit_compatible_devices_keep_toml_dynamic_qubit_flag(self, backend):
        """Do not override dynamic_qubit_management when the backend is not qjit-compatible."""
        dev = qp.device(backend, wires=1)
        dev_capabilities = deepcopy(get_device_capabilities(dev))
        dev_capabilities.qjit_compatible = False
        dev_capabilities.dynamic_qubit_management = False
        qjit_capabilities = get_qjit_device_capabilities(dev_capabilities)

        assert not qjit_capabilities.dynamic_qubit_management

    def test_allocate_and_deallocate_accepted_when_dynamic_qubits_supported(self, backend):
        """Allocate/Deallocate tape ops are allowed when dynamic qubit management is on."""
        qjit_dev = type("QJITDevice", (), {})()
        qjit_dev.original_device = qp.device(backend, wires=1)
        qjit_dev.capabilities = get_qjit_device_capabilities(
            get_device_capabilities(qjit_dev.original_device)
        )
        qjit_dev.capabilities.dynamic_qubit_management = True

        tape = qp.tape.QuantumScript(
            [
                qp.allocation.Allocate(wires=[10], state=qp.allocation.AllocateState.MAGIC_T),
                qp.X(0),
                qp.allocation.Deallocate(wires=[10]),
            ],
            [qp.expval(qp.Z(0))],
        )
        verify_operations(tape, None, qjit_dev)

    def test_allocate_rejected_when_dynamic_qubits_unsupported(self, backend):
        """Allocate is rejected when the qjit device does not support dynamic qubits."""
        qjit_dev = type("QJITDevice", (), {})()
        qjit_dev.original_device = qp.device(backend, wires=1)
        qjit_dev.capabilities = deepcopy(
            get_qjit_device_capabilities(get_device_capabilities(qjit_dev.original_device))
        )
        qjit_dev.capabilities.dynamic_qubit_management = False

        tape = qp.tape.QuantumScript(
            [qp.allocation.Allocate(wires=[10])],
            [qp.expval(qp.Z(0))],
        )
        with pytest.raises(CompileError, match="Dynamic qubit allocation is not supported"):
            verify_operations(tape, None, qjit_dev)


if __name__ == "__main__":
    pytest.main(["-x", __file__])
