# Copyright 2022-2024 Xanadu Quantum Technologies Inc.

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
This module contains public API functions for quantum operators which are not
included in PennyLane, or whose behaviour needs to be adapted for Catalyst.
"""

from typing import List, Optional

import jax
import pennylane2 as qp
from jax.core import get_aval

from catalyst.api_extensions.control_flow import cond
from catalyst.jax_extras import DynamicJaxprTracer, new_inner_tracer
from catalyst.jax_primitives import measure_p, pauli_measure_p
from catalyst.jax_tracer import HybridOp, HybridOpRegion, QRegPromise
from catalyst.tracing.contexts import EvaluationContext


## API ##
def measure(
    wires, reset: Optional[bool] = False, postselect: Optional[int] = None
) -> DynamicJaxprTracer:
    r"""A :func:`qjit` compatible mid-circuit measurement on 1 qubit for PennyLane/Catalyst.

    .. important::

        The :func:`qp.measure() <pennylane2.measure>` function is **not** QJIT
        compatible and :func:`catalyst.measure` from Catalyst should be used instead.

    Args:
        wires (int): The wire the projective measurement applies to.
        reset (Optional[bool]): Whether to reset the wire to the :math:`|0\rangle`
            state after measurement.
        postselect (Optional[int]): Which basis state to postselect after a mid-circuit measurement.

    Returns:
        A JAX tracer for the mid-circuit measurement.

    Raises:
        ValueError: Called outside the tape context.

    .. note::

        To configure the mid-circuit measurement simulation method and postselection
        mode, please see the relevant keyword arguments of the :func:`~.QNode`.

        For more details, check out our
        :doc:`dynamic quantum circuit guide <introduction/dynamic_quantum_circuits>`.

    **Example**

    .. code-block:: python

        import pennylane2 as qp
        from catalyst import qjit, measure

        dev = qp.device("lightning.qubit", wires=2)

        @qjit
        @qp.qnode(dev)
        def circuit(x: float):
            qp.RX(x, wires=0)
            m1 = measure(wires=0)

            qp.RX(m1 * jnp.pi, wires=1)
            m2 = measure(wires=1)

            qp.RZ(m2 * jnp.pi / 2, wires=0)
            return qp.expval(qp.PauliZ(0)), m2

    >>> circuit(0.43)
    [Array(1., dtype=float64), Array(False, dtype=bool)]
    >>> circuit(0.43)
    [Array(-1., dtype=float64), Array(True, dtype=bool)]

    **Example with post-selection**

    .. code-block:: python

        dev = qp.device("lightning.qubit", wires=1)

        @qjit
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            m = measure(0, postselect=1)
            return qp.expval(qp.PauliZ(0))

    >>> circuit()
    Array(-1., dtype=float64)

    **Example with reset**

    .. code-block:: python

        dev = qp.device("lightning.qubit", wires=1)

        @qjit
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            m = measure(0, reset=True)
            return qp.expval(qp.PauliZ(0))

    >>> circuit()
    Array(1., dtype=float64)
    """
    EvaluationContext.check_is_tracing("catalyst.measure can only be used from within @qjit.")
    EvaluationContext.check_is_quantum_tracing(
        "catalyst.measure can only be used from within a qp.qnode."
    )
    cur_trace = EvaluationContext.get_current_trace()
    wires = list(wires) if isinstance(wires, (list, tuple)) else [wires]
    if len(wires) != 1:
        raise TypeError(f"Only one element is supported for the 'wires' parameter, got {wires}.")
    if isinstance(wires[0], jax.Array) and wires[0].shape not in ((), (1,)):
        raise TypeError(
            f"Measure is only supported on 1 qubit, got array of shape {wires[0].shape}."
        )

    # Copy, so wires remain unmodified
    in_classical_tracers = wires.copy()

    if postselect is not None and postselect not in [0, 1]:
        raise TypeError(f"postselect must be '0' or '1', got {postselect}")

    m = new_inner_tracer(cur_trace, get_aval(True))
    MidCircuitMeasure(
        in_classical_tracers=in_classical_tracers,
        out_classical_tracers=[m],
        regions=[],
        reset=reset,
        postselect=postselect,
    )

    # If reset was requested, reset qubit only if the measurement result was 1
    if reset:

        @cond(m)
        def reset_fn():
            qp.PauliX(wires=wires)

        reset_fn()

    return m


def pauli_measure(
    pauli_word: str,
    wires,
    postselect: Optional[int] = None,
) -> DynamicJaxprTracer:
    r"""A :func:`qjit` compatible Pauli-product mid-circuit measurement for PennyLane/Catalyst.

    .. important::

        The :func:`qp.pauli_measure() <pennylane2.pauli_measure>` function is **not** QJIT
        compatible under the legacy tracing pathway; use :func:`catalyst.pauli_measure` instead.

    Args:
        pauli_word (str): The Pauli word (e.g. ``"XZ"``) acting on ``wires``.
        wires (int or list[int]): Wire(s) the Pauli product applies to.
        postselect (Optional[int]): Optional postselection (not yet supported in compilation).

    Returns:
        A JAX tracer for the classical measurement outcome (boolean).

    Raises:
        NotImplementedError: If ``postselect`` is set (not yet plumbed through MLIR).
        ValueError: If the number of wires does not match the Pauli word length.
    """
    EvaluationContext.check_is_tracing("catalyst.pauli_measure can only be used from within @qjit.")
    EvaluationContext.check_is_quantum_tracing(
        "catalyst.pauli_measure can only be used from within a qp.qnode."
    )

    if postselect is not None:
        raise NotImplementedError(
            "Postselection on catalyst.pauli_measure is not supported under qjit."
        )

    cur_trace = EvaluationContext.get_current_trace()
    wires_list = list(wires) if isinstance(wires, (list, tuple)) else [wires]
    if len(pauli_word) != len(wires_list):
        raise ValueError(
            "The number of wires must be equal to the length of the Pauli word, "
            f"got {len(wires_list)} and {len(pauli_word)}."
        )

    in_classical_tracers = wires_list.copy()
    m = new_inner_tracer(cur_trace, get_aval(True))
    MidCircuitPauliMeasure(
        in_classical_tracers=in_classical_tracers,
        out_classical_tracers=[m],
        regions=[],
        pauli_word=pauli_word,
        postselect=postselect,
    )
    return m


## IMPL ##
class MidCircuitMeasure(HybridOp):
    """Operation representing a mid-circuit measurement."""

    binder = measure_p.bind

    # pylint: disable=too-many-arguments
    def __init__(
        self,
        in_classical_tracers,
        out_classical_tracers,
        regions: List[HybridOpRegion],
        reset: bool | None = None,
        postselect: int | None = None,
    ):
        HybridOp.__init__(self, in_classical_tracers, out_classical_tracers, regions)
        self._wires = qp.wires.Wires(in_classical_tracers)
        self.reset = reset
        self.postselect = postselect

    # pylint: disable=too-many-arguments
    def trace_quantum(self, ctx, device, trace, qrp, postselect_mode=None) -> QRegPromise:
        qubit = qrp.extract(self.wires)[0]
        if postselect_mode == "hw-like":
            qubit2 = self.bind_overwrite_classical_tracers(
                trace,
                in_expanded_tracers=[qubit],
                out_expanded_tracers=self.out_classical_tracers,
            )
        else:
            qubit2 = self.bind_overwrite_classical_tracers(
                trace,
                in_expanded_tracers=[qubit],
                out_expanded_tracers=self.out_classical_tracers,
                postselect=self.postselect,
            )
        qrp.insert(self.wires, [qubit2])
        return qrp

    def __hash__(self):
        hsh = super().__hash__()
        return hash(hsh + hash(self.out_classical_tracers[0]))


class MidCircuitPauliMeasure(HybridOp):
    """Operation representing a Pauli-product measurement."""

    binder = pauli_measure_p.bind

    # pylint: disable=too-many-positional-arguments too-many-arguments
    def __init__(
        self,
        in_classical_tracers,
        out_classical_tracers,
        regions: List[HybridOpRegion],
        pauli_word: str,
        postselect: Optional[int] = None,
    ):
        HybridOp.__init__(self, in_classical_tracers, out_classical_tracers, regions)
        self._wires = qp.wires.Wires(in_classical_tracers)
        self.pauli_word = pauli_word
        self.postselect = postselect

    def trace_quantum(self, ctx, device, trace, qrp) -> QRegPromise:
        qubits = qrp.extract(self.wires)
        out_qubits = self.bind_overwrite_classical_tracers(
            trace,
            in_expanded_tracers=qubits,
            out_expanded_tracers=self.out_classical_tracers,
            num_quantum_outs=len(qubits),
            pauli_word=self.pauli_word,
            qubits_len=len(qubits),
        )
        # Normalize to a list: bind_overwrite_classical_tracers returns a single tracer when
        # num_quantum_outs == 1 (for backwards compatibility) and a list otherwise.
        out_qubits_list = [out_qubits] if len(qubits) == 1 else list(out_qubits)
        qrp.insert(self.wires, out_qubits_list)
        return qrp

    def __hash__(self):
        hsh = super().__hash__()
        return hash(hsh + hash(self.out_classical_tracers[0]))
