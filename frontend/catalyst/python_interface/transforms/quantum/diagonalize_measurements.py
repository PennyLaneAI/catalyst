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
"""This file contains the implementation of the diagonalize_final_measurements transform,
written using xDSL.


Known Limitations
-----------------
  * Only observables PauliX, PauliY, PauliZ, Hadamard and Identity are currently supported when
    using this transform (but these are also the only observables currently supported in the
    Quantum dialect as NamedObservable).
  * Unlike the current tape-based implementation of the transform, conversion to measurements
    based on eigvals and wires (rather than the PauliZ observable) is not currently supported.
    If `eigvals=True` is passed to the current pass, an error will be raised.
"""

from collections import defaultdict
from itertools import takewhile

from pennylane2.exceptions import CompileError
from pennylane2.ops import Hadamard, PauliX, PauliY
from xdsl import context, passes
from xdsl.dialects import arith, builtin, func
from xdsl.rewriter import InsertPoint, Rewriter

from catalyst.python_interface.dialects.quantum import (
    ComputationalBasisOp,
    CountsOp,
    CustomOp,
    DeallocQubitOp,
    ExpvalOp,
    ExtractOp,
    GlobalPhaseOp,
    HermitianOp,
    InsertOp,
    MultiRZOp,
    NamedObservable,
    NamedObservableAttr,
    NamedObsOp,
    ProbsOp,
    QubitUnitaryOp,
    SampleOp,
    TensorOp,
    TerminalMeasurementOp,
    VarianceOp,
)
from catalyst.python_interface.pass_api import compiler_transform

_default_supported_obs = {"PauliZ", "Identity"}


_basis_gates = {
    op.name: [(gate.name, gate.data) for gate in op.diagonalizing_gates()]
    for op in (PauliX(0), PauliY(0), Hadamard(0))
}


def _have_compatible_bases(op) -> bool:
    """Check qubit-wise commutativity, requiring disjoint readouts for Hermitians."""
    bases = defaultdict(set)
    full_register = False
    has_hermitian = False
    overlap = False
    for inner in op.walk():
        if isinstance(inner, NamedObsOp):
            qubits, basis = (inner.qubit,), inner.type.data.value
        elif isinstance(inner, ComputationalBasisOp):
            full_register |= inner.qreg is not None
            qubits, basis = inner.qubits, "PauliZ"
        elif isinstance(inner, HermitianOp):
            has_hermitian = True
            qubits, basis = inner.qubits, "Hermitian"
        else:
            continue
        for qubit in qubits:
            seen = bases[qubit]
            overlap |= bool(seen)
            seen.add(basis)

    if has_hermitian:
        return not overlap and not (full_register and bases)
    if full_register:
        return all(seen <= _default_supported_obs for seen in bases.values())
    return all(len(seen - {"Identity"}) <= 1 for seen in bases.values())


def _prepare_device_readouts(op, rotations, device_observables, allow_overlap):
    """Check that the group can run in one device basis before moving any extractions."""
    readouts = [inner for inner in op.walk() if isinstance(inner, TerminalMeasurementOp)]
    if not readouts:
        return False

    first = readouts[0]
    block = first.parent_block()
    measured = set()
    for readout in readouts:
        obs = readout.obs.owner
        if readout.parent is not block or obs.parent is not block:
            return False
        if isinstance(readout, (CountsOp, ProbsOp, SampleOp)):
            if not isinstance(obs, ComputationalBasisOp) or obs.qreg:
                return False
            wires = obs.qubits
        elif isinstance(readout, (ExpvalOp, VarianceOp)) and isinstance(obs, NamedObsOp):
            wires = (obs.qubit,)
        elif (
            isinstance(readout, (ExpvalOp, VarianceOp))
            and isinstance(obs, TensorOp)
            and "Prod" in device_observables
            and all(isinstance(t.owner, NamedObsOp) and t.owner.parent is block for t in obs.terms)
        ):
            wires = tuple(t.owner.qubit for t in obs.terms)
        else:
            return False
        if not allow_overlap:
            if not measured.isdisjoint(wires):
                return False
            measured.update(wires)

    # Distinct runtime wire indices can alias, even within a single tensor product.
    if not (len(readouts) == 1 and isinstance(first.obs.owner, NamedObsOp)) and any(
        isinstance(inner, (ExtractOp, InsertOp)) and inner.idx is not None for inner in op.walk()
    ):
        return False

    before_readout = set(takewhile(lambda inner: inner is not first, block.ops))
    late_extracts = []
    for qubit in rotations:
        if any(
            use.operation.parent is not block
            or not isinstance(
                use.operation, (NamedObsOp, ComputationalBasisOp, InsertOp, DeallocQubitOp)
            )
            for use in qubit.uses
        ):
            return False
        owner = qubit.owner
        if owner in before_readout:
            continue
        if not (
            isinstance(owner, ExtractOp)
            and owner.parent is block
            and owner.idx_attr is not None
            and owner.qreg.owner in before_readout
        ):
            return False
        late_extracts.append(owner)

    for extract in late_extracts:
        block.detach_op(extract)
        block.insert_op_before(extract, first)
    return True


def _rotate_observables(qubit, observables, insert_point):
    """Rotate a wire once and measure every occurrence of its observable in the Z basis."""
    rotated = qubit
    for name, angles in _basis_gates[observables[0].type.data]:
        params = [
            arith.ConstantOp(builtin.FloatAttr(angle, builtin.Float64Type())) for angle in angles
        ]
        gate = CustomOp(in_qubits=rotated, gate_name=name, params=[p.result for p in params])
        Rewriter.insert_op([*params, gate], insert_point)
        rotated = gate.out_qubits[0]

    # Register insertions and deallocations must also use the rotated qubit.
    qubit.replace_uses_with_if(
        rotated,
        lambda use: not isinstance(
            use.operation, (CustomOp, GlobalPhaseOp, MultiRZOp, QubitUnitaryOp)
        ),
    )
    for obs in observables:
        Rewriter.replace_op(obs, NamedObsOp(rotated, NamedObservableAttr(NamedObservable.PauliZ)))


class DiagonalizeFinalMeasurementsPass(passes.ModulePass):
    """Pass for diagonalizing final measurements."""

    name = "diagonalize-final-measurements"

    def __init__(self, **options):
        """Initialize the pass with the supported observable bases.

        Args:
            **options: Arbitrary keyword arguments.
                supported_base_obs (tuple[str], optional): The observable bases
                    to support. Must be a subset of the allowed base observables
                    (e.g., 'PauliX', 'PauliY', 'PauliZ', 'Hadamard', 'Identity').
                    Defaults to `_default_supported_obs`.
                to_eigvals (bool, optional): Whether to convert to eigenvalues.
                    Currently, only `False` is supported. Defaults to `False`.
                device_observables (tuple[str], optional): Advertised observables when
                    run as device preprocessing. Only compatible readout groups are transformed.
                allow_overlap (bool, optional): Whether device readouts may share wires.

        Raises:
            ValueError: If `supported_base_obs` contains an unknown named observable.
            ValueError: If `to_eigvals` is set to `True`.
        """
        supported = options.get("supported_base_obs", ())
        if not isinstance(supported, tuple) or not set(NamedObservable).issuperset(supported):
            raise ValueError(
                "Supported base observables must be a subset of (PauliX, PauliY, PauliZ, Hadamard, "
                f"and Identity) passed as a tuple[str], but received {supported}"
            )
        if options.get("to_eigvals", False) is not False:
            raise ValueError("Only to_eigvals = False is supported.")
        self.device_observables = options.get("device_observables")
        self.allow_overlap = options.get("allow_overlap", True)
        self.supported_base_obs = _default_supported_obs.union(
            supported, self.device_observables or ()
        )

    def apply(self, _ctx: context.Context, op: builtin.ModuleOp) -> None:
        """Apply the diagonalize final measurements pass."""
        for node in op.walk():
            if not isinstance(node, func.FuncOp) or "quantum.node" not in node.attributes:
                continue
            rotations = defaultdict(list)
            for obs in node.walk():
                if isinstance(obs, NamedObsOp) and obs.type.data not in self.supported_base_obs:
                    rotations[obs.qubit].append(obs)

            automatic = self.device_observables is not None
            if automatic and not rotations:
                continue
            if not _have_compatible_bases(node):
                if automatic:
                    continue
                raise CompileError(
                    "Observables are not qubit-wise commuting. Please apply the "
                    "`split-non-commuting` pass first."
                )
            if automatic and not _prepare_device_readouts(
                node, rotations, self.device_observables, self.allow_overlap
            ):
                continue
            for qubit, observables in rotations.items():
                point = (
                    InsertPoint.after(qubit.owner)
                    if automatic
                    else InsertPoint.before(observables[0])
                )
                _rotate_observables(qubit, observables, point)


diagonalize_final_measurements_pass = compiler_transform(DiagonalizeFinalMeasurementsPass)
