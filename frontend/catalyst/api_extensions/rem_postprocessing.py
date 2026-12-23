# Copyright 2025-2026 Haiqu, Inc.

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
JAX-compilable post-processing helpers for Readout Error Mitigation (REM).

These helpers integrate with the catalyst frontend so ``mitigate_with_rem``
can apply classical post-processing - per-qubit confusion-matrix
calibration, reduced-confusion-matrix construction, and a linear solve -
to the three sample arrays emitted by the ``mitigation.rem`` op after
lowering.

The public entry points are :func:`rem_calibrate`, :func:`rem_apply` and
:func:`rem_check_calibration_matrices`.
"""

from functools import partial, reduce
from typing import Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np


def _bitstrings_for_n_qubits(n_qubits: int) -> jax.Array:
    """All ``2**n_qubits`` bitstrings in MSB-first order, shape (2**n, n_qubits)."""
    n_states = 2**n_qubits
    indices = jnp.arange(n_states, dtype=jnp.int32)
    bit_positions = jnp.arange(n_qubits - 1, -1, -1, dtype=jnp.int32)
    return ((indices[:, None] >> bit_positions[None, :]) & 1).astype(jnp.int32)


def _bitstring_codes(shot_result_array: jax.Array, n_qubits: int) -> jax.Array:
    """Encode each (n_qubits,) bitstring row as an MSB-first integer in [0, 2**n)."""
    powers = 1 << jnp.arange(n_qubits - 1, -1, -1, dtype=jnp.int32)
    return (shot_result_array * powers[None, :]).sum(axis=1).astype(jnp.int32)


def _count_shots_histogram(shot_result_array: jax.Array, n_qubits: int) -> jax.Array:
    """Per-bitstring shot counts over the full ``2**n_qubits`` state space.
    Each shot is encoded as an integer code, one-hot encoded across the
    ``2**n_qubits`` possible bitstrings, then reduced with a sum.
    Uses ``O(n_shots * 2**n_qubits)`` memory; only invoked when
    the dispatcher in :func:`_rem_apply_to_samples` has confirmed that
    ``2**n_qubits <= n_shots``.
    """
    codes = _bitstring_codes(shot_result_array, n_qubits)
    one_hot = jax.nn.one_hot(codes, 2**n_qubits, dtype=jnp.int32)
    return one_hot.sum(axis=0)


def _sort_based_unique(samples: jax.Array, n_qubits: int, n_shots: int):
    """Per-bistring shot counts over ``n_shots`` space. Each unique bistring in
    resulting array has a non-zero count assotiated with it at the same index.
    The resulting array is also sorted by bitstrings.

    Returns tuple ``(sorted_bitstrings, counts_at_first)`` of shapes
    ``(n_shots, n_qubits)`` and ``(n_shots,)``. ``counts_at_first[i] > 0`` iff
    position ``i`` is the first occurrence of a unique bitstring after sorting,
    and the value equals that bitstring's total shot count. The remaining
    ``n_shots - n_unique`` positions are zero-padded to maintain fixed tensor
    dimensions; :func:`_rem_apply_to_samples` pins them to identity in the linear solve.
    """
    powers = 1 << jnp.arange(n_qubits - 1, -1, -1, dtype=jnp.int32)
    codes = (samples * powers[None, :]).sum(axis=1).astype(jnp.int32)  # (n_shots,)

    # Stable sort by code so equal bitstrings land in consecutive positions.
    order = jnp.argsort(codes)
    sorted_codes = codes[order]
    sorted_bitstrings = samples[order]

    # boundaries[i] = True iff i is the first position of a new code run.
    diff = sorted_codes[1:] != sorted_codes[:-1]
    boundaries = jnp.concatenate([jnp.array([True]), diff])

    # segment_id[i] = which run position i belongs to (monotone non-decreasing).
    segment_id = jnp.cumsum(boundaries.astype(jnp.int32)) - 1  # (n_shots,)

    # Run-length per segment via one-hot bincount. The one-hot is (n_shots,
    # n_shots), which is the same order as the (n_shots, n_shots) reduced
    # confusion matrix we'll allocate next - bounded by n_shots, NOT 2**n_qubits.
    one_hot_seg = jax.nn.one_hot(segment_id, n_shots, dtype=jnp.int32)
    counts_per_seg = one_hot_seg.sum(axis=0)  # (n_shots,)

    counts_at_first = jnp.where(boundaries, counts_per_seg[segment_id], 0)
    return sorted_bitstrings, counts_at_first


def _stretch_confusion_matrix(qubit_k_values: jax.Array, confusion_matrix: jax.Array) -> jax.Array:
    """``out[i, j] = confusion_matrix[qubit_k_values[i], qubit_k_values[j]]``.

    Note: The natural ``confusion_matrix[ix_(v, v)]`` form trips catalyst's stricter
    gather lowering, so for binary ``qubit_k_values``the same map is expressed
    as ``M @ C @ M.T`` with a one-hot ``M``. All matmul, no advanced indexing.
    """
    one_hot = jnp.stack([1 - qubit_k_values, qubit_k_values], axis=-1).astype(
        confusion_matrix.dtype
    )
    return one_hot @ confusion_matrix @ one_hot.T


def _invert_2x2(matrix: jax.Array) -> jax.Array:
    """Invert a 2x2 matrix with the closed-form adjugate formula.

    Note: used instead of ``jnp.linalg.inv``, which lowers to a LAPACK call that
    ``pennylane2.grad`` cannot differentiate.
    """
    a, b = matrix[0, 0], matrix[0, 1]
    c, d = matrix[1, 0], matrix[1, 1]
    adjugate = jnp.array([[d, -b], [-c, a]])
    return adjugate / (a * d - b * c)


# Per-measurement-process implementations, called by `rem_calibrate` and
# `rem_apply` below. Each is `@jax.jit`'d so that catalyst emits it as
# a single private `func.func` and the @qjit'd kernel ends up calling each
# one exactly once.
@jax.jit
def _rem_calibrate_samples(zeros_samples: jax.Array, ones_samples: jax.Array) -> jax.Array:
    """Build per-qubit (n_qubits, 2, 2) confusion matrices from calibration samples.

    Step 1 of the REM pipeline: consume the all-zeros and all-ones
    calibration samples emitted by the lowered ``mitigation.rem`` op and
    return the normalized confusion matrices, laid out as described in
    :func:`rem_calibrate`.
    """
    # Column k of the samples is wire k, which is also the index of its confusion matrix.
    zeros = zeros_samples.astype(jnp.float64)
    ones = ones_samples.astype(jnp.float64)
    n_zeros_shots = zeros_samples.shape[0]
    n_ones_shots = ones_samples.shape[0]

    # Column 0: all-zeros calibration. ones_per_qubit[k] = count of '1' on qubit k.
    ones_per_qubit_zerocal = zeros.sum(axis=0)
    zeros_per_qubit_zerocal = n_zeros_shots - ones_per_qubit_zerocal
    col_zero = jnp.stack([zeros_per_qubit_zerocal, ones_per_qubit_zerocal], axis=-1)

    # Column 1: all-ones calibration.
    ones_per_qubit_onecal = ones.sum(axis=0)
    zeros_per_qubit_onecal = n_ones_shots - ones_per_qubit_onecal
    col_one = jnp.stack([zeros_per_qubit_onecal, ones_per_qubit_onecal], axis=-1)

    confusion_matrix = jnp.stack([col_zero, col_one], axis=-1)  # (n_qubits, 2, 2)
    norm = jnp.sum(confusion_matrix, axis=1, keepdims=True)
    return confusion_matrix / norm


@jax.jit
def _rem_calibrate_probs(zeros_probs: jax.Array, ones_probs: jax.Array) -> jax.Array:
    """Build per-qubit (n_qubits, 2, 2) confusion matrices from calibration probs.

    Step 1 of the REM pipeline: consume the all-zeros and all-ones
    calibration probs emitted by the lowered ``mitigation.rem`` op and
    return the normalized confusion matrices, laid out as described in
    :func:`rem_calibrate`.
    """
    n = zeros_probs.shape[0]
    n_qubits = np.log2(n).astype(jnp.uint64)
    total_zeros = jnp.sum(zeros_probs)
    total_ones = jnp.sum(ones_probs)
    # Generate the full array of indices once: [0, 1, ..., 2^n]
    indices = jnp.arange(n, dtype=jnp.uint32)

    def _process_one_bit(carry, bit_position):

        mask = ((indices >> bit_position) & 1).astype(jnp.float64)
        # Calculate FP and TP for this specific bit via 1D dot products
        bit_fp = jnp.dot(mask, zeros_probs)
        bit_tp = jnp.dot(mask, ones_probs)

        return carry, (bit_fp, bit_tp)

    # Wire k is bit (n_qubits - 1 - k) of a bitstring index (wire 0 is the most
    # significant bit), so the bit positions are scanned from the highest one down.
    bit_positions = jnp.asarray(np.arange(n_qubits)[::-1], dtype=jnp.uint32)
    _, (fp, tp) = jax.lax.scan(_process_one_bit, None, bit_positions)

    tn = total_zeros - fp
    fn = total_ones - tp

    # Rows are measured values, columns prepared values: [[tn, fn], [fp, tp]].
    confusion_matrices = jnp.stack(
        [jnp.stack([tn, fn], axis=-1), jnp.stack([fp, tp], axis=-1)], axis=1
    )
    norm = jnp.sum(confusion_matrices, axis=1, keepdims=True)
    return confusion_matrices / norm


@jax.jit
def _rem_calibrate_counts(zeros_counts: jax.Array, ones_counts: jax.Array) -> jax.Array:
    """Build per-qubit (n_qubits, 2, 2) confusion matrices from calibration counts.

    Re-uses `_rem_calibrate_probs`, normalizing counts into the [0, 1] range first.
    Counts are indexed like probs, so the result has the same layout.
    """
    zeros_probs = zeros_counts / zeros_counts.max()
    ones_probs = ones_counts / ones_counts.max()
    return _rem_calibrate_probs(zeros_probs, ones_probs)


@partial(jax.jit, static_argnames=("n_qubits",))
def _rem_apply_to_samples(
    mitigatee_samples: jax.Array,
    confusion_matrices: jax.Array,
    n_qubits: int,
) -> Tuple[jax.Array, jax.Array]:
    """Apply per-qubit confusion matrices to mitigatee samples -> mitigated histogram.

    Step 2 of the REM pipeline. Create a reduced transition matrix from confusion
    matrices and mitigatee measurement results, then solve the linear system to
    obtain mitigated counts histogram. The matrix that  goes into the linear
    solve has size ``K x K`` where ``K`` is either ``2**n_qubits`` or
    the total number of bitstrings, ``n_shots``. The Two strategies are
    wired up here and e smaller-``K`` one is chosen at trace time.
    The math is identical in both paths; only the in memory representation differ.

    Returns ``(unique_bitstrings, mitigated_counts)``: in path A the
    bitstrings enumerate the full ``2**n_qubits`` state space (MSB-first);
    in path B they are the sorted ``n_shots`` rows of the mitigatee
    sampled bitstrings, with ``mitigated_counts[i] != 0`` only for
    first-occurrence rows (other rows are pinned to identity in the solve).
    This results in total size of ``n_shots``, where first ``n_unique_bitstrings``
    of elements have meaningful results, while the rest are zero-padded.
    """
    n_shots = mitigatee_samples.shape[0]

    # ======================================================================
    # Path dispatch (TRACE-TIME branch on Python ints `n_qubits` / `n_shots`).
    # ----------------------------------------------------------------------
    # Path A (full histogram): K = 2**n_qubits. Cheap when n_qubits is small
    # but allocates a (n_shots, 2**n_qubits) one-hot intermediate plus a
    # (2**n_qubits, 2**n_qubits) transition matrix. Used only when
    # 2**n_qubits <= n_shots.
    # Path B: K = n_shots. No 2**n_qubits intermediates
    # anywhere - safe for arbitrarily many qubits. The (n_shots, n_shots)
    # transition matrix bounds memory usage.
    # The path that minimizes K (and thus the dominant O(K**3) solve
    # cost) is chosen.
    # ======================================================================
    if 2**n_qubits <= n_shots:
        unique_bitstrings = _bitstrings_for_n_qubits(n_qubits)
        user_counts = _count_shots_histogram(mitigatee_samples, n_qubits).astype(jnp.float64)
    else:
        unique_bitstrings, raw_counts = _sort_based_unique(mitigatee_samples, n_qubits, n_shots)
        user_counts = raw_counts.astype(jnp.float64)

    # Column k of the bitstrings is wire k, paired with confusion_matrices[k]. With rows
    # measured and columns prepared, transition_probs[i, j] is the probability of measuring
    # bitstring i when bitstring j was prepared. The per-wire factors are multiplied in one
    # wire at a time, so that memory holds one (K, K) product instead of n_qubits factors.
    def _multiply_wire_factor(transition_probs, wire):
        wire_values, confusion_matrix = wire
        return transition_probs * _stretch_confusion_matrix(wire_values, confusion_matrix), None

    k = unique_bitstrings.shape[0]
    transition_probs, _ = jax.lax.scan(
        _multiply_wire_factor,
        jnp.ones((k, k), dtype=confusion_matrices.dtype),
        (unique_bitstrings.T, confusion_matrices),
    )

    # Pin rows/cols for non-counted bitstrings to the identity, so the linear
    # solve sees a well-conditioned reduced system.
    observed = user_counts > 0
    keep_mask = observed[:, None] & observed[None, :]
    identity = jnp.eye(transition_probs.shape[0], dtype=transition_probs.dtype)
    transition_probs = jnp.where(keep_mask, transition_probs, identity)
    transition_probs = transition_probs / jnp.sum(transition_probs, axis=0, keepdims=True)

    mitigated_counts = jnp.linalg.solve(transition_probs, user_counts)
    return unique_bitstrings, mitigated_counts


@partial(jax.jit, static_argnames=("n_qubits",))
def _rem_apply_to_counts(
    mitigatee_counts: jax.Array,
    confusion_matrices: jax.Array,
    n_qubits: int,
) -> jax.Array:
    """Apply per-qubit confusion matrices to user counts -> mitigated histogram.

    Note: for CountsMP, the size is always bounded by 2 ** n, therefore
    the histogram path is always dispatched.

    Note: The mitigated counts are returned as float64 instead of int64, due to
    how linear solve works. Further discretization is possible, but leads to
    loss of precision.

    Create a transition matrix from a kronecker product of confusion
    matrices, then solve the linear system to obtain mitigated counts histogram.

    Returns ``mitigated_counts``, where the
    indices enumerate the full ``2**n_qubits`` state space.
    """
    # List comprehension runs at JAX compile time, when `n_qubits` is static and already known.
    # this is then unrolled, just like `reduce`, no loop is present at runtime.
    # Wire 0 is the first (most significant) Kronecker factor, matching the basis-state index.
    selected = [_invert_2x2(confusion_matrices[i]) for i in range(n_qubits)]  # (n_qubits, 2, 2)
    inv_transition_matrix = reduce(jnp.kron, selected)

    # transition_probs = transition_probs / jnp.sum(transition_probs, axis=0, keepdims=True)
    # Direct matrix-vector product to solve the system, since inverting 2x2 matrices is much faster
    mitigated_counts = jnp.dot(inv_transition_matrix, mitigatee_counts)
    return mitigated_counts


@partial(jax.jit, static_argnames=("n_qubits",))
def _rem_apply_to_probs(
    mitigatee_probs: jax.Array,
    confusion_matrices: jax.Array,
    n_qubits: int,
) -> jax.Array:
    """Apply per-qubit confusion matrices to user probs -> mitigated histogram.

    Note: for ProbsMP, the size is always bounded by 2 ** n, therefore
    the histogram path is always dispatched.

    Create a transition matrix from a kronecker product of confusion
    matrices, then solve the linear system to obtain mitigated probs histogram.

    Returns ``mitigated_probs``, where the
    indices enumerate the full ``2**n_qubits`` state space.
    """
    # List comprehension runs at JAX compile time, when `n_qubits` is static and already known.
    # this is then unrolled, just like `reduce`, no loop is present at runtime.
    # Wire 0 is the first (most significant) Kronecker factor, matching the basis-state index.
    selected = [_invert_2x2(confusion_matrices[i]) for i in range(n_qubits)]  # (n_qubits, 2, 2)
    inv_transition_matrix = reduce(jnp.kron, selected)

    # transition_probs = transition_probs / jnp.sum(transition_probs, axis=0, keepdims=True)
    # Direct matrix-vector product to solve the system, since inverting 2x2 matrices is much faster
    mitigated_probs = jnp.dot(inv_transition_matrix, mitigatee_probs)
    return mitigated_probs


# Public entrypoints. Not `@jax.jit`'d, because they do not add anything to the IR, and instead
# just decide at trace time which jited functions should be used.
def rem_calibrate(mp_kind: str, zeros_result: jax.Array, ones_result: jax.Array) -> jax.Array:
    """Build per-qubit confusion matrices from the results of the calibration circuits.

    Step 1 of the REM pipeline: consume the all-zeros and all-ones calibration results
    emitted by the lowered ``mitigation.rem`` op.

    Conventions shared with :func:`rem_apply`:

    - Wire order: wire ``k`` is column ``k`` of a samples array, and wire 0 is the most
      significant bit of a probs or counts index. This is the ordering of ``qp.sample``,
      ``qp.counts`` and ``qp.probs`` in PennyLane and Catalyst.
    - Confusion matrices have shape ``(n_qubits, 2, 2)``. ``confusion_matrices[k]`` belongs to
      wire ``k``, and ``confusion_matrices[k][i, j]`` is the probability of measuring ``i`` on
      that wire when ``j`` was prepared: rows are measured values, columns are prepared values,
      and each column sums to one.
    - The transition matrix of the measured wires, computed in :func:`rem_apply`,
      is ``kron(confusion_matrices[meas_wires[0]], ..., confusion_matrices[meas_wires[-1]])``,
      so that ``noisy = transition_matrix @ ideal``.

    Args:
        mp_kind (str): measurement process of the results: ``"sample"``, ``"counts"`` or
            ``"probs"``.
        zeros_result (jax.Array): result of the all-zeros calibration circuit: integer samples
            of shape ``(n_shots, n_qubits)``, or counts or probs of shape ``(2**n_qubits,)``.
        ones_result (jax.Array): result of the all-ones calibration circuit, same layout.

    Returns:
        jax.Array: the confusion matrices, of shape ``(n_qubits, 2, 2)``.
    """
    if mp_kind == "sample":
        return _rem_calibrate_samples(zeros_result, ones_result)
    if mp_kind == "counts":
        return _rem_calibrate_counts(zeros_result, ones_result)
    if mp_kind == "probs":
        return _rem_calibrate_probs(zeros_result, ones_result)
    raise ValueError(
        f"Unsupported measurement process {mp_kind!r}: expected 'sample', 'counts' or 'probs'."
    )


def rem_apply(
    mp_kind: str,
    mitigatee_result: jax.Array,
    confusion_matrices: jax.Array,
    meas_wires: Sequence[int],
) -> Union[jax.Array, Tuple[jax.Array, jax.Array]]:
    """Apply per-qubit confusion matrices to the result of the user circuit.

    Step 2 of the REM pipeline. The wire order and the layout of ``confusion_matrices`` are
    described in :func:`rem_calibrate`. ``n_qubits`` is the total number of device qubits (wires).
    There are always as many or more device wires as there are measured wires:
    ``n_qubits >= len(meas_wires)``.

    Args:
        mp_kind (str): measurement process of ``mitigatee_result``: ``"sample"``, ``"counts"``
            or ``"probs"``.
        mitigatee_result (jax.Array): result of the user circuit: integer samples of shape
            ``(n_shots, len(meas_wires))``, or counts or probs of shape ``(2**len(meas_wires),)``.
        confusion_matrices (jax.Array): confusion matrices of shape ``(n_qubits, 2, 2)``, one per
            device wire, as returned by :func:`rem_calibrate`.
        meas_wires (Sequence[int]): list of wires that were measured, in the same order as in the
            MeasurementProcess operation used in the quantum kernel. Must be static.

    Returns:
        For ``"sample"``, the tuple ``(unique_bitstrings, mitigated_counts)`` described in
        :func:`_rem_apply_to_samples`. For ``"counts"`` and ``"probs"``, the mitigated counts
        or probs, of shape ``(2**len(meas_wires),)``.
    """
    n_measured_qubits = len(meas_wires)
    # Skip gather when all device wires are measured in order, the most common case.
    if tuple(meas_wires) != tuple(range(jnp.shape(confusion_matrices)[0])):
        confusion_matrices = jnp.asarray(confusion_matrices)[jnp.asarray(meas_wires)]
    if mp_kind == "sample":
        return _rem_apply_to_samples(mitigatee_result, confusion_matrices, n_measured_qubits)
    if mp_kind == "counts":
        return _rem_apply_to_counts(mitigatee_result, confusion_matrices, n_measured_qubits)
    if mp_kind == "probs":
        return _rem_apply_to_probs(mitigatee_result, confusion_matrices, n_measured_qubits)
    raise ValueError(
        f"Unsupported measurement process {mp_kind!r}: expected 'sample', 'counts' or 'probs'."
    )


def rem_check_calibration_matrices(calibration_matrices: jax.Array, n_wires: int) -> None:
    """Sanity checks for confusion matrices supplied by the user, e.g. cached from a previous run.

    - The shape must be ``(n_wires, 2, 2)``, one matrix per device wire. :func:`rem_apply`
      indexes them by register position, and JAX clamps out-of-range indices without an error,
      so a stack of the wrong size would silently pair wires with the wrong matrices.
    - All entries must be finite, and every matrix must be invertible, since :func:`rem_apply`
      inverts them. A singular matrix gives infinite or NaN results, and under ``qjit``,
      inverting a matrix with NaN entries can crash the process.

    The values are only checked when they are known at trace time, i.e. not when the matrices
    are passed to the ``qjit``-compiled function as an argument.

    Args:
        calibration_matrices (jax.Array): confusion matrices laid out as described in
            :func:`rem_calibrate`.
        n_wires (int): number of device wires.

    Raises:
        ValueError: if the shape is not ``(n_wires, 2, 2)``, or if a matrix has a non-finite
            entry or is singular.
    """
    shape = tuple(jnp.shape(calibration_matrices))
    if shape != (n_wires, 2, 2):
        raise ValueError(
            f"calibration_matrices must have shape ({n_wires}, 2, 2), one confusion matrix per "
            f"device wire, got {shape}."
        )
    if isinstance(calibration_matrices, jax.core.Tracer):
        return
    matrices = np.asarray(calibration_matrices, dtype=float)
    not_finite = [k for k in range(n_wires) if not np.isfinite(matrices[k]).all()]
    if not_finite:
        raise ValueError(
            f"calibration_matrices has NaN or infinite entries for the wires {not_finite}."
        )
    singular = [k for k in range(n_wires) if np.isclose(np.linalg.det(matrices[k]), 0.0)]
    if singular:
        raise ValueError(
            f"calibration_matrices has singular (non-invertible) matrices for the wires {singular}."
        )
