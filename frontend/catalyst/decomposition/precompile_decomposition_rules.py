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

"""Utilities for AOT compiling PennyLane's decomposition rules to MLIR Bytecode."""

import json
from pathlib import Path
from typing import Any, Callable

import pennylane2 as qp

from catalyst.compiler import _quantum_opt
from catalyst.decomposition.capture_session import (
    DecompositionScope,
    OpDecompRequest,
    collect_decomposition_roots,
)
from catalyst.decomposition.modifier_state import ModifierState
from catalyst.decomposition.precompiled_rule_loading import (
    ManifestEntries,
    get_bytecode_hash,
    get_rule_entry,
)
from catalyst.decomposition.rule_compilation import _capture_rule_module
from catalyst.utils.runtime_environment import (
    PRECOMPILED_BYTECODE_PATH,
    get_precompiled_manifest_path,
)

PRECOMPILATION_MODIFIERS = (
    ModifierState(),
    ModifierState(adjoint=True),
)


def precompile_decomp_rules(_decomp_file_path: str | Path = PRECOMPILED_BYTECODE_PATH) -> None:
    """Compile PennyLane built-in decomposition rules to MLIR Bytecode.

    Args:
        decomp_file_path (Path): path to compile rules to.
    """
    scope = DecompositionScope()

    for abstract_ops in qp.decomposition.signature_registry().values():
        for op in abstract_ops:
            for modifier_state in PRECOMPILATION_MODIFIERS:
                scope.record_root(OpDecompRequest.from_operation(op, modifier_state))

    precompile_decomp_scope(scope, _decomp_file_path)


def precompile_circuit_decomp_rules(
    output_path: str | Path, circuit: Callable, *args: Any, **kwargs: Any
) -> None:
    """Precompile every decomposition rule reachable from the gates used in a circuit.

    The circuit is traced (but not compiled) with program capture to discover the gates it
    applies, along with any adjoint/control modifiers. All decomposition rules reachable from
    those gates are then compiled to MLIR bytecode at ``output_path``, with the accompanying
    manifest written next to it.

    Args:
        output_path (str | Path): path to write the MLIR bytecode file to.
        circuit (Callable): a ``QJIT`` object, ``QNode``, or workflow function containing QNodes.
            Non-``QJIT`` callables are wrapped with ``qjit(capture=True)``. ``QJIT`` objects
            must use program capture.
        *args: example arguments to trace the circuit with. If omitted for a ``QJIT`` object, its
            type-hint signature is used, if available.
        **kwargs: example keyword arguments to trace the circuit with.

    **Example**

    .. code-block:: python

        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit(x):
            qp.MultiRZ(x, wires=[0, 1])
            return qp.expval(qp.Z(0))

        precompile_circuit_decomp_rules("rules.mlirbc", circuit, 0.5)
    """
    # pylint: disable=import-outside-toplevel
    from catalyst.jit import QJIT, _ensure_capture_mode

    if not isinstance(circuit, QJIT):
        circuit = qp.qjit(circuit, capture=True, enable_aot_compilation=False)

    # pylint: disable=protected-access
    if not circuit._get_effective_capture_mode():
        raise CompileError(
            "Precompiling the decomposition rules of a circuit requires program capture."
        )

    if not args and not kwargs:
        args = circuit.user_sig or ()

    with _ensure_capture_mode(True), collect_decomposition_roots() as scope:
        circuit.capture(args, **kwargs)

    precompile_decomp_scope(scope, output_path)


def precompile_decomp_scope(scope: DecompositionScope, output_path: str | Path) -> None:
    """Compile all rules reachable from the supplied decomposition roots."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rule_module = _capture_rule_module(scope)

    bytecode = _quantum_opt(
        "--emit-bytecode",
        "--canonicalize",  # TODO: do we need these passes anymore?
        "--convert-to-value-semantics",
        "--canonicalize",
        stdin=str(rule_module).encode("utf-8"),
        text=None,
        stderr_return=True,
    )

    with open(output_path, "wb") as bytecode_file:
        bytecode_file.write(bytecode)

    with open(get_precompiled_manifest_path(output_path), "w", encoding="utf-8") as manifest_file:
        manifest = {
            ManifestEntries.PRECOMPILED_BYTECODE_HASH: get_bytecode_hash(bytecode),
            ManifestEntries.PRECOMPILED_RULES: [get_rule_entry(rule) for rule in scope.definitions],
        }

        json.dump(manifest, manifest_file)


if __name__ == "__main__":  # pragma: no cover
    precompile_decomp_rules()
