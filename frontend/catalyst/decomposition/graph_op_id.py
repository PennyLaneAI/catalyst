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

"""Python implementation of Graph Operator ID."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import pennylane2 as qp
from jax._src.lib.mlir import ir
from pennylane2.pytrees import flatten

from catalyst.decomposition.modifier_state import ModifierState
from catalyst.decomposition.type_utils import (
    SerializedGraphOpID,
    convert_item_to_mlir_type,
    post_process_concretize_leaves,
    replace_wires_with_placeholder_wires,
)
from catalyst.from_plxpr.uid import generate_uid
from catalyst.jax_extras.lowering import get_mlir_attribute_from_pyval, mlir_build_context

Operator = getattr(qp.core, "Operator2", None) or qp.core.Operator

_SPECIAL_LOWERINGS = {}

# The work wires available to an operator's controls are spelled in its wire and static-data
# groups under these names. They are namespaced so that they cannot collide with an operator's own
# ``work_wires``/``work_wire_type`` arguments, e.g. on ``C(MultiControlledX)``.
CTRL_WORK_WIRES = "ctrl_work_wires"
CTRL_WORK_WIRE_TYPE = "ctrl_work_wire_type"

# Names a signature prints without quotes: integers without leading zeros, and identifiers.
_BARE_NAME = re.compile(r"0|[1-9][0-9]*|[A-Za-z_][A-Za-z0-9_]*")


def _is_measurement_op(op_cls):
    """Return whether an operator is a mid-circuit measurement."""
    return issubclass(op_cls, (qp.ops.MidMeasure, qp.ops.PauliMeasure))


def _is_custom_op(op_cls, avals_in):
    """Return whether an operator lowers to ``qref.custom`` rather than ``qref.operator``.

    Callers reached through a special lowering are handled before this is consulted, so it does
    not exclude ``_SPECIAL_LOWERINGS``; :meth:`GraphOpID.parse_is_custom_op` adds that itself.
    """
    if _is_measurement_op(op_cls):
        return False
    if op_cls.static_argnames or op_cls.hybrid_argnames or op_cls.compilable_argnames:
        return False
    if op_cls.wire_argnames != ("wires",):
        return False
    if list(op_cls._sig.parameters.keys())[-1] != "wires":
        return False
    # Params are widened to f64 by `safe_cast_to_f64`; complex cannot be cast safely.
    return all(p.shape == () and p.dtype.kind in "ifu" for p in avals_in)


def _is_wires(item) -> bool:
    """Return whether a pytree leaf is a group of wires."""
    return isinstance(item, (qp.typing.AbstractWires, qp.wires.Wires))


def _is_op_or_wires(item) -> bool:
    """Return whether a pytree leaf is a nested operator or a group of wires."""
    return isinstance(item, Operator) or _is_wires(item)


def format_static_data_dict_for_id(static_data):
    """Format the static-data group of a GraphOpID with MLIR's attribute printer."""
    with mlir_build_context():
        return str(get_mlir_attribute_from_pyval(static_data))


def format_dynamic_params_for_id(dynamic_shape):
    """Format the dynamic-parameter group of a GraphOpID."""

    def handle_item(item):
        match item:
            case str():
                return item
            case list() | tuple():
                return "[" + ",".join(handle_item(i) for i in item) + "]"

    return (
        "{"
        + ",".join(
            name + ":" + "[" + ",".join(handle_item(item) for item in types) + "]"
            for name, types in dynamic_shape.items()
        )
        + "}"
    )


@dataclass(frozen=True)
class OpSignature:
    """An abstract operator instance, the frontend form of the compiler's ``#quantum.op_signature``.

    Decomposition rules carry signatures as their ``target_gate`` and in their ``resources``. The
    graph op id is printed from the signature, as the compiler prints it from the attribute.

    Attributes:
        name: the operator's name, without modifiers
        params: parameter names with their MLIR types, in operand order
        wires: wire argument names with their lengths, in name order
        static: the static data, printed as an MLIR dictionary
        uid: the UID of the hybrid arguments, if the operator has any
        modifiers: the adjoint, the controls and the work wires available to the controls
    """

    name: str
    params: tuple[tuple[str, tuple[str, ...]], ...] = ()
    wires: tuple[tuple[str, int], ...] = ()
    static: str = "{}"
    uid: int | None = None
    modifiers: ModifierState = ModifierState()

    @classmethod
    def build(
        cls,
        name: str,
        dynamic_shape: Mapping[str, Sequence[str]] | None = None,
        wire_lens: Mapping[str, int] | None = None,
        static_data: Mapping[str, Any] | None = None,
        *,
        uid: int | None = None,
        modifiers: ModifierState = ModifierState(),
    ) -> "OpSignature":
        """Build a signature from an operator's components, with its parameters in operand order."""
        return cls(
            name,
            tuple((param, tuple(types)) for param, types in (dynamic_shape or {}).items()),
            tuple(sorted((wire_lens or {}).items())),
            format_static_data_dict_for_id(dict(sorted((static_data or {}).items()))),
            uid,
            modifiers,
        )

    @property
    def base(self) -> "OpSignature":
        """The signature of the unmodified operator."""
        return replace(self, modifiers=ModifierState())

    def with_modifiers(self, modifiers: ModifierState) -> "OpSignature":
        """Return the signature of the operator under ``modifiers``, in place of its own."""
        return replace(self, modifiers=modifiers)

    @cached_property
    def graph_op_id(self) -> SerializedGraphOpID:
        """The graph op id, with the modified name and every group sorted by name.

        Work wires available to the controls are spelled as a ``ctrl_work_wires`` wire-group entry
        together with a ``ctrl_work_wire_type`` static-data entry. Without work wires neither
        appears.
        """
        wire_lens = dict(self.wires)
        static_id = self.static
        if self.modifiers.num_work_wires:
            wire_lens[CTRL_WORK_WIRES] = self.modifiers.num_work_wires
            with mlir_build_context():
                static = ir.DictAttr(ir.Attribute.parse(self.static))
                entries = {static[i].name: static[i].attr for i in range(len(static))}
                entries[CTRL_WORK_WIRE_TYPE] = ir.StringAttr.get(self.modifiers.work_wire_type)
                static_id = str(ir.DictAttr.get(entries))

        dynamic_id = format_dynamic_params_for_id(dict(sorted(self.params)))
        wire_id = "{" + ",".join(f"{key}:{value}" for key, value in sorted(wire_lens.items())) + "}"
        uid_id = f"[{self.uid}]" if self.uid is not None else ""
        name = self.modifiers.wrap_name(self.name)
        return name + dynamic_id + wire_id + static_id + uid_id

    def __str__(self) -> str:
        """The ``#quantum.op_signature`` attribute, as the compiler prints it."""
        with mlir_build_context():
            fields = [str(ir.StringAttr.get(self.name))]
            if self.params:
                params = ", ".join(
                    f"{_print_name(param)}: "
                    + (types[0] if len(types) == 1 else "(" + ", ".join(types) + ")")
                    for param, types in self.params
                )
                fields.append(f"params = [{params}]")
            if self.wires:
                wires = ", ".join(f"{_print_name(wire)}: {length}" for wire, length in self.wires)
                fields.append(f"wires = [{wires}]")
        if self.static != "{}":
            fields.append(f"static = {self.static}")
        if self.uid is not None:
            fields.append(f"uid = {self.uid}")
        if self.modifiers.adjoint:
            fields.append("adjoint")
        if self.modifiers.control_count:
            fields.append(f"ctrls = {self.modifiers.control_count}")
        if self.modifiers.num_work_wires:
            fields.append(
                f"{self.modifiers.work_wire_type}_work_wires = {self.modifiers.num_work_wires}"
            )
        return "#quantum.op_signature<" + ", ".join(fields) + ">"


def _print_name(name: str) -> str:
    """Print a parameter or wire name of a signature: bare when it can be, else quoted."""
    if _BARE_NAME.fullmatch(name):
        return name
    return str(ir.StringAttr.get(name))


class GraphOpID:
    """
    A parser object to compute the graph operator id for an abstract operator2 instance `op`.

    The format of the computed graph op ID string is as follows:
        op_name{param_shaped_type_dictionary}{wire_lens_dictionary}{static_data_dictionary}[UID]

    The types in the dynamic shape dictionary should be represented as a list of MLIR-style type annotations.
    The UID is computed from the shapes, dtypes and pytree structures of the `hybrid_args` of
    the Operator instance.

    For example, an Operator instance with class name `HybridOpArg`, taking in one float param
    argument named `angle`, one wire argument named `cwires`, one static data argument
    `label="hello"`, and a computed UID of 10 would be parsed to the following graph op ID:
        HybridOpArg{angle:[tensor<f64>]}{cwires:1}{label = "hello"}[10]

    The static data group is spelled by MLIR's own attribute printer, applied to the attributes the
    data lowers to, so each entry reads as it would inside the `static_data` dictionary on the op.

    The defining trait of a graph op ID is that it has unique correspondence to decomposition rules.
    In other words, different graph op IDs have different sets of decomposition rules.

    For example,
        PauliRot{angle:[f64]}{wires:1}{pauli_word = "X"}
    and
        PauliRot{angle:[f64]}{wires:2}{pauli_word = "XX"}
    will have different decomposition rules.

    Note that this function should not be updated without updating the corresponding methods on the
    DecomposableOp interface in mlir/lib/quantum/IR/QuantumInterfaces.cpp and the corresponding
    DecomposableOp interface in mlir/include/QRef/IR/QRefInterfaces.h.
    """

    def __init__(self, op: Operator):
        """Create a new GraphOpId."""
        assert isinstance(
            op, Operator
        ), f"Graph-based decomposition expects an Operator instance, got {op} of type {type(op)}"
        op, self.modifiers = ModifierState.peel_modifiers(op)
        self.op = op
        self.is_custom_op = self.parse_is_custom_op()

        # Match Operator lowering and OperatorRegistry, including when op.name differs.
        self.operator_name = type(op).__name__
        self.dynamic_shape = self.parse_dynamic_shape()
        self.wire_lens = self.parse_wire_lens()
        self.static_data = self.parse_static_data()
        self.extra_data, self.uid = self.parse_extra_data()

    def parse_dynamic_shape(self) -> dict:
        """Return a dictionary of dynamic arg names to list of dtypes."""
        # enters as {name: dtype}, we want the format {name: list[dtype]}
        if self.is_custom_op:
            return {str(i): ["f64"] for i in range(len(self.op.dynamic_args))}
        elif isinstance(self.op, qp.QubitUnitary):
            # `qref.unitary` always takes a complex matrix, so a real one is converted on the way
            # in and the id must spell the converted type, not the one the user passed.
            name, matrix = next(iter(self.op.dynamic_args.items()))
            spec = qp.typing.AbstractArray(qp.math.shape(matrix), complex)
            return {name: [convert_item_to_mlir_type(spec, is_special_lowering=True)]}
        elif issubclass(type(self.op), tuple(_SPECIAL_LOWERINGS.keys())):  # special cases
            return {
                argname: [convert_item_to_mlir_type(argtype, is_special_lowering=True)]
                for argname, argtype in self.op.dynamic_args.items()
            }
        else:
            # Same traversal as ``_process_params``: dynamic args, then the numeric leaves of
            # non-wire hybrid args, in declaration order (i.e. operand order). Do not sort.
            dynamic_shape = {
                argname: [convert_item_to_mlir_type(argtype)]
                for argname, argtype in self.op.dynamic_args.items()
            }
            for argname, value in self.op.hybrid_args.items():
                if argname in self.op.wire_argnames:  # do not include wires
                    continue
                # skip operators
                leaves, _ = flatten(value, is_leaf=_is_op_or_wires)
                params = [leaf for leaf in leaves if not _is_op_or_wires(leaf)]
                if params:
                    dynamic_shape[argname] = [convert_item_to_mlir_type(param) for param in params]
            return dynamic_shape

    def parse_wire_lens(self) -> dict[str, int]:
        """Return a dictionary of wire arg names to lengths, in operand order."""
        # Same traversal as ``_process_qubits``: pure wire args (empty ones included), then the
        # hybrid args that carry qubits, in declaration order (i.e. operand order). Do not sort.
        wire_lens = {
            wire_name: len(wire_arg)
            for wire_name, wire_arg in self.op.wire_args.items()
            if wire_name not in self.op.hybrid_argnames
        }
        for argname, value in self.op.hybrid_args.items():
            # Descend through nested operators: their wires are qubit operands of this operator.
            leaves, _ = flatten(value, is_leaf=_is_wires)
            count = sum(len(leaf) for leaf in leaves if _is_wires(leaf))
            if count:
                wire_lens[argname] = count
        return wire_lens

    def parse_static_data(self) -> dict[str, Any]:
        """Return a dictionary of (compiler-)static data names to values."""
        if isinstance(self.op, qp.QubitUnitary):
            # `unitary_check` is a validation-only flag, the lowering drops it so we must too
            return {}
        return {
            static_argname: getattr(self.op, static_argname)
            for static_argname in self.op.compilable_argnames
        }

    def parse_extra_data(self):
        """Return the UID computed from this Operator instance."""
        if self.op.static_args or self.op.hybrid_args:
            hybrid_lens = []
            hybrid_trees = []
            hybrid_args = []
            # Must be the ``wire_lens`` tuple the lowering hashes: pure wire args in operand order
            filtered_wire_lens = tuple(
                length
                for name, length in self.wire_lens.items()
                if name not in self.op.hybrid_argnames
            )
            for _, hybrid_argval in self.op.hybrid_args.items():
                leaves, tree = flatten(replace_wires_with_placeholder_wires(hybrid_argval))
                leaves = post_process_concretize_leaves(leaves)
                hybrid_lens.append(len(leaves))
                hybrid_trees.append(tree)
                hybrid_args.extend(leaves)
            uid = generate_uid(
                *tuple(self.op.dynamic_args.values()),  # dynamic args
                *(None,) * sum(filtered_wire_lens),
                # non hybrid wires, unused during uid generation, so just give empty values
                *hybrid_args,
                op_cls=type(self.op),
                wire_lens=filtered_wire_lens,
                hybrid_lens=tuple(hybrid_lens),
                hybrid_trees=tuple(hybrid_trees),
                static_args=self.op.static_args,
            )
            return self.op.static_args | self.op.hybrid_args, uid
        else:
            return {}, -1  # uid is unsigned, so use -1 for invalid uid

    def parse_is_custom_op(self) -> bool:
        """
        Return whether the Operator instance is considered a custom op in MLIR.

        Defers to the same :func:`_is_custom_op` the lowering uses, so the two cannot drift. The
        lowering dispatches a special-lowered operator before reaching that check, so the extra
        ``_SPECIAL_LOWERINGS`` exclusion is applied here instead.
        """
        return _is_custom_op(
            type(self.op), tuple(self.op.dynamic_args.values())
        ) and not issubclass(type(self.op), tuple(_SPECIAL_LOWERINGS.keys()))

    def get_operator_name(self) -> str:
        """Return the name of the operator."""
        return self.operator_name

    def signature(self, modifiers: ModifierState = ModifierState()) -> OpSignature:
        """Return the operator's signature.

        ``modifiers`` are the ones the *caller* applies on top of the operator, e.g. a rule being
        distributed over adjoint. They compose with the modifiers the operator carries itself, so
        an already-symbolic operator is spelled canonically instead of being wrapped twice. The
        base operator, the one that owns the decomposition rules, is the signature's ``base``.

        NOTE: do not modify this method without also modifying the corresponding DecomposableOp
        interface in MLIR.
        """
        uid = None
        if self.extra_data:
            assert self.uid >= 0, f"Failed to compute UID for operator {self.op}"
            uid = self.uid
        return OpSignature.build(
            self.get_operator_name(),
            self.dynamic_shape,
            self.wire_lens,
            self.static_data,
            uid=uid,
            modifiers=modifiers.compose(self.modifiers),
        )

    def getGraphOpId(self, modifiers: ModifierState = ModifierState()) -> SerializedGraphOpID:
        """Return the GraphOpId of the operator's :meth:`signature` under ``modifiers``."""
        return self.signature(modifiers).graph_op_id
