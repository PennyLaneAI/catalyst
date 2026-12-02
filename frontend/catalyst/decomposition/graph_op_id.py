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

_ID_GROUPS = re.compile(
    r"(?P<name>[^{]*)(?P<dynamic>\{[^{}]*\})\{(?P<wires>[^{}]*)\}(?P<static>\{.*\})"
    r"(?P<uid>\[-?\d+\])?",
    re.DOTALL,
)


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


def build_graph_op_id(
    operator_name: str,
    dynamic_shape: Mapping[str, Sequence[str]],
    wire_lens: Mapping[str, int],
    static_data: Mapping[str, Any],
    *,
    modifiers: ModifierState = ModifierState(),
    uid: int | None = None,
) -> SerializedGraphOpID:
    """Build a canonical frontend GraphOpID from its identity components.

    Work wires available to the controls are spelled as a ``ctrl_work_wires`` wire-group entry
    together with a ``ctrl_work_wire_type`` static-data entry. Without work wires neither appears,
    so such an id is unchanged.
    """
    if modifiers.num_work_wires:
        wire_lens = {**wire_lens, CTRL_WORK_WIRES: modifiers.num_work_wires}
        static_data = {**static_data, CTRL_WORK_WIRE_TYPE: modifiers.work_wire_type}

    name = modifiers.wrap_name(operator_name)

    dynamic_id = format_dynamic_params_for_id(dict(sorted(dynamic_shape.items())))
    wire_id = "{" + ",".join(f"{key}:{value}" for key, value in sorted(wire_lens.items())) + "}"
    static_id = format_static_data_dict_for_id(dict(sorted(static_data.items())))
    uid_id = f"[{uid}]" if uid is not None else ""
    return SerializedGraphOpID(name + dynamic_id + wire_id + static_id + uid_id)


def add_ctrl_work_wires_to_id(
    op_id: SerializedGraphOpID, num_work_wires: int, work_wire_type: str
) -> SerializedGraphOpID:
    """Spell control work wires into a finished, controlled GraphOpID string.

    This is :func:`build_graph_op_id`'s work-wire spelling for callers that only hold an id string.
    The static-data group is re-printed through MLIR so that its entries stay in the attribute
    printer's sorted order.

    Args:
        op_id (SerializedGraphOpID): a controlled GraphOpID carrying no control work wires yet
        num_work_wires (int): the number of work wires available to the controls
        work_wire_type (str): their type, ``"zeroed"`` or ``"borrowed"``

    Returns:
        SerializedGraphOpID: the GraphOpID with work wires spelled, or ``op_id`` without work wires

    Raises:
        ValueError: if ``op_id`` is malformed or already spells control work wires
    """
    if not num_work_wires:
        return op_id

    match = _ID_GROUPS.fullmatch(op_id)
    if match is None:
        raise ValueError(f"Malformed op id for graph decomposition, got {op_id}")

    wire_lens = dict(entry.split(":") for entry in match["wires"].split(",") if entry)
    if CTRL_WORK_WIRES in wire_lens:
        raise ValueError(f"{op_id!r} already spells control work wires")
    wire_lens[CTRL_WORK_WIRES] = str(num_work_wires)
    wire_id = "{" + ",".join(f"{key}:{value}" for key, value in sorted(wire_lens.items())) + "}"

    with mlir_build_context():
        static = ir.DictAttr(ir.Attribute.parse(match["static"]))
        entries = {static[i].name: static[i].attr for i in range(len(static))}
        entries[CTRL_WORK_WIRE_TYPE] = ir.StringAttr.get(work_wire_type)
        static_id = str(ir.DictAttr.get(entries))

    return SerializedGraphOpID(
        match["name"] + match["dynamic"] + wire_id + static_id + (match["uid"] or "")
    )


def remove_ctrl_work_wires_from_id(
    op_id: SerializedGraphOpID,
) -> tuple[SerializedGraphOpID, int, str]:
    """Remove control work-wire metadata, returning the base id, count and type.

    Preserve the operator's own wire groups, static attributes and UID. The compiler's on-demand
    loader passes a finished id, so parse its static attributes with the same MLIR printer used
    when adding control work wires.
    """
    match = _ID_GROUPS.fullmatch(op_id)
    if match is None:
        raise ValueError(f"Malformed op id for graph decomposition, got {op_id}")

    wire_lens = dict(entry.split(":") for entry in match["wires"].split(",") if entry)
    if CTRL_WORK_WIRES not in wire_lens:
        return op_id, 0, "borrowed"
    num_work_wires = int(wire_lens.pop(CTRL_WORK_WIRES))
    wire_id = "{" + ",".join(f"{key}:{value}" for key, value in sorted(wire_lens.items())) + "}"

    with mlir_build_context():
        static = ir.DictAttr(ir.Attribute.parse(match["static"]))
        entries = {static[i].name: static[i].attr for i in range(len(static))}
        work_wire_type = ir.StringAttr(entries.pop(CTRL_WORK_WIRE_TYPE)).value
        static_id = str(ir.DictAttr.get(entries))

    base_id = SerializedGraphOpID(
        match["name"] + match["dynamic"] + wire_id + static_id + (match["uid"] or "")
    )
    return base_id, num_work_wires, work_wire_type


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

    def _build_id(self, modifiers: ModifierState) -> SerializedGraphOpID:
        """Return the GraphOpId of the base operator under the given modifiers."""
        uid = None
        if self.extra_data:
            assert self.uid >= 0, f"Failed to compute UID for operator {self.op}"
            uid = self.uid
        return build_graph_op_id(
            self.get_operator_name(),
            self.dynamic_shape,
            self.wire_lens,
            self.static_data,
            modifiers=modifiers,
            uid=uid,
        )

    def getGraphOpId(self, modifiers: ModifierState = ModifierState()) -> SerializedGraphOpID:
        """
        Return the GraphOpId as a string.

        ``modifiers`` are the ones the *caller* applies on top of the operator, e.g. a rule being
        distributed over adjoint. They compose with the modifiers the operator carries itself, so
        an already-symbolic operator spells canonically instead of being wrapped twice.

        NOTE: do not modify this method without also modifying the corresponding DecomposableOp
        interface in MLIR.
        """
        return self._build_id(modifiers.compose(self.modifiers))

    def getBaseGraphOpId(self) -> SerializedGraphOpID:
        """Return the GraphOpId of the base operator alone, leaving off the modifiers wrapping it.

        The base is what owns the decomposition rules, so this is the id to look them up under.
        """
        return self._build_id(ModifierState())
