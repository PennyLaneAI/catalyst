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
UID generation logic for compiling operators with non-compilable data.
"""

import hashlib
from collections.abc import Iterator
from functools import singledispatch
from typing import Any

import pennylane2 as qp
from pennylane2.pytrees import PyTreeStructure
from pennylane2.typing import AbstractWires
from pennylane2.wires import AbstractQubit, Wires

Operator = getattr(qp.core, "Operator2", None) or qp.core.Operator


def _normalize_wire_containers(
    leaves: tuple[Any, ...], tree: PyTreeStructure
) -> tuple[list[Any], PyTreeStructure]:
    """Expand wire-container leaves into qubits and the tree nodes supplied by lowering."""

    def normalize_tree(
        node: PyTreeStructure, source: Iterator[Any]
    ) -> tuple[list[Any], PyTreeStructure]:
        if node.is_leaf:
            value = next(source)
            if isinstance(value, (Wires, AbstractWires)):
                num_wires = len(value)
                return (
                    [AbstractQubit() for _ in range(num_wires)],
                    PyTreeStructure(Wires, (), (PyTreeStructure(),) * num_wires),
                )
            return [value], node

        normalized_leaves = []
        normalized_children = []
        for child in node.children:
            child_leaves, child_tree = normalize_tree(child, source)
            normalized_leaves.extend(child_leaves)
            normalized_children.append(child_tree)
        return normalized_leaves, PyTreeStructure(
            node.type_, node.metadata, tuple(normalized_children)
        )

    return normalize_tree(tree, iter(leaves))


def generate_uid(
    *avals_in: tuple[Any, ...],
    op_cls: type[Operator],
    wire_lens: tuple[int, ...],
    hybrid_lens: tuple[int, ...],
    hybrid_trees: tuple[PyTreeStructure, ...],
    static_args: dict[str, Any],
):
    """Generate a unique identifier for operators with unique non-compilable arguments.

    Hybrid arguments may contain wire containers marked as pytree leaves, or the flattened
    qubit operands supplied by lowering. Both representations produce the same UID.
    """

    # Flat dynamic arguments
    dynamic_args = avals_in[: len(op_cls.dynamic_argnames)]
    dynamic_avals = [(val.shape, val.dtype.name) for val in dynamic_args]

    # Hybrid arguments (wire and non-wire)
    args_idx = len(op_cls.dynamic_argnames) + sum(wire_lens)
    hybrid_avals = []
    normalized_trees = []
    for hname, hsize, tree in zip(op_cls.hybrid_argnames, hybrid_lens, hybrid_trees):
        hybrid_args = avals_in[args_idx : args_idx + hsize]
        normalized_size = hsize
        if any(isinstance(value, (Wires, AbstractWires)) for value in hybrid_args):
            hybrid_args, tree = _normalize_wire_containers(hybrid_args, tree)
            normalized_size = len(hybrid_args)
        normalized_trees.append(tree)
        if hname in op_cls.wire_argnames:
            hybrid_avals.append(normalized_size)

        else:
            cur_avals = []
            for val in hybrid_args:
                aval = val if isinstance(val, AbstractQubit) else (val.shape, val.dtype.name)
                cur_avals.append(aval)
            hybrid_avals.append(tuple(cur_avals))

        args_idx += hsize

    # Static arguments
    reduced_static_args = tuple(_serialize_static(val, name) for name, val in static_args.items())

    reduced = [op_cls]
    reduced.append(("dynamic", tuple(dynamic_avals)))
    reduced.append(("wires", wire_lens))
    reduced.append(("hybrid", tuple(normalized_trees), tuple(hybrid_avals)))
    reduced.append(("static", reduced_static_args))

    encoded_bytes = str(reduced).encode("utf-8")
    sha_hash = hashlib.sha256(encoded_bytes).hexdigest()

    # hexdigest() returns the hexadecimal hash in string format
    # Take 16 hexadecimals, since UID on Operator op is I64Attr, which is a 64-bit unsigned
    return int("0" + sha_hash[:15], 16)


@singledispatch
def _serialize_static(val: Any, name: str | None):
    """Create a reduced representation of a value that can be used to easily
    create a UID for it.

    The reduced representation will be a tuple with the following format:

    .. code-block:: python

        (name, type, hashable_reduction)
    """
    # For arbitrary opaque data that may be unhashable, just use the id
    return (name, type(val), id(val))


# pylint: disable=unused-argument
@_serialize_static.register(type(None))
def _serialize_none(val, name):
    return (name, type(None), None)


@_serialize_static.register(bool)
def _serialize_bool(val, name):
    return (name, bool, val)


@_serialize_static.register(int)
def _serialize_int(val, name):
    return (name, int, val)


@_serialize_static.register(float)
def _serialize_float(val, name):
    return (name, float, repr(val))


@_serialize_static.register(complex)
def _serialize_complex(val, name):
    return (name, complex, (repr(val.real), repr(val.imag)))


@_serialize_static.register(str)
def _serialize_str(val, name):
    return (name, str, val)


@_serialize_static.register(list)
def _serialize_list(val, name):
    return (name, list, tuple(_serialize_static(item, None) for item in val))


@_serialize_static.register(tuple)
def _serialize_tuple(val, name):
    return (name, tuple, tuple(_serialize_static(item, None) for item in val))


@_serialize_static.register(dict)
def _serialize_dict(val, name):
    return (
        name,
        dict,
        frozenset((_serialize_static(k, None), _serialize_static(v, None)) for k, v in val.items()),
    )


@_serialize_static.register(set | frozenset)
def _serialize_set(val, name):
    return (name, type(val), frozenset(_serialize_static(item, None) for item in val))
