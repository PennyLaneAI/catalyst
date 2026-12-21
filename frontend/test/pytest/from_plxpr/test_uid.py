# Copyright 2022-2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for UID generation for Operator2 lowering."""

import pennylane2 as qp
import pytest
from jax.core import ShapedArray
from operator2_dummy_gates import HybridOpArgs
from pennylane2.pytrees import flatten
from pennylane2.typing import AbstractArray, AbstractWires, Wire
from pennylane2.wires import AbstractQubit, Wires

from catalyst.decomposition.op_specialization import OpSpecialization
from catalyst.from_plxpr.uid import _serialize_static, generate_uid

Operator = getattr(qp.core, "Operator2", None) or qp.core.Operator


class StaticOp(Operator):
    """Test operator with static Python-only data."""

    static_argnames = ("label",)

    # pylint: disable=useless-parent-delegation
    def __init__(self, label, wires):
        super().__init__(label, wires)


class HybridWiresOp(Operator):
    """Test operator with a hybrid wire argument."""

    hybrid_argnames = ("cwires",)
    wire_argnames = ("cwires",)

    # pylint: disable=useless-parent-delegation
    def __init__(self, cwires):
        super().__init__(cwires=cwires)


class DynamicStaticOp(Operator):
    """Test operator with dynamic and static Python-only data."""

    dynamic_argnames = ("angle",)
    static_argnames = ("label",)

    # pylint: disable=useless-parent-delegation
    def __init__(self, angle, label, wires):
        super().__init__(angle, label, wires)


class InnerOp(Operator):
    """Simple test operator to use as an input for hybrid operator testing."""

    dynamic_argnames = ("phi",)

    # pylint: disable=useless-parent-delegation
    def __init__(self, phi, wires):
        super().__init__(phi, wires)


class HybridOp(Operator):
    """Test operator that takes an operator as input."""

    hybrid_argnames = ("op",)
    static_argnames = ("label",)
    wire_argnames = ()

    # pylint: disable=useless-parent-delegation
    def __init__(self, op, label=""):
        super().__init__(op, label=label)


class _Opaque:
    """Opaque type for testing."""


def _static_kwargs(label):
    leaves, tree = flatten(label)
    return {"label": (tuple(leaves), tree)}


class TestGenerateUID:
    """Tests for generate_uid and helpers."""

    @pytest.mark.parametrize("wires", [Wires([3, 7]), AbstractWires(2), Wires([]), Wire[0]])
    @pytest.mark.parametrize("nested", [False, True], ids=["wire-argument", "nested-operator"])
    def test_wire_containers_match_lowering_uid(self, wires, nested):
        """Wire containers and flattened qubit operands produce the same UID."""
        value = InnerOp(AbstractArray((), float), wires) if nested else wires
        lowering_value = (
            InnerOp(AbstractArray((), float), Wires(range(len(wires))))
            if nested
            else Wires(range(len(wires)))
        )
        leaves, tree = flatten(value, is_leaf=lambda leaf: isinstance(leaf, (Wires, AbstractWires)))
        lowering_leaves, lowering_tree = flatten(lowering_value)
        lowering_leaves = [
            (
                ShapedArray(leaf.shape, leaf.dtype)
                if isinstance(leaf, AbstractArray)
                else AbstractQubit()
            )
            for leaf in lowering_leaves
        ]
        kwargs = {
            "op_cls": HybridOp if nested else HybridWiresOp,
            "wire_lens": (),
            "static_args": {},
        }

        uid = generate_uid(*leaves, hybrid_lens=(len(leaves),), hybrid_trees=(tree,), **kwargs)
        lowering_uid = generate_uid(
            *lowering_leaves,
            hybrid_lens=(len(lowering_leaves),),
            hybrid_trees=(lowering_tree,),
            **kwargs,
        )

        assert uid == lowering_uid

    def test_specialization_with_nested_controls(self):
        """Abstract and concrete nested controls share a specialization, without rebuilding ops."""
        abstract_op = HybridOp(qp.ctrl(qp.RX(AbstractArray((), float), Wire[1]), Wire[1]))
        concrete_inner = qp.ctrl(qp.RX(AbstractArray((), float), 7), 3)
        concrete_op = HybridOp(concrete_inner)
        original_wires = concrete_inner.wires
        original_arguments = concrete_inner.arguments.copy()

        assert OpSpecialization.from_operator(abstract_op) == OpSpecialization.from_operator(
            concrete_op
        )
        assert concrete_op.op is concrete_inner
        assert concrete_inner.wires == original_wires
        assert all(
            concrete_inner.arguments[name] is value for name, value in original_arguments.items()
        )

    def test_multiple_hybrid_args_match_lowering_uid(self):
        """Multiple hybrid arguments retain operand order and nested static metadata."""
        angle = AbstractArray((), float)
        abstract_op = HybridOpArgs(
            qp.RX(angle, Wire[1]),
            qp.ctrl(qp.RY(angle, Wire[1]), Wire[1]),
            qp.PauliRot(angle, "XZ", Wire[2]),
        )

        @qp.qjit(capture=True, target="mlir", collect_decomp_rules=False)
        @qp.qnode(qp.device("null.qubit", wires=8))
        def circuit(angle: float):
            HybridOpArgs(
                qp.RX(angle, 7),
                qp.ctrl(qp.RY(angle, 6), 3),
                qp.PauliRot(angle, "XZ", [1, 2]),
            )
            return qp.state()

        assert f"UID({OpSpecialization.from_operator(abstract_op).uid})" in circuit.mlir

    def test_same_static_args_same_uid(self):
        """Test that operators with the same static arguments have the same UID."""
        uid_a = generate_uid(
            op_cls=StaticOp,
            wire_lens=(1,),
            hybrid_lens=(),
            hybrid_trees=(),
            static_args=_static_kwargs("hello"),
        )
        uid_b = generate_uid(
            op_cls=StaticOp,
            wire_lens=(1,),
            hybrid_lens=(),
            hybrid_trees=(),
            static_args=_static_kwargs("hello"),
        )
        assert uid_a == uid_b

    def test_different_static_args_different_uid(self):
        """Test that operators with different static arguments have different UIDs."""
        uid_a = generate_uid(
            op_cls=StaticOp,
            wire_lens=(1,),
            hybrid_lens=(),
            hybrid_trees=(),
            static_args=_static_kwargs("hello"),
        )
        uid_b = generate_uid(
            op_cls=StaticOp,
            wire_lens=(1,),
            hybrid_lens=(),
            hybrid_trees=(),
            static_args=_static_kwargs("world"),
        )
        assert uid_a != uid_b

    def test_same_hybrid_wire_count_same_uid(self):
        """Test that operators with the same number of hybrid wires with the same PyTree
        shape have the same UID."""
        _, hybrid_tree = flatten(qp.wires.Wires([0, 1]))
        hybrid_trees = (hybrid_tree,)

        uid_a = generate_uid(
            op_cls=HybridWiresOp,
            wire_lens=(),
            hybrid_lens=(2,),
            hybrid_trees=hybrid_trees,
            static_args={},
        )
        uid_b = generate_uid(
            op_cls=HybridWiresOp,
            wire_lens=(),
            hybrid_lens=(2,),
            hybrid_trees=hybrid_trees,
            static_args={},
        )
        assert uid_a == uid_b

    def test_different_hybrid_wires_different_uid(self):
        """Test that operators with the same number of hybrid wires but with
        different PyTree structures have different UIDs."""
        _, hybrid_tree1 = flatten(qp.wires.Wires([0, 1]))
        _, hybrid_tree2 = flatten([qp.wires.Wires([0, 1])])

        uid_two = generate_uid(
            op_cls=HybridWiresOp,
            wire_lens=(),
            hybrid_lens=(2,),
            hybrid_trees=(hybrid_tree1,),
            static_args={},
        )
        uid_three = generate_uid(
            op_cls=HybridWiresOp,
            wire_lens=(),
            hybrid_lens=(2,),
            hybrid_trees=(hybrid_tree2,),
            static_args={},
        )
        assert uid_two != uid_three

    def test_same_dynamic_avals_same_uid(self):
        """Test that operators with the same dynamic aval signatures have the same UID."""
        aval = AbstractArray((), int)
        kwargs = {
            "op_cls": DynamicStaticOp,
            "wire_lens": (1,),
            "hybrid_lens": (),
            "hybrid_trees": (),
            "static_args": _static_kwargs("hello"),
        }

        uid_a = generate_uid(aval, **kwargs)
        uid_b = generate_uid(aval, **kwargs)
        assert uid_a == uid_b

    def test_different_dynamic_shape_different_uid(self):
        """Test that different dynamic argument shapes produce different UIDs."""
        kwargs = {
            "op_cls": DynamicStaticOp,
            "wire_lens": (1,),
            "hybrid_lens": (),
            "hybrid_trees": (),
            "static_args": _static_kwargs("hello"),
        }

        uid_scalar = generate_uid(AbstractArray((), int), **kwargs)
        uid_matrix = generate_uid(AbstractArray((4, 4), int), **kwargs)
        assert uid_scalar != uid_matrix

    def test_different_dynamic_dtype_different_uid(self):
        """Test that different dynamic argument dtypes produce different UIDs."""
        kwargs = {
            "op_cls": DynamicStaticOp,
            "wire_lens": (1,),
            "hybrid_lens": (),
            "hybrid_trees": (),
            "static_args": _static_kwargs("hello"),
        }

        uid_f64 = generate_uid(AbstractArray((), float), **kwargs)
        uid_i64 = generate_uid(AbstractArray((), int), **kwargs)
        assert uid_f64 != uid_i64

    @pytest.mark.parametrize(
        "value",
        [
            None,
            True,
            1,
            1.5,
            1 + 2j,
            "s",
            [1, True],
            (1, "a"),
            {"k": 1},
            {1, 2},
            frozenset([1]),
            _Opaque(),
        ],
    )
    def test_supported_types(self, value):
        """Test that common static Python types are serialized for UID hashing."""
        ser = _serialize_static(value, "name")
        assert hash(ser)

    def test_hybrid_operator_avals_in_uid(self):
        """Test that non-wire hybrid operator aval signatures affect UID generation."""
        _, hybrid_tree1 = flatten(InnerOp(0.5, [0, 1, 2]))
        _, hybrid_tree2 = flatten(InnerOp(0.5, [0, 1]))
        kwargs = {
            "op_cls": HybridOp,
            "wire_lens": (),
            "static_args": _static_kwargs("hello"),
        }

        uid_three_wires = generate_uid(
            AbstractArray((), float),
            AbstractQubit(),
            AbstractQubit(),
            hybrid_trees=(hybrid_tree1,),
            hybrid_lens=(3,),
            **kwargs,
        )
        uid_two_wires = generate_uid(
            AbstractArray((), float),
            AbstractQubit(),
            hybrid_lens=(2,),
            hybrid_trees=(hybrid_tree2,),
            **kwargs,
        )
        assert uid_three_wires != uid_two_wires

    def test_modifiers_do_not_change_uid(self):
        """Test that op-level modifiers are spelled in the graphOpId name, not in the UID.

        A modified operator reached as a rule's resource must land on the same graph node as the
        same operator applied directly, so the UID has to ignore adjoint and control.
        """
        with qp.capture.pause():
            base = StaticOp("hello", wires=[0])
            variants = {
                "StaticOp{}{wires:1}{}": base,
                "Adjoint(StaticOp){}{wires:1}{}": qp.adjoint(base),
                "1C(StaticOp){}{wires:1}{}": qp.ctrl(base, control=[1]),
                "2C(Adjoint(StaticOp)){}{wires:1}{}": qp.ctrl(qp.adjoint(base), control=[1, 2]),
            }

        specializations = {
            name: OpSpecialization.from_operator(op) for name, op in variants.items()
        }
        base_uid = specializations["StaticOp{}{wires:1}{}"].uid

        for name, specialization in specializations.items():
            assert specialization.uid == base_uid
            assert specialization.serialize() == f"{name}[{base_uid}]"
            # The modifiers peel away to leave one shared base identity.
            assert specialization.base.serialize() == f"StaticOp{{}}{{wires:1}}{{}}[{base_uid}]"
