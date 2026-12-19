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

"""Unit tests for the python decompositions module."""

import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np
import pennylane2 as qp
import pytest
from jax.core import ShapedArray
from operator2_dummy_gates import (
    ArrayData,
    CompilableData,
    HybridNoOpArg,
    HybridOpArg,
    HybridOpArgs,
    HybridWires,
    MockQubitUnitary,
    MultiParams,
    MultiParamsCustom,
    MultipleRegisters,
    NoParams,
    NoParamsCustomOp,
    SingleParam,
    SingleParamCustomOp,
    StaticData,
    hybrid_op_args_decomp,
)
from pennylane2 import qnode
from pennylane2.core.operator import abstractify
from pennylane2.decomposition import (
    add_decomps,
    local_decomps,
    register_condition,
    register_resources,
)
from pennylane2.ops.op_math.adjoint2 import Adjoint2
from pennylane2.ops.op_math.controlled2 import ControlledOp2
from pennylane2.typing import AbstractArray, AbstractWires, Bool, Complex, Float, Int, Wire
from pennylane2.wires import Wires

from catalyst import qjit
from catalyst.compiler import _quantum_opt
from catalyst.decomposition import RuleLoweringWarning
from catalyst.decomposition.capture_session import RuleIdentity
from catalyst.decomposition.graph_op_id import (
    GraphOpID,
    add_ctrl_work_wires_to_id,
    build_graph_op_id,
)
from catalyst.decomposition.modifier_state import ModifierState
from catalyst.decomposition.on_demand_rules import (
    compile_on_demand_decomposition_rules,
)
from catalyst.decomposition.precompile_decomposition_rules import (
    precompile_decomp_rules,
)
from catalyst.decomposition.precompiled_rule_loading import ManifestEntries
from catalyst.decomposition.rule_arguments import (
    RuleTraceInputs,
    flatten_hybrid_args,
    ordered_kwarg_names,
    prepare_dynamic_op_kwargs,
    prepare_rule_arguments,
    rule_call_operands,
    symbolic_arguments,
    unpack_rule_operands,
)
from catalyst.decomposition.rule_preparation import (
    _adjoint_folds_to_base,
    _rule_allocates_work_wires,
    _rule_is_compatible,
    build_decomp_target_spec,
    build_registered_decomp_target_spec,
    collect_resources_for_op,
    collect_symbolic_resources,
    symbolic_op_name,
)
from catalyst.decomposition.type_utils import (
    SerializedGraphOpID,
    abstract_array_from_mlir_str,
    convert_item_to_mlir_type,
)
from catalyst.passes import graph_decomposition
from catalyst.utils.exceptions import CompileError
from catalyst.utils.runtime_environment import get_precompiled_manifest_path

Operator = getattr(qp.core, "Operator2", None) or qp.core.Operator


class TestGenericUtilities:
    """Tests for common decomposition rule lowering utilities."""

    @pytest.mark.parametrize(
        "call_kwargs, dynamic_shape, expected",
        [
            # A wire name that sorts before a param name (`reg` < `x`) must still place the param
            # first, matching the compiler's `func(qreg, param*, inWires*)` contract.
            ({"reg": 0, "x": 0}, {"x": None}, ["x", "reg"]),
            # Custom ops carry their params positionally, so only wires remain here (unchanged).
            ({"wires": 0}, {"0": None}, ["wires"]),
            # Parameters and wire registers retain their respective declaration orders.
            (
                {"reg2": 0, "reg1": 0, "a": 0, "b": 0},
                {"b": None, "a": None},
                ["b", "a", "reg2", "reg1"],
            ),
        ],
    )
    def test_ordered_kwarg_names_groups_params_before_wires(
        self, call_kwargs, dynamic_shape, expected
    ):
        """Parameters precede wire registers, preserving their respective declaration orders."""
        assert ordered_kwarg_names(call_kwargs, dynamic_shape) == expected

    def test_rule_call_operands_groups_wire_kwargs(self):
        """Rule calls use one base-wire operand after all parameter operands, in operand order."""
        call_args = (jnp.array(10.0),)
        call_kwargs = {
            "reg2": jnp.array([3, 4]),
            "empty_reg": jnp.array([], dtype=int),
            "reg1": jnp.array([0, 1, 2]),
            "z": jnp.array([12.0, 13.0], dtype=jnp.float32),
            "a": jnp.array(11.0j, dtype=jnp.complex64),
        }
        dynamic_shape = {"z": None, "a": None}
        wire_lens = {"reg2": 2, "empty_reg": 0, "reg1": 3}
        kwarg_names = ordered_kwarg_names(call_kwargs, dynamic_shape)
        ctrl_wires = jnp.array([5, 6])
        ctrl_values = jnp.array([True, False])

        trace_inputs = RuleTraceInputs(
            call_args=call_args,
            call_kwargs=call_kwargs,
            kwarg_names=kwarg_names,
            wire_lens=wire_lens,
            ctrl_wires=ctrl_wires,
            ctrl_values=ctrl_values,
        )
        operands = rule_call_operands(trace_inputs)

        assert operands == [
            AbstractArray((), jnp.float64),
            AbstractArray((2,), jnp.float32),
            AbstractArray((), jnp.complex64),
            AbstractArray((5,), jnp.int64),
            AbstractArray((2,), jnp.int64),
            AbstractArray((2,), jnp.bool_),
        ]

    def test_rule_call_operands_preserves_hybrid_leaf_order(self):
        """Hybrid leaves follow parameters and precede the base wires and control operands."""
        trace_inputs = RuleTraceInputs(
            call_args=(),
            call_kwargs={"theta": jnp.array(0.25), "wires": jnp.array([0, 1])},
            kwarg_names=["theta", "wires"],
            wire_lens={"wires": 2},
            ctrl_wires=jnp.array([2]),
            ctrl_values=jnp.array([False]),
            hybrid_leaves=(jnp.array([3.0, 4.0]), jnp.array([[5.0, 6.0], [7.0, 8.0]])),
        )

        operands = rule_call_operands(trace_inputs)

        assert operands == [
            AbstractArray((), jnp.float64),
            AbstractArray((2,), jnp.float64),
            AbstractArray((2, 2), jnp.float64),
            AbstractArray((2,), jnp.int64),
            AbstractArray((1,), jnp.int64),
            AbstractArray((1,), jnp.bool_),
        ]

    @pytest.mark.parametrize("x64", [False, True])
    def test_rule_call_operands_canonicalizes_wire_dtype(self, x64):
        """Grouped wire descriptors respect JAX's integer precision setting."""
        with jax.experimental.enable_x64(x64):
            trace_inputs = RuleTraceInputs(
                call_args=(),
                call_kwargs={
                    "wires": AbstractWires(2),
                    "work_wires": AbstractWires(1),
                },
                kwarg_names=["wires", "work_wires"],
                wire_lens={"wires": 2, "work_wires": 1},
            )

            assert rule_call_operands(trace_inputs) == [
                AbstractArray((3,), jnp.int64 if x64 else jnp.int32)
            ]

    @pytest.mark.parametrize("x64", [False, True])
    def test_rule_operands_without_wires_or_controls(self, x64):
        """A parameter-only rule retains an empty wire operand and reconstructs without controls."""
        trace_inputs = RuleTraceInputs(
            call_args=(np.float64(0.5),),
            call_kwargs={},
            kwarg_names=[],
            wire_lens={},
        )

        with jax.experimental.enable_x64(x64):
            operands = rule_call_operands(trace_inputs)
            assert operands == [
                AbstractArray((), np.float64),
                AbstractArray((0,), jnp.int64 if x64 else jnp.int32),
            ]

            args, kwargs, ctrl_wires, ctrl_values, work_wires = unpack_rule_operands(
                (np.float64(0.5), jnp.array([], dtype=int)),
                n_params=1,
                kwarg_names=[],
                wire_lens={},
                has_ctrl_wires=False,
            )

        assert len(args) == 1
        np.testing.assert_array_equal(args[0], 0.5)
        assert kwargs == {}
        assert ctrl_wires is None
        assert ctrl_values is None
        assert work_wires is None

    def test_unpack_rule_operands_restores_wire_kwargs(self):
        """Grouped base wires unpack into distinct registers, including an empty register."""
        wire_lens = {"reg2": 2, "empty_reg": 0, "reg1": 3}
        kwarg_names = ["a", "z", *wire_lens]
        operands = (
            jnp.array(10.0),
            jnp.array(11.0),
            jnp.array(12.0),
            jnp.array([3, 4, 0, 1, 2]),
            jnp.array([5, 6]),
            jnp.array([True, False]),
        )

        args, kwargs, ctrl_wires, ctrl_values, work_wires = unpack_rule_operands(
            operands, n_params=1, kwarg_names=kwarg_names, wire_lens=wire_lens, has_ctrl_wires=True
        )

        np.testing.assert_array_equal(args[0], 10.0)
        np.testing.assert_array_equal(kwargs["a"], 11.0)
        np.testing.assert_array_equal(kwargs["z"], 12.0)
        np.testing.assert_array_equal(kwargs["reg2"], [3, 4])
        np.testing.assert_array_equal(kwargs["empty_reg"], [])
        np.testing.assert_array_equal(kwargs["reg1"], [0, 1, 2])
        np.testing.assert_array_equal(ctrl_wires, [5, 6])
        np.testing.assert_array_equal(ctrl_values, [True, False])
        assert work_wires is None

    def test_rule_operands_round_trip_work_wires(self):
        """Control work wires are one grouped register and unpack back out of it."""
        call_kwargs = {"wires": jnp.array([0]), "ctrl_work_wires": jnp.array([3])}
        wire_lens = {"wires": 1, "ctrl_work_wires": 1}
        kwarg_names = ["wires"]

        operands = rule_call_operands(
            RuleTraceInputs(
                call_args=(),
                call_kwargs=call_kwargs,
                kwarg_names=kwarg_names,
                wire_lens=wire_lens,
                ctrl_wires=jnp.array([1, 2]),
                ctrl_values=jnp.array([True, False]),
            )
        )
        assert operands == [
            AbstractArray((2,), jnp.int64),
            AbstractArray((2,), jnp.int64),
            AbstractArray((2,), jnp.bool_),
        ]

        @jax.jit
        def unpack(*args):
            return unpack_rule_operands(args, 0, kwarg_names, wire_lens, has_ctrl_wires=True)

        compiled = unpack.lower(*operands).compile()
        _, kwargs, ctrl_wires, ctrl_values, work_wires = compiled(
            jnp.array([0, 3]), jnp.array([1, 2]), jnp.array([True, False])
        )

        np.testing.assert_array_equal(kwargs["wires"], [0])
        assert "ctrl_work_wires" not in kwargs
        np.testing.assert_array_equal(ctrl_wires, [1, 2])
        np.testing.assert_array_equal(ctrl_values, [True, False])
        np.testing.assert_array_equal(work_wires, [3])

    def test_unpack_rule_operands_restores_hybrid_arguments(self):
        """Hybrid leaves reconstruct their nested argument without consuming wire or control inputs."""
        hybrid_specs, _, _ = flatten_hybrid_args({"data": (Float[2], {"matrix": Float[2, 2]})})
        operands = (
            jnp.array(0.25),
            jnp.array([3.0, 4.0]),
            jnp.array([[5.0, 6.0], [7.0, 8.0]]),
            jnp.array([0, 1]),
            jnp.array([2]),
            jnp.array([False]),
        )

        args, kwargs, ctrl_wires, ctrl_values, work_wires = unpack_rule_operands(
            operands,
            n_params=0,
            kwarg_names=["theta", "wires"],
            wire_lens={"wires": 2},
            has_ctrl_wires=True,
            hybrid_specs=hybrid_specs,
        )

        assert args == ()
        np.testing.assert_array_equal(kwargs["theta"], 0.25)
        np.testing.assert_array_equal(kwargs["data"][0], [3.0, 4.0])
        np.testing.assert_array_equal(kwargs["data"][1]["matrix"], [[5.0, 6.0], [7.0, 8.0]])
        np.testing.assert_array_equal(kwargs["wires"], [0, 1])
        np.testing.assert_array_equal(ctrl_wires, [2])
        np.testing.assert_array_equal(ctrl_values, [False])
        assert work_wires is None

    def test_hybrid_operands_preserve_parameters_and_wires(self):
        """Nested parameters follow ordinary hybrid parameters; wires retain their mapping."""
        extra = {
            "unitary": abstractify(qp.RX(0.1, 0) @ qp.RY(0.2, 1)),
            "data": Float[2],
        }
        specs, dummies, closed = flatten_hybrid_args(extra)
        assert not closed
        assert all(isinstance(value, AbstractArray) for value in dummies)
        assert [dummy.shape for dummy in dummies] == [(2,), (), ()]
        _, kwargs, _, _, _ = unpack_rule_operands(
            (jnp.array([4.0, 5.0]), jnp.array(0.7), jnp.array(-0.2), jnp.array([3, 1])),
            n_params=0,
            kwarg_names=["unitary"],
            wire_lens={"unitary": 2},
            has_ctrl_wires=False,
            hybrid_specs=specs,
        )
        assert qp.math.allclose(kwargs["data"], [4.0, 5.0], rtol=0, atol=0)
        assert qp.math.allclose(
            qp.matrix(kwargs["unitary"], wire_order=[3, 1]),
            qp.matrix(qp.RX(0.7, 3) @ qp.RY(-0.2, 1), wire_order=[3, 1]),
            rtol=1e-7,
            atol=0,
        )

    def test_hybrid_operands_preserve_static_leaves(self):
        """Rebuilding a mixed hybrid argument preserves its static data and runtime values."""
        extra = {
            "mixed": {"angle": Float, "label": "rotation", "wires": Wire[2]},
            "static": ("unchanged", 7),
        }
        specs, dummies, closed = flatten_hybrid_args(extra)
        assert closed == {"static": ("unchanged", 7)}
        assert all(isinstance(value, AbstractArray) for value in dummies)
        assert len(dummies) == 1
        assert dummies[0].shape == ()

        for angle, wires in ((0.7, [3, 1]), (-0.2, [1, 4])):
            _, kwargs, _, _, _ = unpack_rule_operands(
                (jnp.array(angle), jnp.array(wires)),
                n_params=0,
                kwarg_names=["mixed"],
                wire_lens={"mixed": 2},
                has_ctrl_wires=False,
                hybrid_specs=specs,
            )
            assert kwargs["mixed"]["label"] == "rotation"
            assert qp.math.allclose(kwargs["mixed"]["angle"], angle, rtol=1e-7, atol=0)
            assert list(kwargs["mixed"]["wires"]) == wires

    def test_prepared_arguments_are_abstract(self):
        """Preparation describes parameters and wire counts without allocating dummy arrays."""
        kwargs = prepare_dynamic_op_kwargs(
            {"theta": ["tensor<f64>"], "matrix": ["tensor<2x3xcomplex<f64>>"]},
            wire_lens={"target": 3, "control": 2},
        )
        assert isinstance(kwargs["target"], AbstractWires)
        assert isinstance(kwargs["control"], AbstractWires)
        assert isinstance(kwargs["theta"], AbstractArray)
        assert isinstance(kwargs["matrix"], AbstractArray)
        assert kwargs == {
            "target": Wire[3],
            "control": Wire[2],
            "theta": Float,
            "matrix": Complex[2, 3],
        }

    @pytest.mark.parametrize("is_custom_op", [False, True])
    def test_rule_arguments_preserve_abstract_parameters(self, is_custom_op):
        """Custom parameters are scalar f64 specifications; general parameters stay named."""
        name = "0" if is_custom_op else "theta"
        prepared = prepare_dynamic_op_kwargs({name: ["f64"]}, {"wires": 2})

        args, kwargs = prepare_rule_arguments(prepared, is_custom_op)

        assert kwargs["wires"] == Wire[2]
        if is_custom_op:
            assert args == (AbstractArray((), np.float64),)
            assert list(kwargs) == ["wires"]
        else:
            assert args == ()
            assert kwargs["theta"] == AbstractArray((), np.float64)

    def test_build_graph_op_id(self):
        """The shared builder canonicalizes every frontend identity component."""
        op_id = build_graph_op_id(
            "Example",
            {"z": ["f64"], "a": ["i1"]},
            {"right": 2, "left": 1},
            {"label": "value"},
            modifiers=ModifierState(adjoint=True, control_count=2),
            uid=7,
        )

        assert op_id == '2C(Adjoint(Example)){a:[i1],z:[f64]}{left:1,right:2}{label = "value"}[7]'

    def test_build_graph_op_id_with_work_wires(self):
        """Control work wires are spelled in the wire and static-data groups, in sorted order."""
        op_id = build_graph_op_id(
            "Example",
            {},
            {"wires": 1},
            {"label": "value"},
            modifiers=ModifierState(control_count=3, num_work_wires=2, work_wire_type="zeroed"),
        )

        assert op_id == (
            "3C(Example){}{ctrl_work_wires:2,wires:1}"
            '{ctrl_work_wire_type = "zeroed", label = "value"}'
        )

    @pytest.mark.parametrize(
        "components, adjoint, uid",
        [
            (("S", {}, {"wires": 1}, {}), False, None),
            (("RX", {"0": ["f64"]}, {"wires": 1}, {}), True, None),
            (("PauliRot", {"theta": ["f64"]}, {"wires": 3}, {"pauli_word": "XYZ"}), False, None),
            (("Hybrid", {}, {"cwires": 2, "z": 1}, {}), False, 42),
        ],
    )
    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    def test_add_ctrl_work_wires_to_id_matches_builder(
        self, components, adjoint, uid, work_wire_type
    ):
        """Splicing work wires into a finished id agrees with building the id with them."""
        controls = ModifierState(adjoint, 2)
        controlled_id = build_graph_op_id(*components, modifiers=controls, uid=uid)
        expected = build_graph_op_id(
            *components, modifiers=ModifierState(adjoint, 2, 3, work_wire_type), uid=uid
        )

        assert add_ctrl_work_wires_to_id(controlled_id, 3, work_wire_type) == expected
        assert add_ctrl_work_wires_to_id(controlled_id, 0, work_wire_type) == controlled_id

    def test_add_ctrl_work_wires_to_id_rejects_repeated_work_wires(self):
        """An id already spelling control work wires is not given a second set."""
        op_id = ModifierState(False, 2, 1, "zeroed").wrap_id("S{}{wires:1}{}")

        assert op_id == '2C(S){}{ctrl_work_wires:1,wires:1}{ctrl_work_wire_type = "zeroed"}'
        with pytest.raises(ValueError, match="already spells control work wires"):
            add_ctrl_work_wires_to_id(op_id, 1, "zeroed")

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"control_count": -1}, "cannot be negative"),
            ({"control_count": 1, "num_work_wires": -1}, "cannot be negative"),
            ({"num_work_wires": 1}, "require at least one control"),
        ],
    )
    def test_modifier_state_rejects_invalid_counts(self, kwargs, match):
        """Work wires belong to controls, so there cannot be any without a control."""
        with pytest.raises(ValueError, match=match):
            ModifierState(**kwargs)

    def test_modifier_state_normalizes_type_without_work_wires(self):
        """A work wire type is meaningless without work wires, so it does not tell states apart."""
        assert ModifierState(True, 2, 0, "zeroed") == ModifierState(True, 2)
        assert ModifierState(True, 2, 0, "zeroed").work_wire_type == "borrowed"
        assert ModifierState(False, 2, 1, "zeroed") != ModifierState(False, 2, 1, "borrowed")

    @pytest.mark.parametrize(
        "outer, inner, expected",
        [
            (ModifierState(adjoint=True), ModifierState(adjoint=True), ModifierState()),
            (ModifierState(adjoint=True), ModifierState(False, 2), ModifierState(True, 2)),
            (
                ModifierState(False, 1, 1, "zeroed"),
                ModifierState(False, 2, 2, "zeroed"),
                ModifierState(False, 3, 3, "zeroed"),
            ),
            (
                ModifierState(False, 1, 1, "zeroed"),
                ModifierState(False, 2, 2, "borrowed"),
                ModifierState(False, 3, 3, "borrowed"),
            ),
            # A layer without work wires has no say in their type.
            (
                ModifierState(False, 1),
                ModifierState(False, 2, 2, "zeroed"),
                ModifierState(False, 3, 2, "zeroed"),
            ),
        ],
    )
    def test_modifier_state_compose(self, outer, inner, expected):
        """Adjoints cancel pairwise, while controls and work wires add, merging their types the way
        PennyLane does."""
        assert outer.compose(inner) == expected
        assert inner.compose(outer) == expected

    @pytest.mark.parametrize(
        "modifiers, expected",
        [
            (ModifierState(), 'PauliRot{}{wires:2}{pauli_word = "XY"}'),
            (ModifierState(adjoint=True), 'Adjoint(PauliRot){}{wires:2}{pauli_word = "XY"}'),
            (ModifierState(False, 2), '2C(PauliRot){}{wires:2}{pauli_word = "XY"}'),
            (ModifierState(True, 2), '2C(Adjoint(PauliRot)){}{wires:2}{pauli_word = "XY"}'),
            (
                ModifierState(True, 1, 2, "zeroed"),
                "1C(Adjoint(PauliRot)){}{ctrl_work_wires:2,wires:2}"
                '{ctrl_work_wire_type = "zeroed", pauli_word = "XY"}',
            ),
        ],
    )
    def test_wrap_modifiers_id_matches_builder(self, modifiers, expected):
        """Wrapping modifiers around a finished id agrees with building the id with them."""
        components = ("PauliRot", {}, {"wires": 2}, {"pauli_word": "XY"})

        assert modifiers.wrap_id(build_graph_op_id(*components)) == expected
        assert build_graph_op_id(*components, modifiers=modifiers) == expected

    @pytest.mark.parametrize(
        "mlir_str, dtype, shape",
        [
            ("i1", "bool", ()),
            ("i8", "int8", ()),
            ("i16", "int16", ()),
            ("i32", "int32", ()),
            ("i64", "int64", ()),
            ("f16", "float16", ()),
            ("f32", "float32", ()),
            ("f64", "float64", ()),
            ("complex<f64>", "complex128", ()),
            ("complex<f32>", "complex64", ()),
            ("tensor<i1>", "bool", ()),
            ("tensor<f64>", "float64", ()),
            ("tensor<0xf32>", "float32", (0,)),
            ("tensor<1xi1>", "bool", (1,)),
            ("tensor<2xi64>", "int64", (2,)),
            ("tensor<3x4xf64>", "float64", (3, 4)),
            ("tensor<3x4xcomplex<f64>>", "complex128", (3, 4)),
            ("tensor<2x3x4xcomplex<f32>>", "complex64", (2, 3, 4)),
        ],
    )
    def test_abstract_array_from_mlir_str(self, mlir_str, dtype, shape):
        """MLIR scalar and tensor strings retain their shape and dtype as abstract arrays."""
        result = abstract_array_from_mlir_str(mlir_str)
        assert isinstance(result, AbstractArray)
        assert result.dtype == dtype
        assert result.shape == shape

    @pytest.mark.parametrize(
        "value",
        [
            int,
            np.dtype("float64"),
            Float,
            ShapedArray((), float),
            np.array([1.0]),
            ["f64"],
            ("f64",),
        ],
    )
    def test_abstract_array_from_mlir_str_rejects_non_strings(self, value):
        """Python types, array objects, and containers must not be parsed as MLIR strings."""
        with pytest.raises(TypeError, match="Expected an MLIR type string"):
            abstract_array_from_mlir_str(value)

    @pytest.mark.parametrize(
        "mlir_str", ["float64", "tensor<2xf64", "tensor<2xf64>extra", "tensor<?xf64>"]
    )
    def test_abstract_array_from_mlir_str_rejects_unsupported_types(self, mlir_str):
        """Malformed strings and unsupported dynamic shapes fail explicitly."""
        with pytest.raises(ValueError, match="Unsupported MLIR array type"):
            abstract_array_from_mlir_str(mlir_str)

    @pytest.mark.parametrize("types", [[], ["f64", "f64"]])
    def test_prepared_arguments_require_one_mlir_type(self, types):
        """Each dynamic argument has one complete type rather than an expanded element list."""
        with pytest.raises(ValueError):
            prepare_dynamic_op_kwargs({"theta": types}, {})

    @pytest.mark.parametrize(
        "item, is_special_lowering, mlir_type",
        [
            (Float, True, "f64"),  # custom op is always float
            (Float, False, "tensor<f64>"),
            (Int, False, "tensor<i64>"),
            (Bool, False, "tensor<i1>"),
            (Complex, False, "tensor<complex<f64>>"),
            (Float[1], False, "tensor<1xf64>"),
            (Float[2], False, "tensor<2xf64>"),
            (Int[3], False, "tensor<3xi64>"),
            (Bool[4], False, "tensor<4xi1>"),
            (Complex[5], False, "tensor<5xcomplex<f64>>"),
            (Float[2, 2], False, "tensor<2x2xf64>"),
            (Complex[3, 4, 5], False, "tensor<3x4x5xcomplex<f64>>"),
        ],
    )
    def test_convert_item_to_mlir_type(self, item, is_special_lowering, mlir_type):
        assert convert_item_to_mlir_type(item, is_special_lowering) == mlir_type

    @pytest.mark.parametrize(
        "op, id",
        [
            (NoParams(Wires(0)), "NoParams{}{reg:1}{}"),
            (NoParamsCustomOp(Wires([0, 1])), "NoParamsCustomOp{}{wires:2}{}"),
            (SingleParam(Float, Wires([2, 3])), "SingleParam{x:[tensor<f64>]}{reg:2}{}"),
            (
                CompilableData(True, 3.14, "string", Wires([0, 1])),
                'CompilableData{}{wires:2}{a = true, b = 3.140000e+00 : f64, thing = "string"}',
            ),
            (
                ArrayData(np.array([1, 2, 3]), Wires([0, 1])),
                "ArrayData{}{wires:2}{angles = dense<[1, 2, 3]> : tensor<3xi64>}",
            ),
            (
                # An array of one repeated value takes MLIR's splat shorthand in the id too.
                ArrayData(np.array([[7, 7], [7, 7]], dtype=np.int8), Wires([0, 1])),
                "ArrayData{}{wires:2}{angles = dense<7> : tensor<2x2xi8>}",
            ),
            (
                MultipleRegisters(Wires([0, 1, 2]), Wires([3, 4])),
                "MultipleRegisters{}{reg1:3,reg2:2}{}",
            ),
            (
                MultiParams(Wires([0, 2, 3]), Complex, Int, Float[2]),
                "MultiParams{a:[tensor<complex<f64>>],b:[tensor<i64>],c:[tensor<2xf64>]}{reg:3}",
            ),
            (qp.MultiRZ(Float, Wires([0, 2, 3, 4])), "MultiRZ{theta:[f64]}{wires:4}{}"),
            (
                qp.PauliRot(Float, "XYZ", Wires([1, 2, 3])),
                'PauliRot{theta:[f64]}{wires:3}{pauli_word = "XYZ"}',
            ),
            (StaticData("mylabel", Wires([0, 1])), "StaticData{}{reg:2}{}["),
            (
                HybridWires(Wires([0, 1, 2])),
                "HybridWires{}{cwires:3}{}[",
            ),  # NOTE: open brace to match uid
            (
                HybridOpArg(Float, StaticData("innerop", Wires(0)), Wires([2, 3]), 12),
                "HybridOpArg{angle:[tensor<f64>]}{cwires:2,op:1}{}[",
                # NOTE: open brace to match uid
            ),
            # Numeric hybrid leaves land in the param group (matching lowering param_map), and
            # contribute no qubits so they are absent from wire_lens.
            (
                HybridNoOpArg(Float[2], Wires(0)),
                "HybridNoOpArg{angles:[tensor<2xf64>]}{wires:1}{}[",
            ),
            (
                qp.Rot(Bool, Int, Float, Wires(0)),
                "Rot{0:[f64],1:[f64],2:[f64]}{wires:1}{}",
            ),  # custom ops should be promoted to f64
            # An integer param is a custom-op param like a float one: the lowering widens it to
            # f64, matching `_is_custom_op` in qref_operator2_primitives.py.
            (SingleParamCustomOp(Int, Wires(0)), "SingleParamCustomOp{0:[f64]}{wires:1}{}"),
            # wires is not the last signature parameter, so this is not a custom op even though
            # the dynamic args are scalar int/float (same criterion as the lowering).
            (
                MultiParamsCustom(Wires(0), Float, Int, Float),
                "MultiParamsCustom{a:[tensor<f64>],b:[tensor<i64>],c:[tensor<f64>]}{wires:1}{}",
            ),
            # `qref.unitary` takes a complex matrix and carries no static data, so a real matrix
            # still spells complex and `unitary_check` is left out.
            (
                qp.QubitUnitary(np.eye(2), Wires(0)),
                "QubitUnitary{U:[tensor<2x2xcomplex<f64>>]}{wires:1}{}",
            ),
            (
                qp.QubitUnitary(np.eye(4, dtype=complex), Wires([0, 1])),
                "QubitUnitary{U:[tensor<4x4xcomplex<f64>>]}{wires:2}{}",
            ),
        ],
    )
    def test_GraphOpId(self, op, id):
        """Test that GraphOpIds are generated correctly by the frontend."""
        # NOTE: use startswith to match ops with uids/extra_data
        # Pylint does not infer str methods on NewType values.
        assert str.startswith(GraphOpID(op).getGraphOpId(), id)

    @pytest.mark.parametrize(
        "op, name",
        [
            (qp.ops.Prod2((qp.X(0), qp.Z(1))), "Prod2"),
            (qp.pow(qp.X(0), 2), "Pow2"),
        ],
    )
    def test_graph_op_id_uses_class_name(self, op, name):
        """Graph IDs use class names, including for display and instance-dependent names."""
        assert GraphOpID(op).getGraphOpId().partition("{")[0] == name

    @pytest.mark.parametrize(
        "op, expected_adjoint, expected_controls",
        [
            (qp.S(Wire[1]), False, 0),
            (qp.adjoint(qp.S(Wire[1])), True, 0),
            (qp.adjoint(qp.adjoint(qp.S(Wire[1]))), False, 0),  # adjoints cancel
            (qp.ctrl(qp.S(Wire[1]), Wire[2]), False, 2),
            (qp.ctrl(qp.adjoint(qp.S(Wire[1])), Wire[1]), True, 1),
            (qp.adjoint(qp.ctrl(qp.S(Wire[1]), Wire[1])), True, 1),  # the non-canonical nesting
            # A concrete controlled class is an operator in its own right, not a wrapper.
            (qp.CH(Wire[2]), False, 0),
        ],
    )
    def test_peel_modifiers(self, op, expected_adjoint, expected_controls):
        """Test GraphOpID separates a symbolic operator into its base and the modifiers on it."""

        base, modifiers = ModifierState.peel_modifiers(op)

        assert modifiers == ModifierState(expected_adjoint, expected_controls)
        assert not isinstance(base, (Adjoint2, ControlledOp2))

    def test_peeled_identity_describes_the_base(self):
        """Test the identity components of a symbolic operator are the base operator's, since the
        base is what the compiler names and what owns the decomposition rules."""

        wrapped = GraphOpID(qp.ctrl(qp.adjoint(qp.RX(Float, Wire[1])), Wire[2]))
        base = GraphOpID(qp.RX(Float, Wire[1]))

        assert wrapped.operator_name == base.operator_name == "RX"
        assert wrapped.wire_lens == base.wire_lens == {"wires": 1}
        assert wrapped.dynamic_shape == base.dynamic_shape
        assert wrapped.is_custom_op == base.is_custom_op
        assert wrapped.getBaseGraphOpId() == base.getGraphOpId() == "RX{0:[f64]}{wires:1}{}"

    @pytest.mark.parametrize(
        "op, caller_adjoint, caller_controls, expected",
        [
            # The operator's own modifiers, with the caller applying none.
            (qp.adjoint(qp.S(Wire[1])), False, 0, "Adjoint(S){}{wires:1}{}"),
            # The caller's modifiers, on a plain operator.
            (qp.S(Wire[1]), True, 2, "2C(Adjoint(S)){}{wires:1}{}"),
            # Both, composed: control outermost, and the two adjoints cancel.
            (qp.adjoint(qp.S(Wire[1])), True, 1, "1C(S){}{wires:1}{}"),
            (qp.ctrl(qp.S(Wire[1]), Wire[1]), False, 1, "2C(S){}{wires:1}{}"),
            # Either nesting of the same operator spells the one canonical id.
            (qp.ctrl(qp.adjoint(qp.S(Wire[1])), Wire[1]), False, 0, "1C(Adjoint(S)){}{wires:1}{}"),
            (qp.adjoint(qp.ctrl(qp.S(Wire[1]), Wire[1])), False, 0, "1C(Adjoint(S)){}{wires:1}{}"),
        ],
    )
    def test_graph_op_id_composes_modifiers(self, op, caller_adjoint, caller_controls, expected):
        """Test the modifiers the caller applies compose with the ones the operator carried rather
        than wrapping an already-wrapped id a second time."""

        op_id = GraphOpID(op).getGraphOpId(ModifierState(caller_adjoint, caller_controls))

        assert op_id == expected

    @pytest.mark.parametrize(
        "op, expected",
        [
            (qp.ctrl(qp.S(Wire[1]), Wire[2]), "2C(S){}{wires:1}{}"),
            (
                qp.ctrl(qp.S(Wire[1]), Wire[3], work_wires=Wire[2], work_wire_type="zeroed"),
                '3C(S){}{ctrl_work_wires:2,wires:1}{ctrl_work_wire_type = "zeroed"}',
            ),
            (
                qp.adjoint(qp.ctrl(qp.S(Wire[1]), Wire[1], work_wires=Wire[1])),
                '1C(Adjoint(S)){}{ctrl_work_wires:1,wires:1}{ctrl_work_wire_type = "borrowed"}',
            ),
            (
                qp.ctrl(
                    qp.PauliRot(Float, "XY", Wire[2]),
                    Wire[1],
                    work_wires=Wire[1],
                    work_wire_type="zeroed",
                ),
                "1C(PauliRot){theta:[f64]}{ctrl_work_wires:1,wires:2}"
                '{ctrl_work_wire_type = "zeroed", pauli_word = "XY"}',
            ),
        ],
    )
    def test_graph_op_id_spells_control_work_wires(self, op, expected):
        """Test the work wires a controlled operator carries are part of its identity."""

        assert GraphOpID(op).getGraphOpId() == expected
        assert GraphOpID(op).getBaseGraphOpId() == GraphOpID(op.base).getBaseGraphOpId()

    @pytest.mark.parametrize(
        "own_type, caller_type, expected_type",
        [
            ("zeroed", "zeroed", "zeroed"),
            ("zeroed", "borrowed", "borrowed"),
            ("borrowed", "zeroed", "borrowed"),
        ],
    )
    def test_graph_op_id_composes_work_wires(self, own_type, caller_type, expected_type):
        """Test the work wires the caller applies add to the operator's own, and that a single
        borrowed contribution makes the whole set borrowed, as PennyLane merges them."""

        op = qp.ctrl(qp.S(Wire[1]), Wire[1], work_wires=Wire[1], work_wire_type=own_type)
        op_id = GraphOpID(op).getGraphOpId(ModifierState(False, 1, 2, caller_type))

        assert op_id == (
            f'2C(S){{}}{{ctrl_work_wires:3,wires:1}}{{ctrl_work_wire_type = "{expected_type}"}}'
        )

    def test_peel_modifiers_reads_work_wires(self):
        """Test the work wires are read off every control layer, with none on a plain operator."""

        _, modifiers = ModifierState.peel_modifiers(qp.ctrl(qp.S(Wire[1]), Wire[1]))
        assert modifiers == ModifierState(False, 1)

        op = qp.adjoint(
            qp.ctrl(qp.S(Wire[1]), Wire[1], work_wires=Wire[2], work_wire_type="zeroed")
        )
        _, modifiers = ModifierState.peel_modifiers(op)
        assert modifiers == ModifierState(True, 1, 2, "zeroed")

    def test_wrapper_operator(self, mocker):
        """Resource collection failures leave a valid empty captured module."""
        mock_decomp = mocker.MagicMock()
        mock_decomp.name = "FakeRuleName"
        mock_decomp.resource_only = False
        mock_decomp.get_work_wire_spec.return_value.total = 0
        mock_decomp.compute_resources.side_effect = ValueError("Fake Resource Related Error")

        mocker.patch("pennylane2.decomposition.list_decomps", return_value=[mock_decomp])

        with pytest.warns(RuleLoweringWarning, match="Failed to get resources"):
            res = compile_on_demand_decomposition_rules(
                [
                    {
                        "op_name": "NoParams",
                        "op_id": "NoParams{}{reg:1}{}",
                        "dynamic_shape": {},
                        "wire_lens": {"reg": 1},
                        "static_data": {},
                    }
                ]
            )
        assert isinstance(res, str)

    def test_wrapper_passes_compilable_data_to_conditions(self, mocker):
        """Test that decomposition conditions receive compilable operator data."""
        mock_decomp = mocker.MagicMock()
        mock_decomp.name = "FakeRuleName"
        mock_decomp.resource_only = False
        mock_decomp.get_work_wire_spec.return_value.total = 0
        mock_decomp.compute_resources.return_value.gate_counts = {}
        mock_decomp.is_applicable.side_effect = (
            lambda *, wires, a, b, thing: a and b == 3.14 and thing == "string"
        )

        mocker.patch("pennylane2.decomposition.list_decomps", return_value=[mock_decomp])

        res = compile_on_demand_decomposition_rules(
            [
                {
                    "op_name": "CompilableData",
                    "op_id": 'CompilableData{}{wires:2}{a = true, b = 3.140000e+00 : f64, thing = "string"}',
                    "dynamic_shape": {},
                    "wire_lens": {"wires": 2},
                    "static_data": {"a": True, "b": 3.14, "thing": "string"},
                }
            ],
        )

        assert "FakeRuleName" in res
        mock_decomp.is_applicable.assert_called_once()
        call_kwargs = mock_decomp.is_applicable.call_args.kwargs
        assert call_kwargs["a"] is True
        assert call_kwargs["b"] == 3.14
        assert call_kwargs["thing"] == "string"

        assert call_kwargs["wires"] == Wire[2]

    def test_rule_with_unreadable_work_wire_spec_is_excluded(self):
        """A rule whose work-wire spec cannot be read is excluded, with a warning.

        We cannot tell whether such a rule allocates work wires, so it is conservatively treated
        as one that does, matching how a rule whose ``is_applicable`` raises is handled.
        """

        @register_resources(lambda wires: {qp.X(Wire[1]): 1})
        def raises_on_spec(wires):
            qp.X(wires[0:1])

        raises_on_spec.get_work_wire_spec = lambda *args, **kwargs: 1 / 0

        with pytest.raises(ZeroDivisionError):
            _rule_allocates_work_wires(raises_on_spec, wires=Wires([0]))

        with pytest.warns(RuleLoweringWarning, match="could not read its work-wire spec"):
            assert not _rule_is_compatible("MockOp", raises_on_spec, wires=Wires([0]))

    def test_collect_resources_preserves_change_op_basis(self):
        """Resources retain the captured basis-change node when collected outside capture."""
        kwargs = prepare_dynamic_op_kwargs({"0": ["f64"]}, {"wires": 1})

        with qp.capture.toggle_ctx(False):
            collected_rules = collect_resources_for_op("RZ", kwargs, is_custom_op=True)

        collected = next(rule for rule in collected_rules if rule.source_rule.name == "to_rx_cliff")
        basis_change = qp.ops.ChangeOpBasis2(qp.H(Wire[1]), qp.RX(Float, Wire[1]), qp.H(Wire[1]))
        assert collected.resource_counts_by_op == {basis_change: 1}
        assert collected.resource_counts_by_id == {GraphOpID(basis_change).getGraphOpId(): 1}

    def test_collect_symbolic_resources_preserves_change_op_basis(self):
        """Registered symbolic rules retain the same basis-change node as the captured body."""
        basis_change = qp.ops.ChangeOpBasis2(qp.H(Wire[1]), qp.X(Wire[1]), qp.H(Wire[1]))

        @register_resources({basis_change: 1})
        def symbolic_rule(base):
            qp.change_op_basis(qp.H(base.wires), qp.X(base.wires), qp.H(base.wires))

        with local_decomps():
            add_decomps("Adjoint(NoParams)", symbolic_rule)
            with qp.capture.toggle_ctx(False):
                collected_rules, _ = collect_symbolic_resources(
                    NoParams,
                    "NoParams",
                    prepare_dynamic_op_kwargs({}, {"reg": 1}),
                    False,
                    kind="adjoint",
                )

        (collected,) = collected_rules
        assert collected.source_rule is symbolic_rule
        assert collected.resource_counts_by_op == {basis_change: 1}
        assert collected.resource_counts_by_id == {GraphOpID(basis_change).getGraphOpId(): 1}


class TestCollectedResources:
    """Resource collection returns complete records in registry order."""

    @pytest.mark.parametrize("kind", ["distributed", "adjoint", "control"])
    @pytest.mark.parametrize("estimate_decomps", [False, True])
    @pytest.mark.parametrize("applicable", [False, True])
    def test_resource_only_rules(self, kind, estimate_decomps, applicable, mocker):
        """Only estimation probes resource-only rules, and their conditions still apply."""
        rule = qp.decomposition.DecompositionRule(
            resources={qp.X(Wire[1]): 2},
            conditions=lambda **_: applicable,
            name="resource_only",
        )
        condition = mocker.spy(rule, "is_applicable")
        resources = mocker.spy(rule, "compute_resources")
        kwargs = prepare_dynamic_op_kwargs({}, {"reg": 1})
        lookup_name = "NoParams" if kind == "distributed" else symbolic_op_name("NoParams", kind)

        with local_decomps():
            add_decomps(lookup_name, rule)
            if kind == "distributed":
                collected = collect_resources_for_op(
                    "NoParams", kwargs, op_cls=NoParams, estimate_decomps=estimate_decomps
                )
            else:
                collected, _ = collect_symbolic_resources(
                    NoParams,
                    "NoParams",
                    kwargs,
                    False,
                    kind=kind,
                    ctrl_wires=(1,) if kind == "control" else (),
                    ctrl_values=(True,) if kind == "control" else (),
                    estimate_decomps=estimate_decomps,
                )

        assert condition.call_count == int(estimate_decomps)
        assert resources.call_count == int(estimate_decomps and applicable)
        assert [item.source_rule for item in collected] == (
            [rule] if estimate_decomps and applicable else []
        )
        if collected:
            assert collected[0].resource_counts_by_id == {"PauliX{}{wires:1}{}": 2}

    @pytest.mark.parametrize("kind", ["distributed", "adjoint", "control"])
    @pytest.mark.parametrize("failure_stage", ["compute_resources", "graph_op_id"])
    def test_failed_collection_keeps_successful_rules(self, kind, failure_stage, mocker):
        """A failed rule is omitted without losing populated or empty resource results."""

        @register_resources({qp.X(Wire[1]): 2})
        def populated_rule(**_):
            pass

        @register_resources({qp.Z(Wire[1]): 1})
        def failing_rule(**_):
            pass

        @register_resources({})
        def empty_rule(**_):
            pass

        if failure_stage == "compute_resources":
            mocker.patch.object(
                failing_rule, "compute_resources", side_effect=ValueError("resource failure")
            )
        else:
            original_get_id = GraphOpID.getGraphOpId

            def get_id(op_id, *args, **kwargs):
                if op_id.operator_name == "PauliZ":
                    raise ValueError("resource failure")
                return original_get_id(op_id, *args, **kwargs)

            mocker.patch.object(GraphOpID, "getGraphOpId", autospec=True, side_effect=get_id)

        kwargs = prepare_dynamic_op_kwargs({}, {"reg": 2})
        lookup_name = "NoParams" if kind == "distributed" else symbolic_op_name("NoParams", kind)
        with local_decomps():
            add_decomps(lookup_name, populated_rule, failing_rule, empty_rule)
            with pytest.warns(
                RuleLoweringWarning,
                match="Failed to get resources for the failing_rule decomposition rule: resource failure",
            ) as recorded:
                if kind == "distributed":
                    collected_rules = collect_resources_for_op(
                        "NoParams", kwargs, op_cls=NoParams, modifiers=ModifierState(True, 1)
                    )
                else:
                    collected_rules, _ = collect_symbolic_resources(
                        NoParams,
                        "NoParams",
                        kwargs,
                        False,
                        kind=kind,
                        ctrl_wires=(2,) if kind == "control" else (),
                        ctrl_values=(True,) if kind == "control" else (),
                    )

        assert len(recorded) == 1
        populated, empty = collected_rules
        assert populated.source_rule is populated_rule
        assert populated.resource_counts_by_op == {qp.X(Wire[1]): 2}
        resource_id = (
            "1C(Adjoint(PauliX)){}{wires:1}{}" if kind == "distributed" else "PauliX{}{wires:1}{}"
        )
        assert populated.resource_counts_by_id == {resource_id: 2}
        assert empty.source_rule is empty_rule
        assert empty.resource_counts_by_op == {}
        assert empty.resource_counts_by_id == {}


class TestPrecompiled:
    """Tests for precompiled decomposition rules."""

    def test_builtin_rules_are_precompiled(self, tmp_path):
        """Built-in rules omitted from trace-time MLIR are present in the precompiled bytecode."""
        bytecode_path = tmp_path / "rules.mlirbc"
        precompile_decomp_rules(bytecode_path)

        bytecode = _quantum_opt("--empty", str(bytecode_path))
        expected_rules = [
            ("to_paulirot", "RZ{0:[f64]}{wires:1}{}"),
            ("to_rot", "RZ{0:[f64]}{wires:1}{}"),
            ("cnot_ladder", "MultiRZ{theta:[f64]}{wires:1}{}"),
            ("cnot_ladder", "MultiRZ{theta:[f64]}{wires:2}{}"),
            (
                "basis_change_multirz",
                "PauliRot{theta:[f64]}{wires:1}{pauli_word = \\22Z\\22}",
            ),
            (
                "basis_change_multirz",
                "PauliRot{theta:[f64]}{wires:2}{pauli_word = \\22XX\\22}",
            ),
        ]

        for frontend_name, target_gate in expected_rules:
            assert any(
                f'frontend_name = "{frontend_name}"' in line
                and f'target_gate = "{target_gate}"' in line
                for line in bytecode.splitlines()
            ), f"Missing precompiled rule {frontend_name!r} for {target_gate!r}"

    def test_precompile_writes_hash_to_manifest(self, mocker, tmp_path):
        """The manifest contains the hash of the associated bytecode."""
        # this test doesn't need any actual rules
        mocker.patch("pennylane2.decomposition.signature_registry", return_value={})
        compiler = mocker.patch(
            "catalyst.decomposition.precompile_decomposition_rules._quantum_opt",
            return_value=b"bytecode",
        )
        bytecode_path = tmp_path / "nested" / "rules.mlirbc"

        precompile_decomp_rules(str(bytecode_path))

        compiler.assert_called_once()
        manifest = json.loads(get_precompiled_manifest_path(bytecode_path).read_text())
        assert bytecode_path.read_bytes() == b"bytecode"
        assert manifest == {
            ManifestEntries.PRECOMPILED_BYTECODE_HASH: hashlib.sha256(b"bytecode").hexdigest(),
            ManifestEntries.PRECOMPILED_RULES: [],
        }

    def test_failed_rules_are_not_written(self, mocker, tmp_path):
        """A rule that fails compilation should be omitted from the bytecode and manifest."""

        @register_resources({})
        def failing_rule(reg):
            del reg
            raise RuntimeError("intentional capture failure")

        mocker.patch(
            "pennylane2.decomposition.signature_registry",
            return_value={NoParams: {NoParams(reg=Wire[1])}},
        )
        bytecode_path = tmp_path / "rules.mlirbc"

        with local_decomps():
            add_decomps(NoParams, failing_rule)
            with pytest.warns(RuleLoweringWarning, match="intentional capture failure"):
                precompile_decomp_rules(bytecode_path)

        bytecode = _quantum_opt("--empty", str(bytecode_path))
        manifest = json.loads(get_precompiled_manifest_path(bytecode_path).read_text())
        assert "failing_rule" not in bytecode
        assert manifest[ManifestEntries.PRECOMPILED_RULES] == []

    def test_failed_rules_dont_block_successful_rules(self, mocker, tmp_path):
        """A failed rules does not prevent a successful rule for the same op from being registered."""

        @register_resources({NoParamsCustomOp(wires=Wire[1]): 1})
        def good_rule(reg):
            NoParamsCustomOp(wires=reg)

        @register_resources({})
        def failing_rule(reg):
            del reg
            raise RuntimeError("intentional capture failure")

        mocker.patch(
            "pennylane2.decomposition.signature_registry",
            return_value={NoParams: {NoParams(reg=Wire[1])}},
        )
        bytecode_path = tmp_path / "rules.mlirbc"

        with local_decomps():
            add_decomps(NoParams, good_rule, failing_rule)
            with pytest.warns(RuleLoweringWarning, match="intentional capture failure"):
                precompile_decomp_rules(bytecode_path)

        bytecode = _quantum_opt("--empty", str(bytecode_path))
        manifest = json.loads(get_precompiled_manifest_path(bytecode_path).read_text())
        assert "good_rule" in bytecode
        assert "failing_rule" not in bytecode
        assert {rule["frontend_name"] for rule in manifest[ManifestEntries.PRECOMPILED_RULES]} == {
            "good_rule"
        }
        assert {rule["target_gate"] for rule in manifest[ManifestEntries.PRECOMPILED_RULES]} == {
            "NoParams{}{reg:1}{}",
            "Adjoint(NoParams){}{reg:1}{}",
        }

    def test_precompile_registers_variants(self, mocker, tmp_path):
        """Precompilation includes descendants and synthesized modifier variants."""

        @register_resources({SingleParam(x=Float, reg=Wire[1]): 1})
        def root_to_single(reg):
            SingleParam(x=0.5, reg=reg)

        @register_resources({NoParamsCustomOp(wires=Wire[1]): 1})
        def single_to_leaf(x, reg):
            del x
            NoParamsCustomOp(wires=reg)

        mocker.patch(
            "pennylane2.decomposition.signature_registry",
            return_value={NoParams: {NoParams(reg=Wire[1])}},
        )

        bytecode_path = tmp_path / "bytecode.mlirbc"
        with local_decomps():
            add_decomps(NoParams, root_to_single)
            add_decomps(SingleParam, single_to_leaf)
            precompile_decomp_rules(bytecode_path)

        bytecode = _quantum_opt("--empty", str(bytecode_path))
        assert 'target_gate = "NoParams{}{reg:1}{}"' in bytecode
        assert 'target_gate = "SingleParam{x:[tensor<f64>]}{reg:1}{}"' in bytecode

        # we should include adjoint variants
        assert 'target_gate = "Adjoint(NoParams){}{reg:1}{}"' in bytecode
        # children of adjoint variants should be synthesized as well
        assert 'target_gate = "Adjoint(SingleParam){x:[tensor<f64>]}{reg:1}{}"' in bytecode

        # we should not include control variants
        assert 'target_gate = "1C(NoParams){}{reg:1}{}"' not in bytecode

        manifest = json.loads(get_precompiled_manifest_path(bytecode_path).read_text())
        assert {
            (rule["target_gate"], rule["frontend_name"])
            for rule in manifest[ManifestEntries.PRECOMPILED_RULES]
        } == {
            ("NoParams{}{reg:1}{}", "root_to_single"),
            ("Adjoint(NoParams){}{reg:1}{}", "root_to_single"),
            ("SingleParam{x:[tensor<f64>]}{reg:1}{}", "single_to_leaf"),
            ("Adjoint(SingleParam){x:[tensor<f64>]}{reg:1}{}", "single_to_leaf"),
        }

    def test_precompilation_ignores_precompiled_rules(self, mocker, tmp_path):
        """Test that regenerating precompiled rules ignores existing precompiled rules."""

        @register_resources({SingleParam(x=Float, reg=Wire[1]): 1})
        def root_to_single(reg):
            SingleParam(x=0.5, reg=reg)

        cached_root = RuleIdentity(
            SerializedGraphOpID("NoParams{}{reg:1}{}"),
            "root_to_single",
            ((SerializedGraphOpID("SingleParam{x:[tensor<f64>]}{reg:1}{}"), 1),),
        )
        mocker.patch(
            "pennylane2.decomposition.signature_registry",
            return_value={NoParams: {NoParams(reg=Wire[1])}},
        )
        load_cache = mocker.patch(
            "catalyst.decomposition.rule_capture.load_precompiled_rule_identities",
            return_value=frozenset({cached_root}),
        )
        bytecode_path = tmp_path / "bytecode.mlirbc"

        with local_decomps():
            add_decomps(NoParams, root_to_single)
            precompile_decomp_rules(bytecode_path)

        bytecode = _quantum_opt("--empty", str(bytecode_path))
        load_cache.assert_not_called()
        assert 'target_gate = "NoParams{}{reg:1}{}"' in bytecode
        manifest = json.loads(get_precompiled_manifest_path(bytecode_path).read_text())
        assert any(
            rule["target_gate"] == "NoParams{}{reg:1}{}"
            and rule["frontend_name"] == "root_to_single"
            for rule in manifest[ManifestEntries.PRECOMPILED_RULES]
        )

    def test_trace_uses_generated_manifest(self, mocker, tmp_path):
        """Trace-time capture skips a rule advertised by a generated manifest."""

        @register_resources({NoParamsCustomOp(wires=Wire[1]): 1})
        def root_to_leaf(reg):
            NoParamsCustomOp(wires=reg)

        mocker.patch(
            "pennylane2.decomposition.signature_registry",
            return_value={NoParams: {NoParams(reg=Wire[1])}},
        )
        bytecode_path = tmp_path / "bytecode.mlirbc"

        with local_decomps():
            add_decomps(NoParams, root_to_leaf)
            precompile_decomp_rules(bytecode_path)
            manifest = json.loads(get_precompiled_manifest_path(bytecode_path).read_text())
            assert {
                rule["frontend_name"] for rule in manifest[ManifestEntries.PRECOMPILED_RULES]
            } == {"root_to_leaf"}
            mocker.patch(
                "catalyst.decomposition.precompiled_rule_loading.PRECOMPILED_BYTECODE_PATH",
                str(bytecode_path),
            )

            @qjit(capture=True, target="mlir")
            @qp.qnode(qp.device("null.qubit", wires=1))
            def circuit():
                NoParams(reg=0)
                return qp.state()

            mlir = str(circuit.mlir_module)

        assert 'frontend_name = "root_to_leaf"' not in mlir

    def test_graph_decomposition_uses_precompiled_rules(self, mocker, tmp_path):
        """The graph pass can use generated bytecode without invoking on-demand materialization."""

        @register_resources({NoParamsCustomOp(wires=Wire[1]): 1})
        def root_to_leaf(reg):
            NoParamsCustomOp(wires=reg)

        mocker.patch(
            "pennylane2.decomposition.signature_registry",
            return_value={NoParams: {NoParams(reg=Wire[1])}},
        )
        bytecode_path = tmp_path / "bytecode.mlirbc"
        with local_decomps():
            add_decomps(NoParams, root_to_leaf)
            precompile_decomp_rules(bytecode_path)

        mocker.patch(
            "catalyst.decomposition.on_demand_rules.compile_on_demand_decomposition_rules",
            side_effect=AssertionError(
                "on-demand rules were used when precompiled rules should provide the necessary decompositions."
            ),
        )

        @qjit(capture=True, target="mlir", collect_decomp_rules=False)
        @graph_decomposition(gate_set={NoParamsCustomOp}, bytecode_rules=str(bytecode_path))
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            NoParams(reg=0)
            return qp.state()

        resources = qp.analyze(circuit, level="all-user")().resources
        assert resources["graph-decomposition"].counts == {"NoParamsCustomOp": 1}

    def test_precompiled_with_decomposition_E2E(self):
        """Test that precompiled rules are used in E2E decomposition."""

        @qp.qjit(target="mlir", collect_decomp_rules=False)
        @qp.decompose(gate_set={qp.RZ, qp.GlobalPhase})
        @qp.qnode(qp.device("null.qubit", wires=2))
        def test_phaseshift():
            qp.PhaseShift(0.5, 1)
            return qp.probs()

        results = qp.analyze(test_phaseshift, level="all")().resources
        assert results["graph-decomposition"].counts == {"GlobalPhase": 1, "RZ": 1}


class TestStandaloneCompilation:
    """Standalone compilation consumes prepared batches independently of the registry."""

    def test_compiles_prepared_rules_without_registry_lookup(self, mocker, capture_target):
        """Prepared callables and resource counts remain usable after their registry scope ends."""

        @register_resources({qp.X(Wire[1]): 1})
        def prepared_rule(reg):
            qp.X(reg)

        with local_decomps():
            add_decomps(NoParams, prepared_rule)
            target_spec = build_decomp_target_spec(
                "NoParams",
                SerializedGraphOpID("NoParams{}{reg:1}{}"),
                {},
                {"reg": 1},
                {},
                op_cls=NoParams,
            )

        mocker.patch(
            "pennylane2.decomposition.list_decomps",
            side_effect=AssertionError("Compilation must consume the prepared rules"),
        )
        rule_string = str(capture_target(target_spec))

        assert 'frontend_name = "prepared_rule"' in rule_string
        assert 'target_gate = "NoParams{}{reg:1}{}"' in rule_string
        assert '"PauliX{}{wires:1}{}" = 1 : i64' in rule_string


class TestTraceTime:
    """Tests of trace-time decomposition rule lowering."""

    @staticmethod
    def _base_and_adjoint_rules():
        from operator2_dummy_gates import SingleParam

        def base_resource_fn(reg):
            return {SingleParam(x=Float, reg=Wire[2]): 1}

        @register_resources(base_resource_fn)
        def base_rule(reg):
            SingleParam(x=0.1, reg=reg[0:2])

        def adj_resource_fn(base):
            return {SingleParam(x=Float, reg=Wire[2]): 2}

        @register_resources(adj_resource_fn)
        def adj_rule(base):
            SingleParam(x=0.2, reg=base.reg[0:2])
            SingleParam(x=0.3, reg=base.reg[0:2])

        return base_rule, adj_rule

    def test_plain_gate_captures_only_base(self):
        """Lowering a plain gate captures only rules for the plain target."""
        from operator2_dummy_gates import NoParams

        base_rule, adj_rule = self._base_and_adjoint_rules()
        with local_decomps():
            add_decomps(NoParams, base_rule)
            add_decomps("Adjoint(NoParams)", adj_rule)

            @qjit(capture=True, target="mlir")
            @qnode(qp.device("null.qubit", wires=3))
            def circuit():
                NoParams(reg=[0, 1])
                return qp.state()

            mlir = circuit.mlir

        assert 'target_gate = "NoParams{}{reg:2}{}"' in mlir
        assert 'target_gate = "Adjoint(NoParams){}{reg:2}{}"' not in mlir

    def test_adjoint_gate_captures_only_adjoint(self):
        """Lowering an adjoint gate captures only alternatives for the adjoint target."""
        from operator2_dummy_gates import NoParams

        base_rule, adj_rule = self._base_and_adjoint_rules()
        with local_decomps():
            add_decomps(NoParams, base_rule)
            add_decomps("Adjoint(NoParams)", adj_rule)

            @qjit(capture=True, target="mlir")
            @qnode(qp.device("null.qubit", wires=3))
            def circuit():
                qp.adjoint(NoParams(reg=[0, 1]))
                return qp.state()

            mlir = circuit.mlir

        assert 'qref.operator "NoParams"() adj' in mlir
        assert 'target_gate = "NoParams{}{reg:2}{}"' not in mlir
        assert 'target_gate = "Adjoint(NoParams){}{reg:2}{}"' in mlir

    def test_distribution_rule_synthesized_from_base_only(self):
        """An adjoint root with only a base rule synthesizes a distributed adjoint rule."""
        from operator2_dummy_gates import NoParams

        base_rule, _ = self._base_and_adjoint_rules()
        with local_decomps():
            add_decomps(NoParams, base_rule)  # only a base rule, no Adjoint(NoParams) rule

            @qjit(capture=True, target="mlir")
            @qnode(qp.device("null.qubit", wires=3))
            def circuit():
                qp.adjoint(NoParams(reg=[0, 1]))
                return qp.state()

            mlir = circuit.mlir

        assert 'target_gate = "NoParams{}{reg:2}{}"' not in mlir
        # A distribution rule for Adjoint(NoParams) is synthesized even though none was registered.
        assert 'target_gate = "Adjoint(NoParams){}{reg:2}{}"' in mlir
        assert (
            'resources = {operations = {"Adjoint(SingleParam){x:[tensor<f64>]}{reg:2}{}" = 1 : i64}'
            in mlir
        )
        assert "qref.adjoint" in mlir

    @pytest.mark.filterwarnings("ignore::catalyst.decomposition.RuleLoweringWarning")
    def test_array_static_data_reaches_the_rules(self):
        """An operator holding array static data lowers with its array spelled as a dense
        attribute, and two rules emitting different arrays stay two distinct operators: the search
        for reachable rules compares arrays by contents rather than asking a whole array whether it
        is true."""

        def resource_fn_a(angles, wires):
            return {ArrayData(angles=np.array([1, 2]), wires=Wire[2]): 1}

        @register_resources(resource_fn_a)
        def rule_a(angles, wires):
            ArrayData(angles=np.array([1, 2]), wires=wires)

        def resource_fn_b(angles, wires):
            return {ArrayData(angles=np.array([3, 4]), wires=Wire[2]): 1}

        @register_resources(resource_fn_b)
        def rule_b(angles, wires):
            ArrayData(angles=np.array([3, 4]), wires=wires)

        with local_decomps():
            add_decomps(ArrayData, rule_a, rule_b)

            @qjit(capture=True, target="mlir")
            @qnode(qp.device("null.qubit", wires=2))
            def circuit():
                ArrayData(angles=np.array([5, 5, 5]), wires=[0, 1])
                return qp.state()

            mlir = circuit.mlir

        # The op carries the array exactly as the id spells it, which is what lets the compiler
        # print an id for the op that matches the rules compiled here.
        assert "static_data = {angles = dense<5> : tensor<3xi64>}" in mlir
        assert 'target_gate = "ArrayData{}{wires:2}{angles = dense<5> : tensor<3xi64>}"' in mlir
        assert (
            'target_gate = "ArrayData{}{wires:2}{angles = dense<[1, 2]> : tensor<2xi64>}"' in mlir
        )
        assert (
            'target_gate = "ArrayData{}{wires:2}{angles = dense<[3, 4]> : tensor<2xi64>}"' in mlir
        )

    @pytest.mark.filterwarnings("ignore::catalyst.decomposition.RuleLoweringWarning")
    def test_no_distribution_rule_for_non_invertible_body(self):
        """A distribution rule is NOT synthesized when the base rule body is non-invertible (contains
        a mid-circuit measurement): the base rule is still lowered, but no Adjoint(Op) rule."""
        from operator2_dummy_gates import NoParams, SingleParam

        def base_resource_fn(reg):
            return {SingleParam(x=Float, reg=Wire[2]): 1}

        @register_resources(base_resource_fn)
        def measuring_rule(reg):
            SingleParam(x=0.1, reg=reg[0:2])
            qp.measure(reg[0])

        with local_decomps():
            add_decomps(NoParams, measuring_rule)

            @qjit(capture=True, target="mlir")
            @qnode(qp.device("null.qubit", wires=3))
            def circuit():
                NoParams(reg=[0, 1])
                return qp.state()

            mlir = circuit.mlir

        assert 'target_gate = "NoParams{}{reg:2}{}"' in mlir
        assert 'target_gate = "Adjoint(NoParams){}{reg:2}{}"' not in mlir

    # NOTE: This is not a lit test as we need to verify that no warnings
    # come from the inapplicable rule below.
    def test_work_wire_rule_that_doesnt_apply_lowers_without_warning(self, recwarn):
        """Tests the whole trace-time path: capture, id generation, and rule
        lowering for an operator whose cheaper rule needs two borrowed work wires lowers cleanly
        when only one is available.

        This is the shape of PennyLane's real work-wire rules (``Select``, ``MultiControlledX``):
        the rule declares its requirement as a condition, and its resource function derives a
        work-wire count by subtraction, which is only meaningful once that condition holds.
        """

        def borrow_resources(reg1, reg2):
            # Two work wires are consumed, any extras are passed on to the sub-decomposition.
            return {qp.X(Wire[1]): 2 + len(Wire[len(reg2) - 2])}

        @register_condition(lambda reg1, reg2: len(reg2) >= 2)
        @register_resources(borrow_resources)
        def borrow_two_work_wires(reg1, reg2):
            qp.X(reg2[0:1])
            qp.X(reg1[0:1])

        @register_resources(lambda reg1, reg2: {qp.X(Wire[1]): 2})
        def no_work_wires(reg1, reg2):
            qp.X(reg1[0:1])
            qp.X(reg1[0:1])

        with local_decomps():
            add_decomps(MultipleRegisters, borrow_two_work_wires, no_work_wires)

            @qjit(capture=True, target="mlir")
            @qnode(qp.device("null.qubit", wires=3))
            def circuit():
                MultipleRegisters(reg1=[0, 1], reg2=[2])
                return qp.state()

            mlir = circuit.mlir

        lowering_warnings = [
            str(w.message) for w in recwarn if issubclass(w.category, RuleLoweringWarning)
        ]

        assert not any("borrow_two_work_wires" in message for message in lowering_warnings)
        assert 'target_gate = "MultipleRegisters{}{reg1:2,reg2:1}{}"' in mlir
        assert "no_work_wires" in mlir
        assert "borrow_two_work_wires" not in mlir

    # NOTE: Not a lit test, as we need to inspect the warning the excluded rule raises.
    def test_rule_that_allocates_work_wires_is_excluded(self, recwarn):
        """Tests that a rule declaring work wires is not offered to the solver.

        Such a rule calls ``qp.allocate``, which lowers to a second qreg, and
        ``decompose-lowering`` binds a register-mode rule to exactly one register. The rule is
        excluded up front so the solver picks one that can actually be lowered, rather than
        aborting later with ``cannot span multiple qregs yet``.
        """

        @register_resources(lambda reg1, reg2: {qp.X(Wire[1]): 2}, work_wires={"zeroed": 1})
        def allocates_a_work_wire(reg1, reg2):
            with qp.allocate(1, state="zero", restored=True) as aux:
                qp.X(aux[0:1])
                qp.X(reg1[0:1])

        @register_resources(lambda reg1, reg2: {qp.X(Wire[1]): 2})
        def allocates_nothing(reg1, reg2):
            qp.X(reg1[0:1])
            qp.X(reg1[0:1])

        with local_decomps():
            add_decomps(MultipleRegisters, allocates_a_work_wire, allocates_nothing)

            @qjit(capture=True, target="mlir")
            @qnode(qp.device("null.qubit", wires=3))
            def circuit():
                MultipleRegisters(reg1=[0, 1], reg2=[2])
                return qp.state()

            mlir = circuit.mlir

        lowering_warnings = [
            str(w.message) for w in recwarn if issubclass(w.category, RuleLoweringWarning)
        ]

        assert any(
            "allocates_a_work_wire" in message and "multiple registers" in message
            for message in lowering_warnings
        )
        assert "allocates_nothing" in mlir
        assert "allocates_a_work_wire" not in mlir

    def test_fixed_decomps(self):
        """Test that fixed decomps are adhered to."""

        @register_resources({NoParams(reg=Wire[1]): 2})
        def expensive_fixed_decomp(wires):
            NoParams(reg=wires[0])
            NoParams(reg=wires[0])

        @register_resources({NoParams(reg=Wire[1]): 1})
        def cheaper_decomp(wires):
            NoParams(reg=wires[0])

        with local_decomps():
            add_decomps(NoParamsCustomOp, expensive_fixed_decomp, cheaper_decomp)

            @qjit(capture=True, target="mlir")
            @graph_decomposition(
                gate_set={NoParams: 1},
                fixed_decomps={NoParamsCustomOp: expensive_fixed_decomp},
            )
            @qnode(qp.device("null.qubit", wires=2))
            def circuit():
                NoParamsCustomOp(wires=[0, 1])

            specs = qp.analyze(circuit, level="user")()
            assert specs.resources.counts["NoParams"] == 2


class TestHybridOperatorArgDecomposition:
    """Decomposing operators that carry a nested-operator ("hybrid") argument, e.g. ``GQSP``."""

    @staticmethod
    def _gqsp_circuit(dev):
        def circuit():
            # angles shape (3, 1): the control-only branch of GQSP's decomposition.
            qp.GQSP(qp.X(1), angles=np.ones((3, 1)), control=0)
            return qp.probs(wires=0)

        return circuit

    def test_gqsp_decomposes_to_correct_state(self):
        """GQSP decomposed via graph-decomposition matches the reference execution."""
        gate_set = {"X", "Z", "Hadamard", "CNOT", "RZ", "RY", "GlobalPhase"}
        dev = qp.device("lightning.qubit", wires=2)

        reference = qp.QNode(self._gqsp_circuit(dev), dev)

        @qjit(capture=True)
        @graph_decomposition(gate_set=gate_set)
        @qnode(dev)
        def decomposed():
            return self._gqsp_circuit(dev)()

        assert np.allclose(np.asarray(decomposed()), np.asarray(reference()))

    @pytest.mark.parametrize("kind", ["x", "rx", "ising"])
    @pytest.mark.parametrize("shift", [0, -1])
    def test_gqsp_nested_unitary_operands(self, kind, shift):
        """The controlled unitary in a GQSP loop uses the invocation's wires and parameters."""

        def circuit(theta, angles):
            qp.Hadamard(2)
            if kind == "x":
                unitary = qp.X(2)
            elif kind == "rx":
                unitary = qp.RX(theta, 2)
            else:
                unitary = qp.IsingXX(theta, wires=[2, 1])
            qp.GQSP(unitary, angles, control=0, shift=shift)
            return qp.probs(wires=[0, 1, 2])

        reference = qp.QNode(circuit, qp.device("default.qubit", wires=3))
        quantum_function = qp.QNode(circuit, qp.device("lightning.qubit", wires=3))
        compiled = qjit(
            qp.decompose(
                gate_set={"RX", "RY", "RZ", "PauliX", "PauliZ", "Hadamard", "CNOT", "GlobalPhase"}
            )(quantum_function),
            capture=True,
        )
        angles = np.array([[0.1, -0.2, 0.4], [0.3, 0.5, -0.1], [-0.7, 0.2, 0.6]])
        for theta in (0.17, -0.62):
            assert qp.math.allclose(
                compiled(theta, angles), reference(theta, angles), rtol=1e-7, atol=1e-7
            )

    @pytest.mark.parametrize("modifier", ["plain", "adjoint", "controlled"])
    @pytest.mark.parametrize("dynamic_wire", [False, True])
    def test_operator_arguments_share_wire(self, modifier, dynamic_wire):
        """Operator arguments retain shared wires, parameters, and order under modifiers."""

        with local_decomps():
            add_decomps(HybridOpArgs, hybrid_op_args_decomp)

            def composite(theta, wire):
                HybridOpArgs(qp.RX(theta, wire), qp.RY(2 * theta, wire), qp.RZ(3 * theta, wire))

            def expanded(theta, wire):
                qp.RX(theta, wire)
                qp.RY(2 * theta, wire)
                qp.RZ(3 * theta, wire)

            def circuit_body(theta, wire, operation):
                qp.H(2)
                if modifier == "controlled":
                    qp.ctrl(operation, control=2)(theta, wire)
                elif modifier == "adjoint":
                    qp.adjoint(operation)(theta, wire)
                else:
                    operation(theta, wire)

            @qp.qjit(capture=True)
            @qp.decompose(gate_set={qp.RX, qp.RY, qp.RZ, qp.H, qp.X, qp.CNOT})
            @qp.qnode(qp.device("lightning.qubit", wires=3))
            def compiled(theta, wire):
                circuit_body(theta, wire if dynamic_wire else 0, composite)
                return qp.state()

            @qp.qnode(qp.device("default.qubit", wires=3))
            def reference(theta, wire):
                circuit_body(theta, wire if dynamic_wire else 0, expanded)
                return qp.state()

            for theta, wire in [(0.17, 0), (0.49, 1)]:
                np.testing.assert_allclose(compiled(theta, wire), reference(theta, wire), atol=1e-8)
            assert 'qref.operator "HybridOpArgs"' in compiled.mlir

    def test_operator_arguments_shared_wire_estimate(self):
        """Resource estimation counts repeated operator arguments sharing a wire."""

        with local_decomps():
            add_decomps(HybridOpArgs, hybrid_op_args_decomp)

            @qp.qjit(capture=True, target="mlir", enable_aot_compilation=False)
            @qp.qnode(qp.device("null.qubit", wires=1))
            def circuit(theta):
                HybridOpArgs(qp.H(0), qp.RX(theta, 0), qp.H(0))
                return qp.probs(wires=0)

            specs = qp.estimate(circuit, target={qp.H, qp.RX})(0.17)
            assert specs.resources.counts == {"Hadamard": 2, "RX": 1}

    def test_nested_operator_arguments(self):
        """Nested operator arguments preserve partially overlapping and permuted wires."""

        with local_decomps():
            add_decomps(HybridOpArgs, hybrid_op_args_decomp)

            @qp.qjit(capture=True)
            @qp.decompose(gate_set={qp.RX, qp.RY, qp.RZ, qp.H, qp.X, qp.CNOT})
            @qp.qnode(qp.device("lightning.qubit", wires=3))
            def compiled(theta):
                qp.H(0)
                qp.H(1)
                HybridOpArgs(
                    qp.CNOT([2, 0]),
                    HybridOpArgs(
                        qp.RX(2 * theta, 1), qp.IsingZZ(3 * theta, [0, 1]), qp.RY(4 * theta, 0)
                    ),
                    qp.RZ(5 * theta, 2),
                )
                return qp.state()

            @qp.qnode(qp.device("default.qubit", wires=3))
            def reference(theta):
                qp.H(0)
                qp.H(1)
                qp.CNOT([2, 0])
                qp.RX(2 * theta, 1)
                qp.IsingZZ(3 * theta, [0, 1])
                qp.RY(4 * theta, 0)
                qp.RZ(5 * theta, 2)
                return qp.state()

            for theta in (0.17, 0.49):
                np.testing.assert_allclose(compiled(theta), reference(theta), atol=1e-8)


class TestOnDemand:
    """Test the python wrapper functions used for on-demand,
    compile-time decomposition rule lowering.
    """

    @pytest.mark.parametrize(
        "op_name, op_id, expected",
        [
            ("S", "S{}{wires:1}{}", "S{}{wires:1}{}"),
            ("S", "Adjoint(S){}{wires:1}{}", "S{}{wires:1}{}"),
            ("RX", "Adjoint(RX){0:[f64]}{wires:1}{}", "RX{0:[f64]}{wires:1}{}"),
        ],
    )
    def test_name_unwrap_adjoint(self, op_name, op_id, expected):
        """name_unwrap_adjoint recovers the base op's id from an adjoint graphOpId, and is the
        inverse of ModifierState.wrap_id for an adjoint state."""
        if op_id.startswith("Adjoint("):
            assert ModifierState.name_unwrap_adjoint(op_name, op_id) == expected
            assert ModifierState(adjoint=True).wrap_id(expected) == op_id
        else:
            with pytest.raises(ValueError, match="not an adjoint id"):
                ModifierState.name_unwrap_adjoint(op_name, op_id)

    @pytest.mark.parametrize(
        "op_name, op_id, expected_base_id, expected_n_ctrl",
        [
            ("RX", "1C(RX){0:[f64]}{wires:1}{}", "RX{0:[f64]}{wires:1}{}", 1),
            ("RX", "2C(RX){0:[f64]}{wires:1}{}", "RX{0:[f64]}{wires:1}{}", 2),
            ("S", "10C(S){}{wires:1}{}", "S{}{wires:1}{}", 10),
        ],
    )
    def test_name_unwrap_control(self, op_name, op_id, expected_base_id, expected_n_ctrl):
        """name_unwrap_control recovers the base ID and control count."""

        assert ModifierState.name_unwrap_control(op_name, op_id) == (
            expected_base_id,
            expected_n_ctrl,
        )
        assert ModifierState(control_count=expected_n_ctrl).wrap_id(expected_base_id) == op_id

    @pytest.mark.parametrize(
        "op_id",
        [
            "Adjoint(RX){0:[f64]}{wires:1}{}",
            "C(RX){0:[f64]}{wires:1}{}",
            "0C(RX){0:[f64]}{wires:1}{}",
            "1C(S){0:[f64]}{wires:1}{}",
        ],
    )
    def test_name_unwrap_control_rejects_non_control_id(self, op_id):
        """Only controlled ids with a positive, explicit count and matching base are accepted."""

        with pytest.raises(ValueError, match="not a control id"):
            ModifierState.name_unwrap_control("RX", op_id)

    def test_reachable_wrapper_plain_op(self):
        """The on-demand wrapper captures the closure reachable from a plain operator."""

        op_id = "S{}{wires:1}{}"
        module_str = compile_on_demand_decomposition_rules(
            [
                {
                    "op_name": "S",
                    "op_id": op_id,
                    "dynamic_shape": {},
                    "wire_lens": {"wires": 1},
                    "static_data": {},
                    "is_custom_op": True,
                }
            ]
        )
        assert module_str.lstrip().startswith("module")

        assert f'target_gate = "{op_id}"' in module_str

    @pytest.mark.parametrize("modifiers", [ModifierState(True), ModifierState(False, 2)])
    def test_reachable_wrapper_registered_symbolic_rule(self, modifiers):
        """The registry supplies the root class even when it has only symbolic rules."""

        @register_resources({SingleParam(x=Float, reg=Wire[1]): 1})
        def symbolic_rule(base, **_):
            SingleParam(0.37, reg=base.reg)

        kind = "adjoint" if modifiers.adjoint else "control"
        op_id = modifiers.wrap_id("NoParams{}{reg:1}{}")
        with local_decomps():
            add_decomps(symbolic_op_name("NoParams", kind), symbolic_rule)
            module_str = compile_on_demand_decomposition_rules(
                [
                    {
                        "op_name": "NoParams",
                        "op_id": op_id,
                        "dynamic_shape": {},
                        "wire_lens": {"reg": 1},
                        "static_data": {},
                    }
                ]
            )

        assert 'frontend_name = "symbolic_rule"' in module_str
        assert f'target_gate = "{op_id}"' in module_str
        assert '"SingleParam{x:[tensor<f64>]}{reg:1}{}" = 1 : i64' in module_str
        assert "!qref.reg<?>" in module_str

    def test_reachable_wrapper_shares_tracer_and_symbol_table(self, mocker):
        """Multiple roots share one capture, including dependencies that are also roots."""
        from catalyst.decomposition import rule_capture

        @qp.capture.subroutine
        def helper():
            return 0.37

        @register_resources({SingleParam(x=Float, reg=Wire[1]): 1}, name="shared_rule")
        def root_rule(reg):
            SingleParam(helper(), reg=reg)

        @register_resources({}, name="shared_rule")
        def leaf_rule(x, reg):
            del x, reg

        tracer = mocker.spy(rule_capture, "_convert_decomp_target_spec")
        compile_rules = mocker.spy(qp, "qjit")
        with local_decomps():
            add_decomps(NoParams, root_rule)
            add_decomps(SingleParam, leaf_rule)
            module_str = compile_on_demand_decomposition_rules(
                [
                    {
                        "op_name": "NoParams",
                        "op_id": "NoParams{}{reg:1}{}",
                        "dynamic_shape": {},
                        "wire_lens": {"reg": 1},
                        "static_data": {},
                    },
                    {
                        "op_name": "SingleParam",
                        "op_id": "SingleParam{x:[tensor<f64>]}{reg:1}{}",
                        "dynamic_shape": {"x": ["tensor<f64>"]},
                        "wire_lens": {"reg": 1},
                        "static_data": {},
                    },
                ]
            )

        assert tracer.call_count == 2
        assert compile_rules.call_count == 1
        assert module_str.count('frontend_name = "shared_rule"') == 2
        assert 'target_gate = "NoParams{}{reg:1}{}"' in module_str
        assert 'target_gate = "SingleParam{x:[tensor<f64>]}{reg:1}{}"' in module_str
        assert _quantum_opt(stdin=module_str)
        assert "func.func private @helper" in module_str
        assert "call @helper" in module_str
        assert "catalyst.launch_kernel" not in module_str
        assert "qref.alloc" not in module_str

    @pytest.mark.parametrize(
        "available", ["none", "root", "leaf", "wrong_name", "wrong_resources", "wrong_target"]
    )
    def test_on_demand_skips_only_available_rule_identities(self, mocker, available):
        """Loaded identities suppress bodies while discovery continues through cached roots."""
        root_calls = mocker.Mock()
        leaf_calls = mocker.Mock()

        @register_resources({SingleParam(x=Float, reg=Wire[1]): 1}, name="on_demand_root")
        def root_rule(reg):
            root_calls()
            SingleParam(0.37, reg=reg)

        @register_resources({}, name="on_demand_leaf")
        def leaf_rule(x, reg):
            leaf_calls()
            del x, reg

        root_id = "NoParams{}{reg:1}{}"
        leaf_id = "SingleParam{x:[tensor<f64>]}{reg:1}{}"
        entries = []
        if available == "root":
            entries = [
                {
                    "target_gate": root_id,
                    "frontend_name": "on_demand_root",
                    "resources": {leaf_id: 1},
                }
            ]
        elif available != "none":
            entries = [
                {
                    "target_gate": leaf_id if available != "wrong_target" else root_id,
                    "frontend_name": (
                        "on_demand_leaf" if available != "wrong_name" else "another_leaf"
                    ),
                    "resources": {} if available != "wrong_resources" else {root_id: 1},
                }
            ]
        load_manifest = mocker.patch(
            "catalyst.decomposition.rule_capture.load_precompiled_rule_identities",
            side_effect=AssertionError("On-demand capture must use the compiler's loaded rules"),
        )
        with local_decomps():
            add_decomps(NoParams, root_rule)
            add_decomps(SingleParam, leaf_rule)
            module_str = compile_on_demand_decomposition_rules(
                [
                    {
                        "op_name": "NoParams",
                        "op_id": root_id,
                        "dynamic_shape": {},
                        "wire_lens": {"reg": 1},
                        "static_data": {},
                    }
                ],
                entries,
            )

        load_manifest.assert_not_called()
        assert root_calls.call_count == int(available != "root")
        assert leaf_calls.call_count == int(available != "leaf")
        assert ('frontend_name = "on_demand_root"' in module_str) == (available != "root")
        assert ('frontend_name = "on_demand_leaf"' in module_str) == (available != "leaf")

    def test_reachable_wrapper_merges_modifier_states(self, mocker):
        """Plain, adjoint and controlled roots share a base request without losing variants."""
        from catalyst.decomposition import rule_compilation

        @register_resources({})
        def empty_rule(reg):
            del reg

        base_id = "NoParams{}{reg:1}{}"
        states = [ModifierState(), ModifierState(True), ModifierState(False, 2, 1, "zeroed")]
        requests = [
            {
                "op_name": "NoParams",
                "op_id": state.wrap_id(base_id),
                "dynamic_shape": {},
                "wire_lens": {"reg": 1},
                "static_data": {},
            }
            for state in states
        ]
        capture = mocker.spy(rule_compilation, "_capture_rule_module")
        with local_decomps():
            add_decomps(NoParams, empty_rule)
            module_str = compile_on_demand_decomposition_rules([*requests, requests[0]])

        capture.assert_called_once()
        scope = capture.call_args.args[0]
        assert list(scope.roots) == [base_id]
        assert scope.roots[base_id][1] == set(states)
        # Generic controlled fallbacks can share a target with the rule registered here.
        empty_rule_headers = [
            line for line in module_str.splitlines() if 'frontend_name = "empty_rule"' in line
        ]
        for request in requests:
            escaped_id = request["op_id"].replace('"', "\\22")
            assert sum(f'target_gate = "{escaped_id}"' in line for line in empty_rule_headers) == 1
        assert requests[0]["wire_lens"] == {"reg": 1}

    def test_reachable_wrapper_keeps_valid_roots_with_unregistered_class(self):
        """An unavailable class warns without dropping other roots from the batch."""
        requests = [
            {
                "op_name": name,
                "op_id": f"{name}{{}}{{wires:1}}{{}}",
                "dynamic_shape": {},
                "wire_lens": {"wires": 1},
                "static_data": {},
                "is_custom_op": True,
            }
            for name in ["OnDemandUnregisteredClass", "S"]
        ]
        with pytest.warns(RuleLoweringWarning, match="OnDemandUnregisteredClass"):
            module_str = compile_on_demand_decomposition_rules(requests)
        assert 'target_gate = "S{}{wires:1}{}"' in module_str

    def test_reachable_wrapper_empty_batch(self, mocker):
        """An empty batch does not start rule capture."""
        from catalyst.decomposition import rule_compilation

        capture = mocker.spy(rule_compilation, "_capture_rule_module")
        assert compile_on_demand_decomposition_rules([]) == "module {}"
        capture.assert_not_called()

    def test_compiler_loads_multiple_missing_roots(self):
        """The compiler loads all missing static and modifier variants together."""

        @qnode(qp.device("null.qubit", wires=2))
        def circuit(theta):
            qp.PCPhase(theta, dim=1, wires=[0, 1])
            qp.PCPhase(theta, dim=2, wires=[0, 1])
            qp.adjoint(qp.PCPhase(theta, dim=2, wires=[0, 1]))
            return qp.state()

        gate_set = {"PhaseShift", "GlobalPhase", "CNOT", "PauliX"}
        compiled = qjit(
            graph_decomposition(circuit, gate_set=gate_set, bytecode_rules=""),
            capture=True,
            target="mlir",
            collect_decomp_rules=False,
        )
        resources = qp.analyze(compiled, level="all-user")(0.37).resources

        assert resources["Before MLIR Passes"].counts["PCPhase"] == 2
        assert resources["Before MLIR Passes"].counts["Adjoint(PCPhase)"] == 1
        assert set(resources["graph-decomposition"].counts) <= gate_set

    def test_reachable_wrapper_keeps_rules_after_capture_failure(self):
        """A failing body uses the eager tracer's warning and leaves valid alternatives intact."""

        @register_resources({})
        def failing_rule(reg):
            raise ValueError("body failure")

        @register_resources({})
        def valid_rule(reg):
            del reg

        with local_decomps():
            add_decomps(NoParams, failing_rule, valid_rule)
            with pytest.warns(RuleLoweringWarning, match="Failed to capture.*body failure"):
                module_str = compile_on_demand_decomposition_rules(
                    [
                        {
                            "op_name": "NoParams",
                            "op_id": "NoParams{}{reg:1}{}",
                            "dynamic_shape": {},
                            "wire_lens": {"reg": 1},
                            "static_data": {},
                        }
                    ]
                )

        assert 'frontend_name = "valid_rule"' in module_str
        assert 'frontend_name = "failing_rule"' not in module_str

    @pytest.mark.parametrize("op_id", ["1C(S){}{wires:1}{}", "2C(S){}{wires:1}{}"])
    def test_reachable_wrapper_controlled_op(self, op_id):
        """The on-demand wrapper preserves the requested control count."""

        module_str = compile_on_demand_decomposition_rules(
            [
                {
                    "op_name": "S",
                    "op_id": op_id,
                    "dynamic_shape": {},
                    "wire_lens": {"wires": 1},
                    "static_data": {},
                    "is_custom_op": True,
                }
            ]
        )

        assert f'target_gate = "{op_id}"' in module_str
        if op_id.startswith("2C("):
            # Reachable controlled rotation rules use singly controlled S.
            assert '"1C(S){}{wires:1}{}" = 1 : i64' in module_str
            assert 'target_gate = "1C(S){}{wires:1}{}"' in module_str

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    @pytest.mark.parametrize("adjoint", [False, True])
    def test_reachable_wrapper_control_work_wires(self, work_wire_type, adjoint):
        """The on-demand loader separates control metadata from PauliRot's arguments."""
        modifiers = ModifierState(adjoint, 2, 1, work_wire_type)
        base_id = 'PauliRot{theta:[tensor<f64>]}{wires:2}{pauli_word = "XY"}'
        op_id = modifiers.wrap_id(base_id)
        wire_lens = {"ctrl_work_wires": 1, "wires": 2}
        static_data = {"ctrl_work_wire_type": work_wire_type, "pauli_word": "XY"}

        module_str = compile_on_demand_decomposition_rules(
            [
                {
                    "op_name": "PauliRot",
                    "op_id": op_id,
                    "dynamic_shape": {"theta": ["tensor<f64>"]},
                    "wire_lens": wire_lens,
                    "static_data": static_data,
                }
            ]
        )

        escaped_id = op_id.replace('"', "\\22")
        assert f'target_gate = "{escaped_id}"' in module_str
        assert wire_lens == {"ctrl_work_wires": 1, "wires": 2}
        assert static_data == {"ctrl_work_wire_type": work_wire_type, "pauli_word": "XY"}

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    def test_control_work_wires_decompose_on_demand(self, work_wire_type):
        """The compiler loads and applies work-wire rules with eager collection disabled."""

        @qnode(qp.device("null.qubit", wires=5))
        def circuit(theta):
            qp.ctrl(
                qp.PauliRot(theta, "XY", [0, 1]),
                [2, 3],
                control_values=[True, False],
                work_wires=[4],
                work_wire_type=work_wire_type,
            )
            return qp.state()

        gate_set = {
            "RX",
            "RY",
            "RZ",
            "Hadamard",
            "CNOT",
            "PauliX",
            "Toffoli",
            "PhaseShift",
            "GlobalPhase",
        }
        compiled = qjit(
            qp.decompose(
                circuit,
                gate_set=gate_set,
            ),
            capture=True,
            target="mlir",
            collect_decomp_rules=False,
        )
        resources = qp.analyze(compiled, level="all-user")(0.37).resources
        assert any("PauliRot" in name for name in resources["Before MLIR Passes"].counts)
        assert set(resources["graph-decomposition"].counts) <= gate_set

    @pytest.mark.parametrize("adjoint", [False, True])
    @pytest.mark.parametrize("work_wire_type", [None, "zeroed", "borrowed"])
    def test_control_work_wires_on_demand(self, adjoint, work_wire_type):
        """Custom gates retain positional arguments after controls promote them to OperatorOp."""

        @qnode(qp.device("lightning.qubit", wires=3))
        def circuit(theta):
            operation = qp.Rot(theta, 0.2, -0.4, wires=0)
            if adjoint:
                operation = qp.adjoint(operation)
            qp.ctrl(
                operation,
                control=[1],
                control_values=[False],
                work_wires=[2] if work_wire_type else [],
                work_wire_type=work_wire_type or "borrowed",
            )
            return qp.state()

        gate_set = {"RX", "RY", "RZ", "CNOT", "PauliX", "PhaseShift", "GlobalPhase"}
        compiled = qjit(
            graph_decomposition(
                circuit,
                gate_set=gate_set,
                bytecode_rules="",
            ),
            capture=True,
            collect_decomp_rules=False,
        )
        assert np.allclose(compiled(0.37), circuit(0.37))
        resources = qp.analyze(compiled, level="all-user")(0.37).resources
        assert any("Rot" in name for name in resources["Before MLIR Passes"].counts)
        assert set(resources["graph-decomposition"].counts) <= gate_set

    def test_multi_controlled_resource_gets_its_rules(self):
        """A rule whose resource is a multi-controlled op pulls the rules for that ``<n>C(...)``
        node into the closure.

        The closure explores a symbolic resource through its base, so the control count the
        resource carries has to be carried over with it; only ``C(...)`` would be synthesized
        otherwise, leaving the ``2C(...)`` node the resource names without any rule.
        """

        with local_decomps():

            @register_resources(lambda reg: {qp.ctrl(qp.S(Wire[1]), Wire[2]): 1})
            def two_controlled_s(reg):
                qp.ctrl(qp.S(reg[2]), control=[reg[0], reg[1]])

            add_decomps(NoParams, two_controlled_s)

            module_str = compile_on_demand_decomposition_rules(
                [
                    {
                        "op_name": "NoParams",
                        "op_id": "NoParams{}{reg:3}{}",
                        "dynamic_shape": {},
                        "wire_lens": {"reg": 3},
                        "static_data": {},
                    }
                ]
            )

        # the resource the rule declares ...
        assert '"2C(S){}{wires:1}{}" = 1 : i64' in module_str
        # ... and the rules that decompose it
        assert 'target_gate = "2C(S){}{wires:1}{}"' in module_str

    def test_compile_rules_reports_missing_mlir_module(self, mocker):
        """A failed qjit compilation should not cause a secondary NoneType error."""

        from catalyst.decomposition import on_demand_rules, rule_compilation

        failed_qjit = mocker.MagicMock(mlir_module=None)
        mocker.patch.object(rule_compilation.qp, "qjit", return_value=lambda _circuit: failed_qjit)

        with pytest.raises(
            CompileError,
            match="Failed to generate the precompiled decomposition-rule module",
        ):
            on_demand_rules.compile_on_demand_decomposition_rules(
                [
                    {
                        "op_name": "S",
                        "op_id": "S{}{wires:1}{}",
                        "dynamic_shape": {},
                        "wire_lens": {"wires": 1},
                        "static_data": {},
                    }
                ]
            )


class TestModifierState:
    """ModifierState owns canonical operator names, graph ids, and rule-body modifiers."""

    @pytest.mark.parametrize("adjoint", [False, True])
    @pytest.mark.parametrize(
        "control_count, ctrl_values, block_start",
        [(0, None, 0), (1, None, 2), (2, None, 6), (1, [False], 0), (2, [True, False], 4)],
    )
    def test_wrap_callable(self, adjoint, control_count, ctrl_values, block_start):
        """Wrapped bodies apply the expected unitary, including reversal under adjoint."""
        modifiers = ModifierState(adjoint, control_count)

        def body(angle, *, wires):
            qp.RX(angle, wires)
            qp.RY(0.3, wires)

        wrapped = modifiers.wrap_callable(body, range(control_count), ctrl_values)
        wire_order = list(range(control_count + 1))
        actual = qp.matrix(wrapped, wire_order=wire_order)(0.7, wires=control_count)
        base_matrix = qp.matrix(body, wire_order=[control_count])(0.7, wires=control_count)
        expected = np.eye(2 ** (control_count + 1), dtype=complex)
        expected[block_start : block_start + 2, block_start : block_start + 2] = (
            base_matrix.conj().T if adjoint else base_matrix
        )

        np.testing.assert_allclose(actual, expected)

    @pytest.mark.parametrize(
        "modifiers, expected_name",
        [
            (ModifierState(), "RX"),
            (ModifierState(adjoint=True), "Adjoint(RX)"),
            (ModifierState(control_count=1), "1C(RX)"),
            (ModifierState(control_count=10), "10C(RX)"),
            (ModifierState(True, 2), "2C(Adjoint(RX))"),
        ],
    )
    def test_wrap_name(self, modifiers, expected_name):
        """Names and complete ids use the same canonical modifier spelling."""
        assert modifiers.wrap_name("RX") == expected_name
        assert modifiers.wrap_id("RX{0:[f64]}{wires:1}{}") == (
            expected_name + "{0:[f64]}{wires:1}{}"
        )

    @pytest.mark.parametrize(
        "op_name, op_id, base_id, expected",
        [
            ("S", "S{}{wires:1}{}", "S{}{wires:1}{}", ModifierState()),
            ("S", "Adjoint(S){}{wires:1}{}", "S{}{wires:1}{}", ModifierState(adjoint=True)),
            ("S", "1C(S){}{wires:1}{}", "S{}{wires:1}{}", ModifierState(control_count=1)),
            ("S", "10C(S){}{wires:1}{}", "S{}{wires:1}{}", ModifierState(control_count=10)),
            (
                "Adjoint(S)",
                "Adjoint(S){}{wires:1}{}",
                "Adjoint(S){}{wires:1}{}",
                ModifierState(),
            ),
        ],
    )
    def test_from_graph_op_id(self, op_name, op_id, base_id, expected):
        """The loader's base name determines whether an id carries an op-level modifier."""
        assert ModifierState.from_graph_op_id(op_name, op_id) == (base_id, expected)

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    @pytest.mark.parametrize("adjoint", [False, True])
    def test_from_graph_op_id_with_control_work_wires(self, work_wire_type, adjoint):
        """Recover control work wires while preserving base work wires, static data and UID."""
        base_id = (
            "Example{theta:[tensor<f64>]}{wires:2,work_wires:1}"
            '{label = "value", work_wire_type = "zeroed"}[42]'
        )
        modifiers = ModifierState(adjoint, 2, 3, work_wire_type)
        assert ModifierState.from_graph_op_id("Example", modifiers.wrap_id(base_id)) == (
            base_id,
            modifiers,
        )

    @pytest.mark.parametrize(
        "modifier, expected",
        [
            ("Adjoint", "Adjoint"),
            ("C", "C"),
            ("1C", "C"),
            ("2C", "C"),  # multi-control normalises to the "C" kind
            ("10C", "C"),
        ],
    )
    def test_modifier_kind(self, modifier, expected):
        """A modifier token normalises to its canonical kind (any ``<n>C`` -> ``C``)."""
        assert ModifierState._modifier_kind(modifier) == expected

    @pytest.mark.parametrize(
        "op_id, expected",
        [
            ("Adjoint(RX){0:[f64]}{wires:1}{}", "Adjoint"),
            ("C(RX)", "C"),  # generic control name
            ("1C(RX){0:[f64]}{wires:1}{}", "C"),
            ("2C(RX){0:[f64]}{wires:1}{}", "C"),  # exercises the leading-digit scan
            ("10C(RX){0:[f64]}{wires:1}{}", "C"),  # multi-digit control count
            ("RX{0:[f64]}{wires:1}{}", None),  # bare id, no modifier
            ("", None),  # empty edge case
        ],
    )
    def test_leading_modifier_kind(self, op_id, expected):
        """The outermost modifier of an id is detected (including ``<n>C(...)``), or None if bare."""
        assert ModifierState._leading_modifier_kind(op_id) == expected

    @pytest.mark.parametrize(
        "op_id, modifiers, expected",
        [
            # Wrapping a bare id with each modifier kind.
            (
                "RX{0:[f64]}{wires:1}{}",
                ModifierState(control_count=1),
                "1C(RX){0:[f64]}{wires:1}{}",
            ),
            (
                "RX{0:[f64]}{wires:1}{}",
                ModifierState(control_count=2),
                "2C(RX){0:[f64]}{wires:1}{}",
            ),
            (
                "RX{0:[f64]}{wires:1}{}",
                ModifierState(adjoint=True),
                "Adjoint(RX){0:[f64]}{wires:1}{}",
            ),
            # Canonical nesting: control is outermost, so C may wrap an already-adjointed id.
            (
                "Adjoint(RX){0:[f64]}{wires:1}{}",
                ModifierState(control_count=1),
                "1C(Adjoint(RX)){0:[f64]}{wires:1}{}",
            ),
            # Only the name is wrapped; the `{...}...[uid]` suffix is carried through untouched.
            (
                "HybridOp{a:[[f64]]}{w:1}{}[42]",
                ModifierState(control_count=1),
                "1C(HybridOp){a:[[f64]]}{w:1}{}[42]",
            ),
        ],
    )
    def test_wrap_modifier_id_canonical(self, op_id, modifiers, expected):
        """A modifier wraps only the operator name, and control may nest outside adjoint."""
        assert modifiers.wrap_id(op_id) == expected

    @pytest.mark.parametrize(
        "op_id",
        ["1C(RX){0:[f64]}{wires:1}{}", "2C(RX){0:[f64]}{wires:1}{}"],
    )
    def test_wrap_modifier_id_rejects_non_canonical(self, op_id):
        """Wrapping the canonically-inner ``Adjoint`` around an already-controlled id is rejected."""
        assert ModifierState._MODIFIER_CANONICAL_ORDER == ("C", "Adjoint")
        with pytest.raises(ValueError, match="Non-canonical modifier order"):
            ModifierState(adjoint=True).wrap_id(op_id)


_PPR_8_ID = 'PPR_8{}{wires:2}{pauli_word = "XY", sign = 1 : i64}'
_RZ_ID = "RZ{0:[f64]}{wires:1}{}"


@pytest.mark.parametrize(
    "resource_ids, base_id, expected",
    [
        # A single unmodified copy of the base op folds (adjoint_rotation / self_adjoint).
        ({_RZ_ID: 1}, _RZ_ID, True),
        ({"Hadamard{}{wires:1}{}": 1}, "Hadamard{}{wires:1}{}", True),
        ({_PPR_8_ID: 1}, _PPR_8_ID, True),
        ({"HybridOp{a:[[f64]]}{w:1}{}[42]": 1}, "HybridOp{a:[[f64]]}{w:1}{}[42]", True),
        # Same op with different static data, e.g. Adjoint(PPR_8(1)) -> PPR_8(-1), does not fold.
        (
            {'PPR_8{}{wires:2}{pauli_word = "XY", sign = -1 : si64}': 1},
            _PPR_8_ID,
            False,
        ),
        # Different op, wires, dynamic params or uid do not fold.
        ({"RX{0:[f64]}{wires:1}{}": 1}, _RZ_ID, False),
        ({"MultiRZ{theta:[f64]}{wires:3}{}": 1}, "MultiRZ{theta:[f64]}{wires:2}{}", False),
        ({"RZ{0:[tensor<1xf64>]}{wires:1}{}": 1}, _RZ_ID, False),
        ({"HybridOp{a:[[f64]]}{w:1}{}[43]": 1}, "HybridOp{a:[[f64]]}{w:1}{}[42]", False),
        # A modified copy of the base op does not fold.
        ({"Adjoint(RZ){0:[f64]}{wires:1}{}": 1}, _RZ_ID, False),
        # More than one copy, or extra resources, do not fold.
        ({_RZ_ID: 2}, _RZ_ID, False),
        ({_RZ_ID: 1, "GlobalPhase{0:[f64]}{wires:0}{}": 1}, _RZ_ID, False),
        ({}, _RZ_ID, False),
    ],
)
def test_adjoint_folds_to_base_util(resource_ids, base_id, expected):
    """Test that _adjoint_folds_to_base works as expected."""
    assert _adjoint_folds_to_base(resource_ids, base_id) is expected


class TestSymbolicRules:
    """Tests for the rules registered against a symbolic operator that take the symbolic
    op's args; following the convention in PennyLane."""

    def test_self_adjoint_rule_is_lowered(self, capture_target):
        """Test ``self_adjoint`` rule on ``Adjoint(Hadamard)``."""

        module = capture_target(
            build_registered_decomp_target_spec(
                "Hadamard",
                "Hadamard{}{wires:1}{}",
                {},
                {"wires": 1},
                {},
                op_cls=qp.Hadamard,
                modifiers=ModifierState(adjoint=True),
            )
        )
        mlir = str(module)

        assert 'target_gate = "Adjoint(Hadamard){}{wires:1}{}"' in mlir
        assert 'resources = {operations = {"Hadamard{}{wires:1}{}" = 1 : i64}}' in mlir
        assert "qref.adjoint" not in mlir
        assert "(%arg0: !qref.reg<?>, %arg1: tensor<1xi64>)" in mlir
        assert mlir.count('gate_name = "Hadamard"') == 1

    def test_adjoint_rotation_rule_is_lowered(self, capture_target):
        """Test ``adjoint_rotation`` reads the angle off the base operator."""

        module = capture_target(
            build_registered_decomp_target_spec(
                "RZ",
                "RZ{0:[f64]}{wires:1}{}",
                {"0": ["f64"]},
                {"wires": 1},
                {},
                is_custom_op=True,
                op_cls=qp.RZ,
                modifiers=ModifierState(adjoint=True),
            )
        )
        mlir = str(module)

        assert 'target_gate = "Adjoint(RZ){0:[f64]}{wires:1}{}"' in mlir
        assert 'resources = {operations = {"RZ{0:[f64]}{wires:1}{}" = 1 : i64}}' in mlir
        assert "qref.adjoint" not in mlir
        assert "stablehlo.negate" in mlir

    @pytest.mark.parametrize("wrap_control", [False, True])
    def test_adjoint_rule_changing_static_data_does_not_fold(self, wrap_control, capture_target):
        """Test that a rule producing the base op with different static data, like
        ``Adjoint(PPR_8(1)) -> PPR_8(-1)``, declares the op it emits rather than the base op."""

        module = capture_target(
            build_registered_decomp_target_spec(
                "PPR_8",
                'PPR_8{}{wires:2}{pauli_word = "XY", sign = 1 : i64}',
                {},
                {"wires": 2},
                {"sign": 1, "pauli_word": "XY"},
                op_cls=qp.PPR_8,
                modifiers=ModifierState(adjoint=True, control_count=int(wrap_control)),
            )
        )
        mlir = str(module)

        name = "1C(PPR_8)" if wrap_control else "PPR_8"
        resource = f'"{name}{{}}{{wires:2}}{{pauli_word = \\22XY\\22, sign = -1 : si64}}"'
        assert f"resources = {{operations = {{{resource} = 1 : i64}}}}" in mlir
        assert 'static_data = {pauli_word = "XY", sign = -1 : si64}' in mlir

    @pytest.mark.parametrize(
        "n_ctrl, target_id, signature, resource",
        [
            (
                1,
                "1C(Hadamard){}{wires:1}{}",
                "(%arg0: !qref.reg<?>, %arg1: tensor<1xi64>, %arg2: tensor<1xi64>, %arg3: tensor<1xi1>)",
                '"CH{}{wires:2}{}" = 1 : i64',
            ),
            (
                2,
                "2C(Hadamard){}{wires:1}{}",
                "(%arg0: !qref.reg<?>, %arg1: tensor<1xi64>, %arg2: tensor<2xi64>, %arg3: tensor<2xi1>)",
                '"MultiControlledX{control_values:[tensor<2xi1>]}{wires:3,work_wires:0}'
                r'{work_wire_type = \22borrowed\22}" = 1 : i64',
            ),
        ],
    )
    def test_controlled_rule_is_lowered(
        self, n_ctrl, target_id, signature, resource, capture_target
    ):
        """Test a rule registered on ``C(op)`` is lowered for each control count, with the control
        wires *after* the base wires: the compiler reads a register-mode rule as
        ``func(qreg, param*, inWires*, inCtrlWires*)``."""

        module = capture_target(
            build_registered_decomp_target_spec(
                "Hadamard",
                "Hadamard{}{wires:1}{}",
                {},
                {"wires": 1},
                {},
                op_cls=qp.Hadamard,
                modifiers=ModifierState(control_count=n_ctrl),
            )
        )
        mlir = str(module)

        assert 'frontend_name = "to_mcx"' in mlir
        assert f'target_gate = "{target_id}"' in mlir
        assert resource in mlir
        assert signature in mlir

    def test_controlled_rule_is_wired_up_correctly(self):
        """Test a rule registered on ``C(op)`` acts on the wires it was given by executing it."""

        class CtrlWired(Operator):
            """An operator whose controlled form is a CNOT from the control onto its wire."""

            def __init__(self, wires):
                super().__init__(wires=wires)

        @register_resources({qp.PauliX: 1})
        def x_rule(wires):
            qp.X(wires=wires)

        @register_resources(lambda base, control_wires, **_: {qp.CNOT: 1})
        def ctrl_rule(base, control_wires, **_):
            qp.CNOT(wires=list(control_wires) + list(base.wires))

        with local_decomps():
            add_decomps(CtrlWired, x_rule)
            add_decomps("C(CtrlWired)", ctrl_rule)

            @qjit(capture=True)
            @qp.decompose(gate_set=["CNOT", "PauliX"])
            @qnode(qp.device("lightning.qubit", wires=2))
            def circuit():
                # The X both prepares the control in |1> -- so a swapped control/target leaves
                # wire 0 unflipped -- and is the operation a dropped control qubit would undo.
                qp.X(1)
                qp.ctrl(CtrlWired(0), control=[1])
                return qp.expval(qp.Z(0))

            result = circuit()

        # The controlled op fires and flips wire 0, so <Z_0> = -1; either defect gives +1.
        assert np.allclose(result, -1.0)

    @pytest.mark.parametrize("n_ctrl", [1, 2, 5])
    def test_symbolic_arguments_for_control(self, n_ctrl):
        """Test the arguments a rule registered against ``C(op)`` is called with: PennyLane passes
        the controlled operator's own ``arguments`` so all five entries have to be there."""

        base = qp.Hadamard(Wire[1])
        args = symbolic_arguments(
            base, "control", ctrl_wires=range(n_ctrl), ctrl_values=[False] * n_ctrl
        )

        assert set(args) == {
            "base",
            "control_wires",
            "control_values",
            "work_wires",
            "work_wire_type",
        }
        assert args["base"] is base
        assert len(args["control_wires"]) == n_ctrl
        assert args["control_values"] == [False] * n_ctrl
        assert args["work_wires"] == Wires([])
        assert args["work_wire_type"] == "borrowed"

    def test_symbolic_arguments_for_control_with_work_wires(self):
        """Test a ``C(op)`` rule is given the work wires and type the controlled node denotes, and
        that the type falls back to PennyLane's default without any work wires."""

        base = qp.Hadamard(Wire[1])
        args = symbolic_arguments(base, "control", range(2), [True, False], range(2, 4), "zeroed")
        assert args["work_wires"] == Wires([2, 3])
        assert args["work_wire_type"] == "zeroed"

        args = symbolic_arguments(base, "control", range(2), [True, False], (), "zeroed")
        assert args["work_wires"] == Wires([])
        assert args["work_wire_type"] == "borrowed"

    def test_symbolic_arguments_for_adjoint(self):
        """Test an adjoint rule is called with the base operator alone."""

        base = qp.Hadamard(Wire[1])
        assert symbolic_arguments(base, "adjoint") == {"base": base}

    @pytest.mark.parametrize("kind", ["adjoint", "control"])
    def test_symbolic_helpers_reject_unknown_kind(self, kind):
        """Test an unrecognized symbolic kind is refused rather than silently read as a control."""

        assert symbolic_op_name("Hadamard", kind).endswith("(Hadamard)")
        with pytest.raises(CompileError, match="Unknown symbolic kind: pow"):
            symbolic_op_name("Hadamard", "pow")
        with pytest.raises(CompileError, match="Unknown symbolic kind: pow"):
            symbolic_arguments(qp.Hadamard(Wire[1]), "pow")

    def test_control_values_and_work_wires_reach_the_rule(self, capture_target):
        """Test a rule that reads the control values and work wires is lowered against the ones the
        ``<n>C(...)`` node denotes.
        """
        recorded = {}

        @register_resources(lambda base, control_wires, **_: {qp.ctrl(qp.X(Wire[1]), Wire[3]): 1})
        def ctrl_rule(base, control_wires, control_values, work_wires, work_wire_type):
            recorded["work_wires"] = list(work_wires)
            recorded["work_wire_type"] = work_wire_type

            @qp.for_loop(0, len(control_wires))
            def _x_flips(i):
                qp.cond(qp.math.logical_not(control_values[i]), qp.X)(control_wires[i])

            _x_flips()  # pylint:disable=no-value-for-parameter

            qp.ctrl(qp.X(base.wires), control=list(control_wires))

        with local_decomps():
            add_decomps("C(Hadamard)", ctrl_rule)

            module = capture_target(
                build_registered_decomp_target_spec(
                    "Hadamard",
                    "Hadamard{}{wires:1}{}",
                    {},
                    {"wires": 1},
                    {},
                    op_cls=qp.Hadamard,
                    modifiers=ModifierState(control_count=3),
                )
            )

        assert recorded["work_wires"] == []
        assert recorded["work_wire_type"] == "borrowed"

        mlir = str(module)
        assert 'target_gate = "3C(Hadamard){}{wires:1}{}"' in mlir
        assert (
            "(%arg0: !qref.reg<?>, %arg1: tensor<1xi64>, %arg2: tensor<3xi64>, %arg3: tensor<3xi1>)"
            in mlir
        )
        assert '"3C(PauliX){}{wires:1}{}" = 1 : i64' in mlir

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    def test_control_work_wires_reach_the_rule(self, work_wire_type, capture_target):
        """Test a ``C(op)`` rule lowered for a node with control work wires receives them in the
        grouped wire operand, and passes them on to the operators it produces."""

        recorded = {}

        def resources(base, control_wires, work_wires, work_wire_type, **_):
            controlled_x = qp.ctrl(
                qp.X(Wire[1]),
                Wire[len(control_wires)],
                work_wires=Wire[len(work_wires)],
                work_wire_type=work_wire_type,
            )
            return {controlled_x: 1}

        @register_resources(resources)
        def ctrl_rule(base, control_wires, control_values, work_wires, work_wire_type):
            recorded["work_wires"] = len(work_wires)
            recorded["work_wire_type"] = work_wire_type
            qp.ctrl(
                qp.X(base.wires),
                control=list(control_wires),
                work_wires=work_wires,
                work_wire_type=work_wire_type,
            )

        # MLIR prints the quotes inside a string attribute as `\22`.
        escaped_type = f"\\22{work_wire_type}\\22"
        target_id = "3C(Hadamard){}{ctrl_work_wires:1,wires:1}" + (
            f"{{ctrl_work_wire_type = {escaped_type}}}"
        )
        with local_decomps():
            add_decomps("C(Hadamard)", ctrl_rule)

            module = capture_target(
                build_registered_decomp_target_spec(
                    "Hadamard",
                    "Hadamard{}{wires:1}{}",
                    {},
                    {"wires": 1},
                    {},
                    op_cls=qp.Hadamard,
                    modifiers=ModifierState(False, 3, 1, work_wire_type),
                )
            )

        assert recorded == {"work_wires": 1, "work_wire_type": work_wire_type}

        mlir = str(module)
        assert f'target_gate = "{target_id}"' in mlir
        assert (
            "(%arg0: !qref.reg<?>, %arg1: tensor<2xi64>, %arg2: tensor<3xi64>, "
            "%arg3: tensor<3xi1>)" in mlir
        )
        assert (
            '"3C(PauliX){}{ctrl_work_wires:1,wires:1}'
            f'{{ctrl_work_wire_type = {escaped_type}}}" = 1 : i64' in mlir
        )
        # Three control qubits, three control values, and one work qubit.
        assert '"qref.ctrl"' in mlir
        assert "operandSegmentSizes = array<i32: 3, 3, 1>" in mlir
        assert f'work_wire_type = "{work_wire_type}"' in mlir

    @pytest.mark.parametrize("work_wire_type", ["zeroed", "borrowed"])
    def test_registered_callable_control_work_wires(self, work_wire_type, capture_target):
        """A registered rule can forward traced work wires to a callable control."""

        @register_resources(
            lambda base, control_wires, work_wires, work_wire_type, **_: {
                qp.ctrl(
                    qp.RX(Float, Wire[1]),
                    control_wires,
                    work_wires=work_wires,
                    work_wire_type=work_wire_type,
                ): 1
            }
        )
        def callable_ctrl_rule(base, control_wires, control_values, work_wires, work_wire_type):
            qp.ctrl(
                qp.RX,
                control=control_wires,
                control_values=control_values,
                work_wires=work_wires,
                work_wire_type=work_wire_type,
            )(0.37, wires=base.wires)

        with local_decomps():
            add_decomps("C(Hadamard)", callable_ctrl_rule)
            module = capture_target(
                build_registered_decomp_target_spec(
                    "Hadamard",
                    "Hadamard{}{wires:1}{}",
                    {},
                    {"wires": 1},
                    {},
                    op_cls=qp.Hadamard,
                    modifiers=ModifierState(False, 2, 1, work_wire_type),
                )
            )

        mlir = str(module)
        assert "ctrl_work_wires:1" in mlir
        assert f"ctrl_work_wire_type = \\22{work_wire_type}\\22" in mlir

    def test_multi_controlled_rule_is_wired_up_correctly(self):
        """Test a rule registered on ``C(op)`` and lowered for several controls is given all of
        them by executing it and the op must fire only when every control is on."""

        class MultiCtrlWired(Operator):
            """An operator whose controlled form is a Toffoli onto its wire."""

            def __init__(self, wires):
                super().__init__(wires=wires)

        @register_resources({qp.PauliX: 1})
        def x_rule(wires):
            qp.X(wires=wires)

        @register_resources(lambda base, control_wires, **_: {qp.Toffoli: 1})
        def ctrl_rule(base, control_wires, **_):
            qp.Toffoli(wires=list(control_wires) + list(base.wires))

        def run(prepared_controls):
            with local_decomps():
                add_decomps(MultiCtrlWired, x_rule)
                add_decomps("C(MultiCtrlWired)", ctrl_rule)

                @qjit(capture=True)
                @qp.decompose(gate_set=["Toffoli", "PauliX"])
                @qnode(qp.device("lightning.qubit", wires=3))
                def circuit():
                    for wire in prepared_controls:
                        qp.X(wire)
                    qp.ctrl(MultiCtrlWired(0), control=[1, 2])
                    return qp.expval(qp.Z(0))

                return circuit()

        # Both controls on: the target flips. A rule handed only one control wire, or one whose
        # controls and target were swapped, would not flip it.
        assert np.allclose(run([1, 2]), -1.0)
        # Only one control on: the target must be left alone.
        assert np.allclose(run([1]), 1.0)

    def test_zero_control_value_is_not_mislowered_native_rule(self):
        """Test an operator with a zero control value decomposes to the right state, when
        the rule is natively registered on C(gate)"""

        class ZeroCtrl(Operator):
            """An operator whose controlled form is a CNOT from the control onto its wire."""

            def __init__(self, wires):
                super().__init__(wires=wires)

        @register_resources(lambda base, control_wires, control_values, **_: {qp.CNOT: 1, qp.X: 2})
        def ctrl_rule(base, control_wires, control_values, work_wires, work_wire_type):
            cw = qp.math.array(control_wires, like="jax")

            @qp.for_loop(0, len(control_wires))
            def flips(i):
                qp.cond(qp.math.logical_not(control_values[i]), qp.X)(cw[i])

            flips()  # pylint:disable=no-value-for-parameter
            qp.CNOT(wires=list(control_wires) + list(base.wires))
            flips()  # pylint:disable=no-value-for-parameter

        with local_decomps():
            add_decomps("C(ZeroCtrl)", ctrl_rule)

            @qjit(capture=True)
            @qp.decompose(gate_set=["CNOT", "PauliX"])
            @qnode(qp.device("lightning.qubit", wires=2))
            def circuit():
                # The control is off, and the control value is zero, so the op fires.
                qp.ctrl(ZeroCtrl(0), control=[1], control_values=[False])
                return qp.expval(qp.Z(0))

            result = circuit()

        assert "ctrl_rule" in circuit.mlir
        assert np.allclose(result, -1.0)

    def test_zero_control_value_is_not_mislowered_ctrl_synthesized_rule(self):
        """Test an operator with a zero control value decomposes to the right state, when
        the rule is registered on the base op and the control variant rule is synthesized."""

        class ZeroCtrl(Operator):
            """An operator whose controlled form is a CNOT from the control onto its wire."""

            def __init__(self, wires):
                super().__init__(wires=wires)

        @register_resources({qp.PauliX: 1})
        def base_x_rule(wires):
            qp.X(wires=wires)

        with local_decomps():
            add_decomps(ZeroCtrl, base_x_rule)

            @qjit(capture=True)
            @qp.decompose(gate_set=["CNOT", "PauliX"])
            @qnode(qp.device("lightning.qubit", wires=2))
            def circuit():
                # The control is off, and the control value is zero, so the op fires.
                qp.ctrl(ZeroCtrl(0), control=[1], control_values=[False])
                return qp.expval(qp.Z(0))

            result = circuit()

        assert "base_x_rule" in circuit.mlir
        assert np.allclose(result, -1.0)

    def test_discovered_op_gets_multi_controlled_rules(self):
        """Test an op reached through the walk is given rules for *every* control count in play,
        not just a single control.
        """

        with local_decomps():

            @register_resources({qp.Hadamard: 1})
            def h_rule(reg):
                qp.Hadamard(wires=reg[0])

            add_decomps(NoParams, h_rule)

            module_str = compile_on_demand_decomposition_rules(
                [
                    {
                        "op_name": "NoParams",
                        "op_id": "3C(NoParams){}{reg:1}{}",
                        "dynamic_shape": {},
                        "wire_lens": {"reg": 1},
                        "static_data": {},
                    }
                ]
            )

        assert 'target_gate = "3C(NoParams){}{reg:1}{}"' in module_str
        # Hadamard is only reached through NoParams' rule, and needs the same control count.
        assert 'target_gate = "3C(Hadamard){}{wires:1}{}"' in module_str

    def test_symbolic_rule_of_multi_wire_argument_op_is_lowered(self, capture_target):
        """Test the base operator of a symbolic rule is built with each wire argument on its own
        wires.
        """

        class DisjointRegisters(Operator):
            """An operator that rejects overlapping registers, as QROM does."""

            wire_argnames = ("control", "target")

            def __init__(self, control, target):
                if self._labels(control) & self._labels(target):
                    raise ValueError("control and target wires must not overlap")
                super().__init__(control=control, target=target)

            @staticmethod
            def _labels(wires):
                """The concrete wire labels, skipping abstract ones."""
                labels = set()
                for wire in wires:
                    try:
                        labels.add(int(wire))
                    except TypeError:
                        pass
                return labels

        @register_resources(lambda base, control_wires, **_: {qp.CNOT: 1})
        def ctrl_rule(base, control_wires, **_):
            qp.CNOT(wires=[control_wires[0], base.target[0]])

        with local_decomps():
            add_decomps("C(DisjointRegisters)", ctrl_rule)

            module = capture_target(
                build_registered_decomp_target_spec(
                    "DisjointRegisters",
                    "DisjointRegisters{}{control:2,target:1}{}",
                    {},
                    {"control": 2, "target": 1},
                    {},
                    op_cls=DisjointRegisters,
                    modifiers=ModifierState(control_count=1),
                )
            )

        mlir = str(module)
        assert 'target_gate = "1C(DisjointRegisters){}{control:2,target:1}{}"' in mlir
        assert '"CNOT{}{wires:2}{}" = 1 : i64' in mlir

    def test_symbolic_resource_id_is_canonical(self):
        """Test a resource that is itself symbolic is spelled the way the compiler spells a
        modified operator: the base op's id with the modifier folded into its name."""

        base = abstractify(qp.S(wires=jnp.array([0])))
        assert GraphOpID(base).getGraphOpId() == "S{}{wires:1}{}"
        assert GraphOpID(qp.adjoint(base)).getGraphOpId() == "Adjoint(S){}{wires:1}{}"
        assert GraphOpID(qp.ctrl(base, control=[1, 2])).getGraphOpId() == "2C(S){}{wires:1}{}"
        # The modifiers a caller applies compose with the operator's own, control outermost.
        assert (
            GraphOpID(qp.adjoint(base)).getGraphOpId(ModifierState(control_count=1))
            == "1C(Adjoint(S)){}{wires:1}{}"
        )
        # The base alone is what owns the rules, so its id leaves the modifiers off.
        assert GraphOpID(qp.ctrl(base, control=[1, 2])).getBaseGraphOpId() == "S{}{wires:1}{}"
        # A concrete controlled class is *not* a generic wrapper and keeps its own id.
        assert (
            GraphOpID(abstractify(qp.CH(wires=jnp.array([0, 1])))).getGraphOpId()
            == "CH{}{wires:2}{}"
        )

    def test_controlled_adjoint_rule_composes_resource_controls(self, capture_target):
        """Controls on an adjoint rule combine with controls already on its resources."""

        @register_resources({ControlledOp2(qp.S(Wire[1]), Wire[1]): 1})
        def adjoint_rule(base):
            qp.ctrl(qp.S(base.reg[0]), control=base.reg[1])

        with local_decomps():
            add_decomps("Adjoint(NoParams)", adjoint_rule)
            module = capture_target(
                build_registered_decomp_target_spec(
                    "NoParams",
                    "NoParams{}{reg:2}{}",
                    {},
                    {"reg": 2},
                    {},
                    op_cls=NoParams,
                    modifiers=ModifierState(adjoint=True, control_count=1),
                )
            )

        mlir = str(module)
        assert mlir.count("target_gate =") == 1
        assert '"2C(S){}{wires:1}{}" = 1 : i64' in mlir

    def test_no_registered_symbolic_rules(self, capture_target):
        """Test an op with no symbolic rules registered against its adjoint yields no module."""

        with local_decomps():
            assert (
                capture_target(
                    build_registered_decomp_target_spec(
                        "NoParams",
                        "NoParams{}{reg:2}{}",
                        {},
                        {"reg": 2},
                        {},
                        op_cls=NoParams,
                        modifiers=ModifierState(adjoint=True),
                    )
                )
                is None
            )

    def test_control_wrapped_symbolic_rule_with_mcm_is_skipped(self, capture_target):
        """A registered ``Adjoint(op)`` rule containing a mid-circuit measurement is skipped when it
        is synthesized *under control* (``C(Adjoint(op))``).
        """

        @qp.register_resources({NoParams(Wire[1]): 1, qp.ops.MidMeasure(Wire[1]): 1})
        def adjoint_rule_with_mcm(base):
            m0 = qp.measure(base.wires[0])
            qp.cond(m0, NoParams)(base.wires[0])

        with local_decomps():
            add_decomps("Adjoint(NoParams)", adjoint_rule_with_mcm)

            adjoint_module = capture_target(
                build_registered_decomp_target_spec(
                    "NoParams",
                    "NoParams{}{reg:1}{}",
                    {},
                    {"reg": 1},
                    {},
                    op_cls=NoParams,
                    modifiers=ModifierState(adjoint=True),
                )
            )
            assert adjoint_module is not None

            with pytest.warns(RuleLoweringWarning, match="control region"):
                control_module = capture_target(
                    build_registered_decomp_target_spec(
                        "NoParams",
                        "NoParams{}{reg:1}{}",
                        {},
                        {"reg": 1},
                        {},
                        op_cls=NoParams,
                        modifiers=ModifierState(adjoint=True, control_count=1),
                    )
                )

            # The measurement rule was the only candidate and was skipped, so no module is produced.
            assert control_module is None

    def test_missing_op_class_raises(self, capture_target):
        """Test lowering cannot proceed without the base operator's class: these rules take a base
        operator instance, which the operator's name alone cannot produce."""

        with pytest.raises(ValueError, match="operator class of 'Hadamard' is needed"):
            capture_target(
                build_registered_decomp_target_spec(
                    "Hadamard",
                    "Hadamard{}{wires:1}{}",
                    {},
                    {"wires": 1},
                    {},
                    modifiers=ModifierState(adjoint=True),
                )
            )

    def test_unmodified_target_raises(self, capture_target):
        """Test symbolic rules are not looked up for an operator without any modifier."""

        with pytest.raises(ValueError, match="unmodified Hadamard"):
            capture_target(
                build_registered_decomp_target_spec(
                    "Hadamard",
                    "Hadamard{}{wires:1}{}",
                    {},
                    {"wires": 1},
                    {},
                    op_cls=qp.Hadamard,
                    modifiers=ModifierState(),
                )
            )


class TestApplicabilityFilterOrdering:
    """Regression tests that pin the behaviour that a rule's applicability condition is evaluated
    before computing its resources.

    This ensures we don't get cases where an inapplicable rule is generating resource-failure warnings
    as it should never even be considered in the first place.

    """

    OP_ID = "SingleParam{x:[tensor<f64>]}{reg:1}{}"

    # kind, lookup name, ctrl_wires
    SYMBOLIC_KINDS = [
        ("adjoint", "Adjoint(NoParams)", ()),
        ("control", "C(NoParams)", (2,)),
    ]

    @staticmethod
    def _lowering_warnings(recorded):
        return [str(w.message) for w in recorded if issubclass(w.category, RuleLoweringWarning)]

    @staticmethod
    def _rule(name, applicable=True, resources_explode=False, condition_explodes=False):
        def condition(x, reg):
            if condition_explodes:
                raise RuntimeError("some error")

            return applicable

        def resources(x, reg):
            if resources_explode:
                raise ValueError("another error")

            return {NoParams(reg=Wire[1]): 1}

        def impl(x, reg):
            NoParams(reg=reg)

        impl.__name__ = name
        return register_condition(condition)(register_resources(resources)(impl))

    def _compile(self, *rules):
        with local_decomps():
            add_decomps(SingleParam, *rules)
            return compile_on_demand_decomposition_rules(
                [
                    {
                        "op_name": "SingleParam",
                        "op_id": self.OP_ID,
                        "dynamic_shape": {"x": ["tensor<f64>"]},
                        "wire_lens": {"reg": 1},
                        "static_data": {},
                    }
                ]
            )

    @staticmethod
    def _symbolic_rule(name, applicable=True, condition_explodes=False, resources_explode=False):
        """A rule registered against ``Adjoint(NoParams)``/``C(NoParams)``.

        PennyLane calls such a rule with the symbolic operator's own arguments: ``base`` alone for an
        adjoint, and ``base`` plus the control entries for a controlled operator. The catch-all
        absorbs the latter, so one helper serves both kinds.
        """

        def condition(base, **_):
            if condition_explodes:
                raise RuntimeError("some error")

            return applicable

        def resources(base, **_):
            if resources_explode:
                raise ValueError("another error")

            return {NoParams(reg=Wire[2]): 1}

        def impl(base, **_):
            NoParams(reg=[0, 1])

        impl.__name__ = name
        return register_condition(condition)(register_resources(resources)(impl))

    @staticmethod
    def _collect_symbolic(rule, lookup_name, kind, ctrl_wires):
        with local_decomps():
            add_decomps(lookup_name, rule)
            return collect_symbolic_resources(
                NoParams,
                "NoParams",
                prepare_dynamic_op_kwargs({}, {"reg": 2}),
                False,
                kind=kind,
                ctrl_wires=ctrl_wires,
            )

    # ---- Actual Tests -----

    def test_inapplicable_rule_emits_no_warning(self, recwarn):
        """Test that an inapplicable rule would be skipped. The condition check is first so we
        should never see the resource failure happen."""

        result = self._compile(
            self._rule("inapplicable_rule", applicable=False, resources_explode=True)
        )

        assert self._lowering_warnings(recwarn) == []
        assert "inapplicable_rule" not in result

    def test_inapplicable_rule_never_computes_resources(self):
        """Test that the resource function for an inapplicable rule is never called."""

        calls = []

        def resources(x, reg):
            calls.append("called resources")
            return {NoParams(reg=Wire[1]): 1}

        def impl(x, reg):
            NoParams(reg=reg)

        impl.__name__ = "counted_rule"
        # Make it not applicable
        rule = register_condition(lambda x, reg: False)(register_resources(resources)(impl))

        self._compile(rule)
        assert calls == []

    def test_inapplicable_rule_doesnt_hide_applicable_one(self, recwarn):
        """Test that skipping an inapplicable rule leaves the applicable rules alone."""
        result = self._compile(
            self._rule("inapplicable_rule", applicable=False),
            self._rule("applicable_rule", applicable=True),
        )

        assert self._lowering_warnings(recwarn) == []
        assert "applicable_rule" in result
        assert "inapplicable_rule" not in result
        assert f'target_gate = "{self.OP_ID}"' in result

    def test_raising_condition_drops_only_its_own_rule(self, recwarn):
        """Tests that a condition that raises on the probe arguments is reported and its rule skipped."""

        result = self._compile(
            self._rule("exploding_rule", condition_explodes=True),
            self._rule("applicable_rule"),
        )

        assert self._lowering_warnings(recwarn) == [
            "Excluded the exploding_rule decomposition rule for SingleParam; raised 'some error'"
        ]
        assert "exploding_rule" not in result
        assert "applicable_rule" in result

    @pytest.mark.parametrize("kind, lookup_name, ctrl_wires", SYMBOLIC_KINDS)
    def test_symbolic_skips_inapplicable_rule(self, kind, lookup_name, ctrl_wires, recwarn):
        """Test that an inapplicable rule registered against a symbolic operator is skipped without
        its resource function being called, for both symbolic kinds."""

        rule = self._symbolic_rule(
            "inapplicable_sym_rule", applicable=False, resources_explode=True
        )
        collected_rules, _ = self._collect_symbolic(rule, lookup_name, kind, ctrl_wires)

        assert self._lowering_warnings(recwarn) == []
        assert collected_rules == []

    @pytest.mark.parametrize("kind, lookup_name, ctrl_wires", SYMBOLIC_KINDS)
    def test_symbolic_raising_condition_is_reported(self, kind, lookup_name, ctrl_wires, recwarn):
        """Test that a condition that raises on the probe arguments is reported and its rule
        skipped, for both symbolic kinds."""

        rule = self._symbolic_rule("exploding_sym_rule", condition_explodes=True)
        collected_rules, _ = self._collect_symbolic(rule, lookup_name, kind, ctrl_wires)

        # NOTE: the message names the base operator, which is what `collect_symbolic_resources`
        # hands down; the rule itself is registered against `lookup_name`.
        assert self._lowering_warnings(recwarn) == [
            "Excluded the exploding_sym_rule decomposition rule for NoParams; raised 'some error'"
        ]
        assert collected_rules == []

    def test_control_rule_needing_work_wires_is_skipped(self, recwarn):
        """Test that a ``C(Op)`` rule requiring a work wire is filtered out on this path.

        Note this test is intentionally mimicking _select_decomp_multi_control_work_wire's behaviour.
        """

        def condition(base, work_wires, **_):
            return len(work_wires) >= 1

        def resources(base, work_wires, **_):
            # One work wire is consumed, the rest are passed on: only meaningful once the condition
            # above holds, otherwise this is a register of unknown length.
            passed_on = Wire[len(work_wires) - 1]
            return {NoParams(reg=Wire[2]): 1 + len(passed_on)}

        def impl(base, control_wires, control_values, work_wires, work_wire_type):
            NoParams(reg=[0, 1])

        impl.__name__ = "ctrl_work_wire_rule"
        rule = register_condition(condition)(register_resources(resources)(impl))

        collected_rules, probe_args = self._collect_symbolic(rule, "C(NoParams)", "control", (2,))

        assert probe_args["work_wires"] == Wires([])
        assert self._lowering_warnings(recwarn) == []
        assert collected_rules == []


class TestVerboseSolution:
    """Integration tests for ``graph_decomposition(..., verbose=True)``."""

    @staticmethod
    def _compile(verbose):
        """Compile, all the way to a binary, a circuit whose operator decomposes into Hadamard."""

        class DecomposesToH(Operator):
            """An operator whose only rule produces a Hadamard."""

            def __init__(self, wires):
                super().__init__(wires=wires)

        @register_resources({qp.Hadamard: 1})
        def h_rule(wires):
            qp.Hadamard(wires=wires)

        with local_decomps():
            add_decomps(DecomposesToH, h_rule)

            @qjit(capture=True, verbose=True)
            @graph_decomposition(gate_set=["H"], verbose=verbose)
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                DecomposesToH(0)
                return qp.expval(qp.Z(0))

            circuit.use_cwd_for_workspace = False
            circuit.jit_compile(())
            circuit.workspace.cleanup()

    def test_solution_is_printed(self, capfd):
        """Test the rule chosen for each operator reaches the user's terminal."""
        self._compile(verbose=True)

        capture = capfd.readouterr()
        output = capture.out + capture.err
        assert "Decomposition Solution:" in output
        assert "h_rule" in output

    def test_quiet_by_default(self, capfd):
        """Test no solution is printed when the pass is not asked to be verbose."""
        self._compile(verbose=False)

        capture = capfd.readouterr()
        assert "Decomposition Solution:" not in capture.out + capture.err


@pytest.mark.parametrize("weight", [-1.0, np.nan, -np.inf])
def test_invalid_gateset_weight(weight):
    """Invalid weights supplied through MLIR float attributes fail during gateset parsing."""

    @qjit(capture=True, target="mlir")
    @graph_decomposition(gate_set={NoParams: weight})
    @qnode(qp.device("null.qubit", wires=1))
    def circuit():
        NoParams(reg=[0])

    with pytest.raises(
        CompileError, match="Invalid cost .* for gate 'NoParams'.*non-negative number"
    ):
        qp.analyze(circuit, level="all-user")()


def test_gate_already_in_gateset():
    """
    Test that decomposing a gate that's already in the gateset works.
    """

    @qp.qjit(capture=True)
    @qp.decompose(gate_set={"Hadamard"})
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit():
        qp.Hadamard(0)
        return qp.expval(qp.X(0))

    result = circuit()
    assert np.allclose(result, 1.0)
    assert "llvm.call @__catalyst__qis__Hadamard" in circuit.mlir_opt


@pytest.mark.parametrize("control_count", [1, 2, 5])
def test_modifiers_in_gateset(control_count):
    """A generic controlled gate-set entry accepts every specific control count."""

    @qjit(capture=True, collect_decomp_rules=False)
    @qp.decompose(gate_set={"C(T)"})
    @qnode(qp.device("null.qubit", wires=control_count + 1))
    def circuit():
        qp.ctrl(qp.T(0), tuple(range(1, control_count + 1)))

    results = qp.analyze(circuit, level=1)()
    assert results.resources.counts == {f"{control_count}C(T)": 1}


@pytest.mark.parametrize("reverse", [False, True])
def test_cyclic_decompositions_find_cheapest_solution(reverse):
    """A <-> B has exits A -> Target and B -> Target Target.

    Both root orders should use the cheaper exit through A.
    """

    class A(Operator):
        def __init__(self, wires):
            super().__init__(wires=wires)

    class B(Operator):
        def __init__(self, wires):
            super().__init__(wires=wires)

    class Target(Operator):
        def __init__(self, wires):
            super().__init__(wires=wires)

    @register_resources({B(Wire[1]): 1})
    def a_to_b(wires):
        B(wires)

    @register_resources({A(Wire[1]): 1})
    def b_to_a(wires):
        A(wires)

    @register_resources({Target(Wire[1]): 1})
    def a_to_target(wires):
        Target(wires)

    @register_resources({Target(Wire[1]): 2})
    def b_to_targets(wires):
        Target(wires)
        Target(wires)

    with local_decomps():
        add_decomps(A, a_to_target, a_to_b)
        add_decomps(B, b_to_a, b_to_targets)
        gates = (B, A) if reverse else (A, B)

        @qjit(capture=True, target="mlir")
        @graph_decomposition(gate_set={Target: 1})
        @qnode(qp.device("null.qubit", wires=1))
        def circuit():
            for gate in gates:
                gate(wires=0)

        resources = qp.analyze(circuit, level="all-user")().resources

    assert resources["Before MLIR Passes"].counts == {"A": 1, "B": 1}
    assert resources["graph-decomposition"].counts == {"Target": 2}


class TestCustomRuleApplication:
    """Integration tests for applying custom decomposition rules end-to-end."""

    def test_fractional_power_decomposition(self):
        """Fractional powers discover rules specific to the base operator."""

        @qjit
        @qnode(qp.device("lightning.qubit", wires=1))
        def circuit():
            qp.pow(qp.X(0), 0.5)
            return qp.expval(qp.Z(0))

        assert qp.math.allclose(circuit(), 0.0, rtol=0, atol=1e-12)

    def test_on_demand_decomposition_preserves_tuple_static_data(self):
        """On-demand decomposition deserializes MLIR ArrayAttr static_data as tuples so operators
        with hashable tuple compilable_argnames (like PartialUnaryStatePreparation) reconstruct."""
        indices = (0, 3, 7, 17, 25)
        coefficients = np.arange(1, 6) / np.sqrt(55)

        @qjit(collect_decomp_rules=False)
        @qnode(qp.device("lightning.qubit", wires=7))
        def circuit(values):
            qp.PartialUnaryStatePreparation(values, range(5), indices, work_wires=(5, 6))
            return qp.state()

        expected = np.zeros(128)
        expected[np.array(indices) << 2] = coefficients
        assert np.allclose(circuit(coefficients), expected)

    def test_fixed_decomp_rule_ignoring_a_parameter(self):
        """Test a ``fixed_decomps`` rule whose body does not use the operator's parameter decomposes end
        to end without crashing."""
        from operator2_dummy_gates import NoParams, SingleParam

        @register_resources({NoParams(reg=Wire[1]): 2})
        def expensive_fixed_decomp(x, reg):  # pylint: disable=unused-argument
            NoParams(reg=reg[0])
            NoParams(reg=reg[0])

        @register_resources({NoParams(reg=Wire[1]): 1})
        def cheaper_decomp(x, reg):  # pylint: disable=unused-argument
            NoParams(reg=reg[0])

        with local_decomps():
            add_decomps(SingleParam, expensive_fixed_decomp, cheaper_decomp)

            @qjit(capture=True, target="mlir")
            @graph_decomposition(
                gate_set={NoParams: 1},
                fixed_decomps={SingleParam: expensive_fixed_decomp},
            )
            @qnode(qp.device("null.qubit", wires=2))
            def circuit():
                SingleParam(x=0.5, reg=[0, 1])

            resources = qp.analyze(circuit, level="all-user")().resources

        # The parameterized SingleParam is decomposed by the graph pass into the target NoParams.
        assert resources["Before MLIR Passes"].counts == {"SingleParam": 1}
        after = resources["graph-decomposition"].counts
        assert "SingleParam" not in after
        assert after.get("NoParams", 0) >= 1

    def test_fixed_decomp_rule_with_a_matrix_parameter(self):
        """Test a rule for an operator whose parameter is a matrix."""
        from operator2_dummy_gates import MockQubitUnitary, NoParams

        @register_resources({NoParams(reg=Wire[1]): 1})
        def qu_to_noparams(matrix, wires):  # pylint: disable=unused-argument
            NoParams(reg=wires[0:1])

        with local_decomps():
            add_decomps(MockQubitUnitary, qu_to_noparams)
            unitary = 1 / jnp.sqrt(2) * jnp.array([[1, 1], [1, -1]], dtype=jnp.complex128)

            @qjit(capture=True, target="mlir")
            @graph_decomposition(
                gate_set={NoParams: 1}, fixed_decomps={MockQubitUnitary: qu_to_noparams}
            )
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                MockQubitUnitary(unitary, wires=[0])

            resources = qp.analyze(circuit, level="all-user")().resources

        assert "MockQubitUnitary" in resources["Before MLIR Passes"].counts
        after = resources["graph-decomposition"].counts
        assert "MockQubitUnitary" not in after
        assert after.get("NoParams", 0) >= 1

    def test_special_symbolic_rules_applied(self):
        """Tests that special symbolic decomposition rules are applied."""

        @qp.register_resources({NoParams(Wire[1]): 1, qp.ops.MidMeasure(Wire[1]): 1})
        def rule_with_mcm(base):
            m0 = qp.measure(base.wires[0])
            qp.cond(m0, NoParams)(base.wires[0])

        with local_decomps():

            add_decomps("Adjoint(NoParams)", rule_with_mcm)

            @qjit(capture=True, target="mlir")
            @graph_decomposition(gate_set={NoParams: 1, qp.ops.MidMeasure: 1})
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                qp.adjoint(NoParams(0))

            resources = qp.analyze(circuit, level="all-user")().resources

        assert "Adjoint(NoParams)" in resources["Before MLIR Passes"].counts
        after = resources["graph-decomposition"].counts
        assert "Adjoint(NoParams)" not in after
        assert after.get("NoParams", 0) == 1
        assert after.get("MidCircuitMeasure", 0) == 1

    def test_fix_decomp_by_name(self):
        """Tests that referring to decomposition rules by name in fixed_decomps work."""

        @qp.register_resources({qp.X: 1})
        def rule1(wires):
            qp.X(wires)

        @qp.register_resources({qp.Y: 2})
        def rule2(wires):
            qp.Y(wires)
            qp.Y(wires)

        with local_decomps():

            add_decomps(NoParamsCustomOp, rule1, rule2)

            @qjit(capture=True, target="mlir")
            @qp.decompose(gate_set={qp.X: 1, qp.Y: 1}, fixed_decomps={NoParamsCustomOp: "rule2"})
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                NoParamsCustomOp(0)

            resources = qp.analyze(circuit, level="all-user")().resources

        assert resources["graph-decomposition"].counts == {"PauliY": 2}

    @pytest.mark.parametrize("option", ["fixed_decomps", "exclude_decomps"])
    def test_fixed_and_exclude_decomps_for_modifier_wrapped_op(self, option):
        """Tests that fixed and excluded decomps keyed by a modifier-wrapped operator name,
        which is quoted in the pass options, are respected."""

        @qp.register_resources({qp.X: 1})
        def rule1(base):
            qp.X(base.wires)

        @qp.register_resources({qp.Y: 2})
        def rule2(base):
            qp.Y(base.wires)
            qp.Y(base.wires)

        rules = {"fixed_decomps": rule2, "exclude_decomps": [rule1]}[option]

        with local_decomps():

            add_decomps("Adjoint(NoParamsCustomOp)", rule1, rule2)

            @qjit(capture=True, target="mlir")
            @graph_decomposition(
                gate_set={qp.X: 1, qp.Y: 1}, **{option: {"Adjoint(NoParamsCustomOp)": rules}}
            )
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                qp.adjoint(NoParamsCustomOp(0))

            resources = qp.analyze(circuit, level="all-user")().resources

        decomposed = resources["graph-decomposition"].counts
        assert decomposed.get("Adjoint(NoParamsCustomOp)", 0) == 0
        assert decomposed.get("PauliX", 0) == 0
        assert decomposed.get("PauliY", 0) == 2

    @pytest.mark.parametrize("exclude_rule", [False, True])
    def test_exclude_decomps(self, exclude_rule):
        """Excluding the cheaper rule forces the graph pass to use the other rule."""

        @qp.register_resources({qp.X: 1})
        def custom_to_x(wires):
            qp.X(wires)

        @qp.register_resources({qp.Y: 2})
        def custom_to_y(wires):
            qp.Y(wires)
            qp.Y(wires)

        with local_decomps():
            add_decomps(NoParamsCustomOp, custom_to_x, custom_to_y)

            @qjit(capture=True, target="mlir")
            @qp.decompose(
                gate_set={qp.X, qp.Y},
                exclude_decomps={NoParamsCustomOp: [custom_to_x.name]} if exclude_rule else None,
            )
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                NoParamsCustomOp(0)

            resources = qp.analyze(circuit, level="all-user")().resources

        expected = {"PauliY": 2} if exclude_rule else {"PauliX": 1}
        assert resources["graph-decomposition"].counts == expected

    def test_fix_decomp_invalid_name(self):
        """Tests that an error is raised by referring to a non-existent rule name."""

        @qjit(capture=True, target="mlir")
        @qp.decompose(gate_set={qp.X}, fixed_decomps={NoParamsCustomOp: "custom_rule"})
        @qnode(qp.device("null.qubit", wires=1))
        def circuit():
            NoParamsCustomOp(0)

        with pytest.raises(ValueError, match="Rule (.*) not found for operator"):
            qp.analyze(circuit, level="all-user")().resources

    def test_fix_decomp_invalid_type(self):
        """Tests that an error is raised by referring to an invalid object."""

        def qfunc():
            pass

        @qjit(capture=True, target="mlir")
        @qp.decompose(gate_set={qp.X}, fixed_decomps={NoParamsCustomOp: qfunc})
        @qnode(qp.device("null.qubit", wires=1))
        def circuit():
            NoParamsCustomOp(0)

        with pytest.raises(AssertionError, match="Fixed decomposition rules must be"):
            qp.analyze(circuit, level="all-user")().resources

    def test_functional_adjoint_region_is_lowered(self):
        """Test that a functional modifier ``qp.adjoint(op)(...)`` is captured as a ``quantum.adjoint``
        region and lowered to an op-level modifier before graph-decomposition (which builds its graph
        from op-level modifiers only). Uses dummy gates to keep the compile fast.
        """

        @register_resources({NoParams(Wire[1]): 1})
        def adj_rule(base):
            NoParams(base.wires[0])

        with local_decomps():

            add_decomps("Adjoint(NoParams)", adj_rule)

            @qjit(capture=True, target="mlir")
            @graph_decomposition(gate_set={NoParams: 1})
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                qp.adjoint(NoParams)(0)

            resources = qp.analyze(circuit, level="all-user")().resources

        after = resources["graph-decomposition"].counts
        assert "Adjoint(NoParams)" not in after
        assert after.get("NoParams", 0) == 1

    def test_functional_control_region_is_lowered(self):
        """Test ``qp.ctrl(op, control=...)(...)`` is captured as a ``quantum.ctrl`` region
        in a quantum program and then it is lowered to an op-level modifier before
        graph-decomposition.
        """

        @register_resources(lambda base, **_: {NoParams(Wire[1]): 1})
        def ctrl_rule(base, **_):
            NoParams(base.wires[0])

        with local_decomps():

            add_decomps("C(NoParams)", ctrl_rule)

            @qjit(capture=True, target="mlir")
            @graph_decomposition(gate_set={NoParams: 1})
            @qnode(qp.device("null.qubit", wires=2))
            def circuit():
                # Functional form: captured as a `quantum.ctrl` region, not an op-level modifier.
                qp.ctrl(NoParams, control=[1])(0)

            resources = qp.analyze(circuit, level="all-user")().resources

        after = resources["graph-decomposition"].counts
        assert "C(NoParams)" not in after
        assert after.get("NoParams", 0) == 1


class TestDecomposeAlias:
    """``qp.decompose`` under capture is an alias for ``graph_decomposition`` (same C++ pass)."""

    @pytest.mark.usefixtures("use_capture")
    @pytest.mark.parametrize("value", [False, None], ids=["false", "none"])
    @pytest.mark.xfail(
        reason="The standalone compiler cannot load operator classes defined only in the test process.",
        raises=CompileError,
        strict=True,
    )
    def test_decompose_none_static_argument(self, value):
        """On-demand decomposition preserves None and Boolean compilable arguments."""

        @register_resources({qp.PauliX: 1})
        def rule(a, wires, **_):
            assert a is value
            qp.PauliX(wires[0])

        with local_decomps():
            add_decomps(CompilableData, rule)

            @qjit(capture=True, target="mlir", collect_decomp_rules=False)
            @qp.decompose(gate_set={"PauliX"})
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                CompilableData(a=value, b=0, thing="test", wires=[0])
                return qp.probs()

            assert f"a = {str(value).lower()}" in circuit.mlir
            resources = qp.analyze(circuit, level=1)().resources

        assert resources.quantum_operations == {"PauliX": 1}

    def test_decompose_matches_graph_decomposition(self):
        """``qp.decompose`` compiles to the exact same MLIR as ``graph_decomposition``."""
        gate_set = {"RX", "RY", "RZ"}

        def build(dec):
            @qjit(capture=True, target="mlir")
            @dec
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                qp.Rot(0.1, 0.2, 0.3, wires=0)
                return qp.probs()

            return circuit

        via_decompose = build(qp.decompose(gate_set=gate_set))
        via_graph = build(graph_decomposition(gate_set=gate_set))

        assert 'apply_registered_pass "graph-decomposition"' in via_decompose.mlir
        assert via_decompose.mlir == via_graph.mlir

    def test_decompose_requires_gate_set(self):
        """qp.decompose without a gate set is rejected with a clear error."""
        with pytest.raises(TypeError, match=r"The gate_set argument is required\."):

            @qjit(capture=True, target="mlir")
            @qp.decompose(gate_set=None)
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                qp.Rot(0.1, 0.2, 0.3, wires=0)
                return qp.probs()

            qp.analyze(circuit, level="all-user")()

    def test_decompose_multiple_matches_graph_decomposition(self):
        """Stacking two ``qp.decompose`` transforms matches stacking ``graph_decomposition``."""
        outer = {"RX", "RY", "RZ", "GlobalPhase"}
        inner = {"RZ", "RY", "PhaseShift", "GlobalPhase"}

        def build(dec_outer, dec_inner):
            @qjit(capture=True, target="mlir")
            @dec_outer
            @dec_inner
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                qp.Rot(0.1, 0.2, 0.3, wires=0)
                return qp.probs()

            return circuit

        via_decompose = build(qp.decompose(gate_set=outer), qp.decompose(gate_set=inner))
        via_graph = build(graph_decomposition(gate_set=outer), graph_decomposition(gate_set=inner))

        # Two graph-decomposition passes are inserted, and the result is identical to the
        # explicit graph_decomposition stacking (alias, not a fork).
        assert via_decompose.mlir.count('apply_registered_pass "graph-decomposition"') == 3
        assert via_decompose.mlir == via_graph.mlir

    def test_decompose_multiple_ordering(self):
        """Stacked ``qp.decompose`` apply innermost-first: a gate retained by the inner pass and
        excluded from the outer gate set is further decomposed away."""

        @qjit(capture=True, target="mlir")
        @qp.decompose(gate_set={"RZ", "GlobalPhase"})
        @qp.decompose(gate_set={"PhaseShift"})
        @qnode(qp.device("null.qubit", wires=1))
        def circuit():
            qp.PhaseShift(0.1, wires=0)
            return qp.expval(qp.PauliZ(0))

        resources = qp.analyze(circuit, level="all-user")().resources
        # phaseshift is allowed by the inner pass
        assert resources["graph-decomposition"].counts == {"PhaseShift": 1}
        # phaseshift is decomposed by the outer pass
        assert resources["graph-decomposition-2"].counts == {"RZ": 1, "GlobalPhase": 1}

    def test_decompose_exclusions_without_rule_collection(self):
        """Exclusions can be forwarded when frontend rule collection is disabled."""

        @qjit(capture=True, target="mlir", collect_decomp_rules=False)
        @qp.decompose(gate_set={qp.RX}, exclude_decomps={qp.RX: list(qp.list_decomps(qp.RX))})
        @qnode(qp.device("null.qubit", wires=1))
        def circuit():
            qp.RX(0.1, wires=0)

        assert "exclude-decomps" in circuit.mlir
        resources = qp.analyze(circuit, level="all-user")().resources
        assert resources["graph-decomposition"].counts == {"RX": 1}

    def test_decompose_rejects_alt_decomps(self):
        """The public PennyLane entry point rejects the removed option."""
        with pytest.raises(TypeError, match="alt_decomps"):
            qp.decompose(gate_set={qp.RX}, alt_decomps={qp.RX: []})


class TestResourceEstimate:
    """Tests for ``resource-estimate`` using the ``qp.estimate`` path.

    ``qp.estimate`` builds ``transform(pass_name="resource-estimate")(gate_set=...)``; under
    capture that must go through ``_handle_decompose_transform`` and emit the
    ``resource-estimate`` pass.
    """

    _resource_estimate = qp.transform(pass_name="resource-estimate")

    def test_resource_estimate_requires_gate_set(self, tmp_path):
        """resource-estimate without a gate set is rejected with a clear error."""
        out = tmp_path / "resources.json"
        with pytest.raises(ValueError, match="requires an explicit 'gate_set'"):

            @qjit(capture=True, skip_preprocess=True, target="mlir")
            @self._resource_estimate(
                gate_set=None,
                output_json=True,
                output_fname=str(out),
            )
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                qp.Rot(0.1, 0.2, 0.3, wires=0)
                return qp.probs()

            circuit()

    def test_resource_estimate_requires_output_json(self, tmp_path):
        """resource-estimate without output_json is rejected with a clear error."""
        out = tmp_path / "resources.json"
        with pytest.raises(ValueError, match="requires an explicit 'output_json'"):

            @qjit(capture=True, skip_preprocess=True, target="mlir")
            @self._resource_estimate(
                gate_set={"RX", "RY", "RZ"},
                output_fname=str(out),
            )
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                qp.Rot(0.1, 0.2, 0.3, wires=0)
                return qp.probs()

            circuit()

    def test_resource_estimate_requires_output_fname(self):
        """resource-estimate without output_fname is rejected with a clear error."""
        with pytest.raises(ValueError, match="requires an explicit 'output_fname'"):

            @qjit(capture=True, skip_preprocess=True, target="mlir")
            @self._resource_estimate(
                gate_set={"RX", "RY", "RZ"},
                output_json=True,
            )
            @qnode(qp.device("null.qubit", wires=1))
            def circuit():
                qp.Rot(0.1, 0.2, 0.3, wires=0)
                return qp.probs()

            circuit()


class TestNumericHamiltonianDecomposition:
    """Tests decomposing Trotter operators that carry a numeric Hamiltonian as a
    hybrid argument, in both their plain and ``qp.adjoint`` forms.
    """

    @staticmethod
    def _random_orthogonal(rng, dim):
        q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
        return q * np.sign(np.diag(r))

    def _cdf_hamiltonian(self):
        rng = np.random.default_rng(42)
        n_orbitals, n_fragments = 2, 1
        return qp.CDFHamiltonian(
            core_tensors=rng.standard_normal((n_fragments + 1, n_orbitals, n_orbitals)),
            leaf_tensors=np.stack(
                [self._random_orthogonal(rng, n_orbitals) for _ in range(n_fragments + 1)]
            ),
            nuc_constant=0.5,
        )

    def _cgf_hamiltonian(self):
        rng = np.random.default_rng(42)
        n_fragments, n_modes, n_modals = 1, 2, 3
        return qp.CGFHamiltonian(
            core_tensors=rng.standard_normal(
                (n_fragments + 1, n_modes, n_modes, n_modals, n_modals)
            ),
            leaf_tensors=np.stack(
                [
                    np.stack([self._random_orthogonal(rng, n_modals) for _ in range(n_modes)])
                    for _ in range(n_fragments + 1)
                ]
            ),
            nuc_constant=0.5,
        )

    @staticmethod
    def _vibronic_hamiltonian():
        n_states, n_modes = 2, 1
        constant = np.zeros((1, n_states, n_states))
        constant[0, 0, 0], constant[0, 1, 1] = 0.4, -0.4
        linear = np.zeros((1, n_states, n_states, n_modes))
        linear[0, 0, 0, 0], linear[0, 1, 1, 0] = 0.2, -0.2
        return qp.VibronicHamiltonian(
            constant=constant,
            linear=linear,
            quadratic=np.zeros((1, n_states, n_states, n_modes, n_modes)),
            kinetic=np.einsum("ab,cd->abcd", np.eye(n_states), np.diag(0.3 * np.ones(n_modes))),
        )

    def test_trotter_vibronic_captures_numeric_hamiltonian(self):
        """Test a ``TrotterVibronic`` carrying a numeric ``VibronicHamiltonian`` is captured to MLIR with
        the Hamiltonian passed through its decomposition rules.
        """
        hamiltonian = self._vibronic_hamiltonian()
        n_states, n_modes, k, b = 2, 1, 2, 3
        n = int(np.ceil(np.log2(n_states)))
        registers = qp.registers(
            {
                "electronic": n,
                "vib_wires": n_modes * k,
                "cache": 2 * k,
                "coefficients": b,
                "phase_gradient": b,
                "work": max(n - 1, 2 * k, 2 * b + 2),
            }
        )
        all_wires = qp.wires.Wires.all_wires(list(registers.values()))

        @qjit(capture=True, target="mlir")
        @qp.decompose(
            gate_set={"QROM", "AQFT", "CNOT", "PhaseShift", "RZ", "Hadamard", "GlobalPhase"},
        )
        @qnode(qp.device("null.qubit", wires=len(all_wires)))
        def circuit():
            qp.TrotterVibronic(
                evolution_time=1.0,
                num_trotter_steps=1,
                hamiltonian=hamiltonian,
                electronic_wires=registers["electronic"],
                vib_wires=registers["vib_wires"],
                cache_wires=registers["cache"],
                coefficient_wires=registers["coefficients"],
                phase_gradient_wires=registers["phase_gradient"],
                work_wires=registers["work"],
                aqft_order=1,
            )
            return qp.probs(wires=registers["electronic"])

        resources = qp.analyze(circuit, level=0)().resources
        assert dict(resources.counts) == {"TrotterVibronic": 1}

    def test_trotter_cdf_decomposes(self):
        """Test that a ``TrotterCDF`` with ``CDFHamiltonian`` decomposes."""
        hamiltonian = self._cdf_hamiltonian()

        @qjit(capture=True, target="mlir")
        @graph_decomposition(gate_set={"BasisRotation", "RZ", "IsingZZ", "GlobalPhase"})
        @qnode(qp.device("null.qubit", wires=4))
        def circuit():
            qp.TrotterCDF(
                evolution_time=1.0, num_trotter_steps=10, hamiltonian=hamiltonian, wires=range(4)
            )

        resources = qp.analyze(circuit, level="all-user")().resources
        assert resources["Before MLIR Passes"].counts == {"TrotterCDF": 1}
        assert resources["graph-decomposition"].counts == {
            "BasisRotation": 44,
            "GlobalPhase": 1,
            "IsingZZ": 66,
            "RZ": 40,
        }

    def test_trotter_cdf_with_fixed_decomp_rule(self):
        """Test a ``fixed_decomps`` rule pins the ``TrotterCDF`` decomposition, so this test stays stable
        regardless of PennyLane's built-in rule.
        """
        hamiltonian = self._cdf_hamiltonian()

        @register_resources({qp.RZ(Float, wires=Wire[1]): 1, qp.GlobalPhase(Float): 1})
        def dummy_cdf_decomp(
            evolution_time, num_trotter_steps, hamiltonian, wires, double_phase, work_wires=()
        ):
            # pylint: disable=redefined-outer-name,unused-argument
            qp.RZ(hamiltonian.nuc_constant * evolution_time, wires=wires[0])
            qp.GlobalPhase(hamiltonian.nuc_constant)

        with local_decomps():
            add_decomps(qp.TrotterCDF, dummy_cdf_decomp)

            @qjit(capture=True, target="mlir")
            @graph_decomposition(
                gate_set={"RZ", "GlobalPhase"},
                fixed_decomps={qp.TrotterCDF: dummy_cdf_decomp},
            )
            @qnode(qp.device("null.qubit", wires=4))
            def circuit():
                qp.TrotterCDF(
                    evolution_time=1.0,
                    num_trotter_steps=10,
                    hamiltonian=hamiltonian,
                    wires=range(4),
                )

            resources = qp.analyze(circuit, level="all-user")().resources

        assert resources["Before MLIR Passes"].counts == {"TrotterCDF": 1}
        assert resources["graph-decomposition"].counts == {"RZ": 1, "GlobalPhase": 1}

    def test_adjoint_trotter_cdf_decomposes(self):
        """Test that ``qp.adjoint(TrotterCDF)`` decomposes.

        ``Adjoint(BasisRotation)`` needs to be listed in the target gate set explicitly
        As PennyLane registers no adjoint decomposition rule for ``BasisRotation``,
        so its adjoint must be a target terminal to be reachable.
        """
        hamiltonian = self._cdf_hamiltonian()

        @qjit(capture=True, target="mlir")
        @graph_decomposition(
            gate_set={"BasisRotation", "Adjoint(BasisRotation)", "RZ", "IsingZZ", "GlobalPhase"}
        )
        @qnode(qp.device("null.qubit", wires=4))
        def circuit():
            qp.adjoint(
                qp.TrotterCDF(
                    evolution_time=1.0,
                    num_trotter_steps=10,
                    hamiltonian=hamiltonian,
                    wires=range(4),
                )
            )

        resources = qp.analyze(circuit, level="all-user")().resources
        assert resources["Before MLIR Passes"].counts == {"Adjoint(TrotterCDF)": 1}
        assert resources["graph-decomposition"].counts == {
            "Adjoint(BasisRotation)": 44,
            "GlobalPhase": 1,
            "IsingZZ": 66,
            "RZ": 40,
        }

    @pytest.mark.skip(
        reason="This test is currently too slow to run in CI. It can be enabled for local testing when needed"
        "until the performance of the decomposition pass is improved."
    )
    def test_trotter_cgf_decomposes(self):
        """Test that a ``TrotterCGF`` with ``CGFHamiltonian`` decomposes."""
        hamiltonian = self._cgf_hamiltonian()

        @qjit(capture=True, target="mlir")
        @graph_decomposition(gate_set={"BasisRotation", "RZ", "IsingZZ", "GlobalPhase"})
        @qnode(qp.device("null.qubit", wires=6))
        def circuit():
            qp.TrotterCGF(
                evolution_time=1.0, num_trotter_steps=10, hamiltonian=hamiltonian, wires=range(6)
            )

        resources = qp.analyze(circuit, level="all-user")().resources
        assert resources["Before MLIR Passes"].counts == {"TrotterCGF": 1}
        assert resources["graph-decomposition"].counts == {
            "BasisRotation": 44,
            "GlobalPhase": 1,
            "IsingZZ": 99,
            "RZ": 60,
        }

    @pytest.mark.skip(
        reason="This test is currently too slow to run in CI. It can be enabled for local testing when needed"
        "until the performance of the decomposition pass is improved."
    )
    def test_adjoint_trotter_cgf_decomposes(self):
        """Test that ``qp.adjoint(TrotterCGF)`` decomposes."""
        hamiltonian = self._cgf_hamiltonian()

        @qjit(capture=True, target="mlir")
        @graph_decomposition(
            gate_set={"BasisRotation", "Adjoint(BasisRotation)", "RZ", "IsingZZ", "GlobalPhase"}
        )
        @qnode(qp.device("null.qubit", wires=6))
        def circuit():
            qp.adjoint(
                qp.TrotterCGF(
                    evolution_time=1.0,
                    num_trotter_steps=10,
                    hamiltonian=hamiltonian,
                    wires=range(6),
                )
            )

        resources = qp.analyze(circuit, level="all-user")().resources
        assert resources["Before MLIR Passes"].counts == {"Adjoint(TrotterCGF)": 1}
        assert resources["graph-decomposition"].counts == {
            "Adjoint(BasisRotation)": 44,
            "IsingZZ": 99,
            "RZ": 60,
        }

    def test_control_trotter_cdf_decomposes(self):
        """Test that ``qp.ctrl(TrotterCDF)`` decomposes.

        This targets a controlled gate set whose terminals are register-mode
        controlled rules (``C(BasisRotation)``, ``C(RZ)``, ``C(IsingZZ)``). It
        exercises the register-mode controlled lowering path, in particular the
        ``C(GlobalPhase) -> PhaseShift`` reduction where the controlled rule has
        an empty (grouped) base-wire operand slot.
        """
        hamiltonian = self._cdf_hamiltonian()

        @qjit(capture=True, target="mlir")
        @graph_decomposition(
            gate_set={
                "C(BasisRotation)",
                "C(RZ)",
                "C(IsingZZ)",
                "PhaseShift",
                "GlobalPhase",
            }
        )
        @qnode(qp.device("null.qubit", wires=5))
        def circuit():
            qp.ctrl(
                qp.TrotterCDF(
                    evolution_time=1.0,
                    num_trotter_steps=10,
                    hamiltonian=hamiltonian,
                    wires=range(4),
                ),
                control=[4],
            )

        resources = qp.analyze(circuit, level="all-user")().resources
        assert resources["Before MLIR Passes"].counts == {"1C(TrotterCDF)": 1}
        assert resources["graph-decomposition"].counts == {
            "1C(BasisRotation)": 44,
            "1C(IsingZZ)": 66,
            "1C(RZ)": 40,
            "GlobalPhase": 1,
            "PhaseShift": 1,
        }

    @pytest.mark.skip(
        reason="This test is currently too slow to run in CI. It can be enabled for local testing when needed"
        "until the performance of the decomposition pass is improved."
    )
    def test_control_trotter_cgf_decomposes(self):
        """Test that ``qp.ctrl(TrotterCGF)`` decomposes.

        Like :meth:`test_control_trotter_cdf_decomposes`, this uses a register-mode
        controlled gate set to exercise the controlled lowering path, including the
        ``C(GlobalPhase) -> PhaseShift`` reduction with an empty grouped base-wire slot.
        """
        hamiltonian = self._cgf_hamiltonian()

        @qjit(capture=True, target="mlir")
        @graph_decomposition(
            gate_set={
                "C(BasisRotation)",
                "C(RZ)",
                "C(IsingZZ)",
                "PhaseShift",
                "GlobalPhase",
            }
        )
        @qnode(qp.device("null.qubit", wires=7))
        def circuit():
            qp.ctrl(
                qp.TrotterCGF(
                    evolution_time=1.0,
                    num_trotter_steps=10,
                    hamiltonian=hamiltonian,
                    wires=range(6),
                ),
                control=[6],
            )

        resources = qp.analyze(circuit, level="all-user")().resources
        assert resources["Before MLIR Passes"].counts == {"1C(TrotterCGF)": 1}
        assert resources["graph-decomposition"].counts == {
            "1C(BasisRotation)": 44,
            "1C(IsingZZ)": 99,
            "1C(RZ)": 60,
            "GlobalPhase": 1,
            "PhaseShift": 1,
        }

    @pytest.mark.skip(
        reason="This test is currently too slow to run in CI. It can be enabled for local testing when needed"
        "until the performance of the decomposition pass is improved."
    )
    def test_control_adjoint_trotter_cdf_decomposes(self):
        """Test that nested ``qp.ctrl`` and ``qp.adjoint`` on a ``TrotterCDF`` decomposes."""
        hamiltonian = self._cdf_hamiltonian()
        gate_set = {
            "C(Adjoint(BasisRotation))",
            "C(CNOT)",
            "CRZ",
            "GlobalPhase",
            "PauliX",
            "PhaseShift",
        }
        expected = {
            "1C(Adjoint(BasisRotation))": 44,
            "1C(CNOT)": 132,
            "CRZ": 106,
            "GlobalPhase": 1,
            "PauliX": 212,
            "PhaseShift": 1,
        }

        @qjit(capture=True, target="mlir")
        @graph_decomposition(gate_set=gate_set)
        @qnode(qp.device("null.qubit", wires=5))
        def ctrl_of_adjoint():
            qp.ctrl(
                qp.adjoint(
                    qp.TrotterCDF(
                        evolution_time=1.0,
                        num_trotter_steps=10,
                        hamiltonian=hamiltonian,
                        wires=range(4),
                    )
                ),
                control=[4],
            )

        @qjit(capture=True, target="mlir")
        @graph_decomposition(gate_set=gate_set)
        @qnode(qp.device("null.qubit", wires=5))
        def adjoint_of_ctrl():
            qp.adjoint(
                qp.ctrl(
                    qp.TrotterCDF(
                        evolution_time=1.0,
                        num_trotter_steps=10,
                        hamiltonian=hamiltonian,
                        wires=range(4),
                    ),
                    control=[4],
                )
            )

        for circuit in (ctrl_of_adjoint, adjoint_of_ctrl):
            resources = qp.analyze(circuit, level="all-user")().resources
            assert resources["Before MLIR Passes"].counts == {"1C(Adjoint(TrotterCDF))": 1}
            assert resources["graph-decomposition"].counts == expected


def test_custom_op_that_decomposes_to_basis_rotation():
    """Test that the correct BasisRotation decomposition rules are both available and being used."""

    def rule_resource_fn(matrix, wires):
        spec = Complex if qp.math.get_dtype_name(matrix).startswith("complex") else Float
        return {qp.BasisRotation(spec[2, 2], Wire[2]): 1}

    @qp.register_resources(rule_resource_fn)
    def rule(matrix, wires):
        qp.BasisRotation(matrix, wires)

    with qp.decomposition.local_decomps():
        qp.add_decomps(MockQubitUnitary, rule)

        gate_set = {"SingleExcitation", "PhaseShift"}

        @qp.qjit(target="mlir", capture=True)
        @graph_decomposition(gate_set=gate_set)
        @qp.qnode(qp.device("null.qubit", wires=2))
        def parent_circuit_complex():
            complex_mat = jnp.array(
                [
                    [-0.77228482 + 0.0j, -0.02959195 + 0.63458685j],
                    [0.63527644 + 0.0j, -0.03597397 + 0.77144651j],
                ]
            )
            MockQubitUnitary(complex_mat, [0, 1])
            return qp.probs()

        resources = qp.analyze(parent_circuit_complex, level="all-user")().resources
        assert resources["Before MLIR Passes"].counts == {"MockQubitUnitary": 1}
        assert resources["graph-decomposition"].counts == {
            "PhaseShift": 3,
            "SingleExcitation": 1,
        }

        @qp.qjit(target="mlir", capture=True)
        @graph_decomposition(gate_set=gate_set)
        @qp.qnode(qp.device("null.qubit", wires=2))
        def parent_circuit_real():
            real_mat = jnp.array([[0.76484219, 0.64421769], [0.64421769, -0.76484219]])
            MockQubitUnitary(real_mat, [0, 1])
            return qp.probs()

        resources = qp.analyze(parent_circuit_real, level="all-user")().resources
        assert resources["Before MLIR Passes"].counts == {"MockQubitUnitary": 1}
        assert resources["graph-decomposition"].counts == {
            "PhaseShift": 1,
            "SingleExcitation": 1,
        }


def test_multirz():
    """
    Test that decomposing qp.multirz works correctly.
    """

    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def c():
        qp.Hadamard(0)
        qp.Hadamard(1)
        qp.MultiRZ(1.3, wires=[0])
        qp.MultiRZ(7.8, wires=[0, 1])
        return qp.state()

    reference = c()

    @qp.qjit(capture=True)
    @qp.decompose(gate_set={"PauliRot", "PhaseShift", "RX", "RZ", "Hadamard"})
    def wrap():
        return c()

    decomposed = wrap()
    assert np.allclose(np.asarray(decomposed), np.asarray(reference))


if __name__ == "__main__":
    pytest.main(["-x", __file__])
