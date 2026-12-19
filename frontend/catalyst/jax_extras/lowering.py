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
"""Jax extras module containing functions related to the StableHLO lowering"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import textwrap

import jax
import numpy as np
from jax._src import core
from jax._src.effects import ordered_effects as jax_ordered_effects
from jax._src.interpreters.mlir import _module_name_regex
from jax._src.interpreters.pxla import _jaxpr_replicas as jaxpr_replicas
from jax._src.sharding_impls import AxisEnv, ReplicaAxisContext
from jax.extend.core import ClosedJaxpr
from jax.interpreters.mlir import (
    AxisContext,
    LoweringParameters,
    ModuleContext,
    ir,
    lower_jaxpr_to_fun,
    lowerable_effects,
)
from jaxlib.mlir.dialects.builtin import ModuleOp
from jaxlib.mlir.dialects.func import FuncOp
from pennylane2.logging import debug_logger

import catalyst
from catalyst.utils.exceptions import CompileError
from catalyst.utils.patching import Patcher

# pylint: disable=protected-access

__all__ = ("jaxpr_to_mlir", "custom_lower_jaxpr_to_module")

from catalyst.jax_extras.patches import (
    _no_clean_up_dead_vars,
    get_aval2,
    patched_multi_broadcast_in_dim,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


@debug_logger
def jaxpr_to_mlir(jaxpr, func_name, arg_names):
    """Lower a Jaxpr into an MLIR module.

    Args:
        jaxpr(Jaxpr): Jaxpr code to lower
        func_name(str): function name
        arg_names(list[str]): list of argument names

    Returns:
        module: the MLIR module corresponding to ``func``
        context: the MLIR context corresponding
    """

    with Patcher(
        (jax._src.interpreters.partial_eval, "get_aval", get_aval2),
        (jax._src.core, "clean_up_dead_vars", _no_clean_up_dead_vars),
        (jax._src.interpreters.mlir, "multi_broadcast_in_dim", patched_multi_broadcast_in_dim),
    ):
        nrep = jaxpr_replicas(jaxpr)
        effects = jax_ordered_effects.filter_in(jaxpr.effects)
        axis_context = ReplicaAxisContext(AxisEnv(nrep, (), ()))
        module, context = custom_lower_jaxpr_to_module(
            func_name="jit_" + func_name,
            module_name=func_name,
            jaxpr=jaxpr,
            effects=effects,
            platform="cpu",
            axis_context=axis_context,
            arg_names=arg_names,
        )

    return module, context


def _remove_empty_function_attrs(func_op: FuncOp) -> None:
    """Drop redundant JAX attributes that textual MLIR omits but bytecode preserves."""
    attrs = func_op.attributes
    for name in ("arg_attrs", "res_attrs"):
        if name in attrs and all(len(entry) == 0 for entry in attrs[name]):
            del attrs[name]


# pylint: disable=too-many-arguments
@debug_logger
def custom_lower_jaxpr_to_module(
    func_name: str,
    module_name: str,
    jaxpr: ClosedJaxpr,
    effects,
    platform: str,
    axis_context: AxisContext,
    replicated_args=None,
    arg_names=None,
    arg_shardings=None,
    result_shardings=None,
):
    """Lowers a top-level jaxpr to an MLIR module.

    Handles the quirks of the argument/return value passing conventions of the
    runtime.

    This function has been modified from its original form in the JAX project at
    https://github.com/google/jax/blob/c4d590b1b640cc9fcfdbe91bf3fe34c47bcde917/jax/interpreters/mlir.py#L625version
    released under the Apache License, Version 2.0, with the following copyright notice:

    Copyright 2021 The JAX Authors.
    """

    if any(lowerable_effects.filter_not_in(jaxpr.effects)):  # pragma: no cover
        raise ValueError(f"Cannot lower jaxpr with effects: {jaxpr.effects}")

    assert platform == "cpu"
    assert arg_shardings is None
    assert result_shardings is None

    # MHLO channels need to start at 1
    channel_iter = 1
    # Create a keepalives list that will be mutated during the lowering.
    keepalives = []
    host_callbacks = []
    custom_lowering_rules = (
        catalyst.jax_primitives.CUSTOM_LOWERING_RULES
        + catalyst.from_plxpr.qref_jax_primitives.CUSTOM_LOWERING_RULES
    )
    lowering_params = LoweringParameters(override_lowering_rules=custom_lowering_rules)
    ctx = ModuleContext(
        backend=None,
        platforms=[platform],
        axis_context=axis_context,
        keepalives=keepalives,
        channel_iterator=channel_iter,
        host_callbacks=host_callbacks,
        lowering_parameters=lowering_params,
    )
    ctx.context.allow_unregistered_dialects = True
    with ctx.context, ir.Location.unknown(ctx.context):
        # register_dialect()
        # Remove module name characters that XLA would alter. This ensures that
        # XLA computation preserves the module name.
        module_name = _module_name_regex.sub("_", module_name)
        ctx.module.operation.attributes["sym_name"] = ir.StringAttr.get(module_name)

        const_args = core.jaxpr_const_args(jaxpr.jaxpr)
        const_arg_avals = [core.shaped_abstractify(c) for c in const_args]
        num_const_args = len(const_arg_avals)
        in_avals = const_arg_avals + jaxpr.in_avals

        # Use main_function=False to preserve the function name (e.g., "jit_func")
        # instead of renaming it to "main"
        lower_jaxpr_to_fun(
            ctx,
            func_name,
            jaxpr,
            effects,
            num_const_args=num_const_args,
            in_avals=in_avals,
            main_function=False,
            replicated_args=replicated_args,
            arg_names=arg_names,
            arg_shardings=arg_shardings,
            result_shardings=result_shardings,
        )

        # Normalize function attributes and linkage, including in nested QNode modules.
        worklist = [*ctx.module.body.operations]
        while worklist:
            op = worklist.pop()
            if isinstance(op, FuncOp):
                _remove_empty_function_attrs(op)
                if str(op.name).startswith('"jit_'):
                    op.attributes["sym_visibility"] = ir.StringAttr.get("public")
                else:
                    op.attributes["llvm.linkage"] = ir.Attribute.parse("#llvm.linkage<internal>")
            elif isinstance(op, ModuleOp):
                worklist += [*op.body.operations]

    return ctx.module, ctx.context


@contextlib.contextmanager
def mlir_build_context():
    """Provide an MLIR context and location for attribute and type construction."""
    if current := ir.Context.current:
        with ir.Location.unknown(context=current):
            yield current
    else:
        with ir.Context() as context, ir.Location.unknown(context=context):
            yield context


def _dense_attribute_from_array(array):
    """Build a dense elements attribute holding the contents of a NumPy array."""
    # A dense attribute reads the array's buffer directly, so it has to be C-contiguous. `asarray`
    # leaves a 0-d array 0-d, which `ascontiguousarray` would promote to rank 1.
    array = np.asarray(array, order="C")

    # Unsigned data has to say so in its type: read as signless, a `uint8` 250 comes back as -6.
    signless = not np.issubdtype(array.dtype, np.unsignedinteger)
    try:
        return ir.DenseElementsAttr.get(array, signless=signless)
    except ValueError as exc:
        raise CompileError(
            f"Cannot convert a NumPy array of dtype {array.dtype} to an MLIR attribute."
        ) from exc


def get_mlir_attribute_from_pyval(value):
    """
    Given a value of any type, construct an mlir attribute of corresponding type.

    We set up the context and location outside because recursive calls to this function
    will segfault if multiple `Context()`s are instantiated.
    """

    attr = None
    match value:
        case ir.Attribute():
            attr = value

        case bool():
            attr = ir.BoolAttr.get(value)

        case int():
            if -9223372036854775808 <= value < 0:  # 2**63
                attr = ir.IntegerAttr.get(ir.IntegerType.get_signed(64), value)
            elif 0 <= value < 9223372036854775808:  # = 2**63
                attr = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)
            else:
                raise CompileError(textwrap.dedent("""
                    Large integer attributes currently not supported in MLIR,
                    see https://github.com/llvm/llvm-project/issues/128072
                    """))

        case float():
            attr = ir.FloatAttr.get(ir.F64Type.get(), value)

        case str():
            attr = ir.StringAttr.get(value)

        case None:
            attr = ir.TypeAttr.get(ir.NoneType.get())
        # A NumPy scalar is the same static data as the Python number it holds, so it gets the same
        # attribute rather than a rank-0 dense one. `np.bool_` unwraps to `bool` here.
        case np.generic():
            attr = get_mlir_attribute_from_pyval(value.item())

        case np.ndarray():
            attr = _dense_attribute_from_array(value)

        case list() | tuple():
            element_attrs = [get_mlir_attribute_from_pyval(elem) for elem in value]
            attr = ir.ArrayAttr.get(element_attrs)

        case dict():
            named_attrs = {}
            for k, v in value.items():
                if not isinstance(k, str):
                    raise CompileError(
                        f"Dictionary keys for MLIR DictionaryAttr must be strings, got: {type(k)}"
                    )
                named_attrs[k] = get_mlir_attribute_from_pyval(v)
            attr = ir.DictAttr.get(named_attrs)

        case _ if dataclasses.is_dataclass(value):
            attr = get_mlir_attribute_from_pyval(dataclasses.asdict(value))

        case _:
            raise CompileError(f"Cannot convert Python type {type(value)} to an MLIR attribute.")

    return attr
