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

"""Type handling utilities for decomposition rule lowering."""

import re
from typing import NewType, TypedDict

import numpy as np
from jax._src.interpreters.mlir import dtype_to_ir_type
from jax._src.lib.mlir import ir
from pennylane2.typing import AbstractArray

from catalyst.jax_extras.lowering import mlir_build_context

# Distinguish graph IDs from names for static checking; this does not validate the string.
SerializedGraphOpID = NewType("SerializedGraphOpID", str)


class _RuleBuilderArgs(TypedDict):
    """Shared builder arguments.

    Typed keys keep operator names and serialized IDs distinct when unpacking ``**common`` in `build_decomp_rule_variants`.
    """

    op_name: str
    op_id: SerializedGraphOpID
    dynamic_shape: dict
    wire_lens: dict
    static_data: dict
    extra_data: dict
    is_custom_op: bool
    op_cls: type | None
    estimate_decomps: bool


_MLIR_DTYPES_TO_PY_DTYPES = {
    "i1": np.bool_,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "f16": np.float16,
    "f32": np.float32,
    "f64": np.float64,
    "complex<f32>": np.complex64,
    "complex<f64>": np.complex128,
}


def convert_item_to_mlir_type(item, is_special_lowering=False):
    """Convert a string or PennyLane AbstractArray to an mlir type annotation.

    The type is spelled by MLIR's own printer, applied to the type the value lowers to, which is
    what ``printDynamicShape`` in mlir/lib/Quantum/IR/QuantumInterfaces.cpp does as well. One
    printer spelling both sides is what keeps a rule compiled here findable by the
    ``graph-decomposition`` pass.
    """
    if isinstance(item, str):
        return item

    with mlir_build_context():
        element_type = dtype_to_ir_type(np.dtype(item.dtype))
        if is_special_lowering and item.shape == ():
            return str(element_type)
        return str(ir.RankedTensorType.get(item.shape, element_type))


def abstract_array_from_mlir_str(mlir_str: str) -> AbstractArray:
    """Parse a scalar or statically shaped ranked tensor MLIR type string.

    Raises:
        TypeError: if the input is not a string.
        ValueError: if the string is not a supported MLIR array type.
    """
    if not isinstance(mlir_str, str):
        raise TypeError(f"Expected an MLIR type string, got {type(mlir_str).__name__}")

    shape = ()
    dtype = mlir_str
    if match := re.fullmatch(r"tensor<((?:\d+x)*)(.*)>", mlir_str):
        dimensions, dtype = match.groups()
        shape = tuple(int(dimension) for dimension in dimensions.split("x") if dimension)

    if dtype not in _MLIR_DTYPES_TO_PY_DTYPES:
        raise ValueError(f"Unsupported MLIR array type: {mlir_str!r}")
    return AbstractArray(shape, _MLIR_DTYPES_TO_PY_DTYPES[dtype])
