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

"""QEC Logical to QEC Physical dialect conversion.

This module contains the implementation of the xDSL convert-qecl-to-qecp dialect-conversion pass.
To apply this pass, the QEC code must be know.

Known Limitations
-----------------

The convert-qecl-to-qecp pass has the following known limitations:

  * No support for QEC codes where the number of logical qubits per codeblock, k, is greater than 1.
  * No support for non-CSS codes.
  * Only supports the transversal gates defined in the `QecCode` + T gates.
  * Only logical Pauli Z observables (computational basis) are supported for lowering `qecl.measure`
    operations.
  * The generated QEC-cycles are not fault-tolerant - they don't account for potential errors in
    the syndrome qubits/measurements.
  * The encoding procedure to create the logical zero state in a codeblock is not optimized for
    efficiency.
  * Only thoroughly tested with the [[7, 1, 3]] Steane code, and to a lesser extent the [[9, 1, 3]]
    Shor code, but it should be generalizable to other k=1 CSS stabilizer codes.
"""

import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import cast

import numpy as np
from xdsl.builder import ImplicitBuilder
from xdsl.context import Context
from xdsl.dialects import arith, builtin, func, linalg, scf, tensor
from xdsl.dialects.builtin import (
    I1,
    ArrayAttr,
    DenseArrayBase,
    IndexType,
    IntegerType,
    StringAttr,
    SymbolRefAttr,
    TensorType,
    i1,
    i32,
    i64,
)
from xdsl.ir import Block, BlockArgument, OpResult, Region
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    TypeConversionPattern,
    attr_type_rewrite_pattern,
    op_type_rewrite_pattern,
)

from catalyst.python_interface.dialects import qecl, qecp
from catalyst.python_interface.pass_api.compiler_transform import compiler_transform
from catalyst.python_interface.transforms.qecp.qec_code_lib import qecp_gate_op_from_string
from catalyst.python_interface.transforms.qecp.tanner_graph_lib import (
    parity_check_matrix_to_tanner_csc,
)
from catalyst.utils.exceptions import CompileError

from ..qecl.convert_quantum_to_qecl import _get_idx_value_or_attr_from_extract_or_insert_op
from .convert_qecl_noise_to_qec_noise import ConvertQECLNoiseOpToQECPNoisePass
from .qec_code_lib import QecCode

# pylint: disable=too-many-lines


class CheckType(StrEnum):
    """Check types for QEC codes. Currently limited to CSS codes (X and Z checks)."""

    X = "X"
    Z = "Z"


# MARK: Type Conversion Pattern


@dataclass
class CodeblockTypeConversion(TypeConversionPattern):
    """Codeblock type conversion pattern from qecl.codeblock -> qecp.codeblock."""

    qec_code: QecCode = field(kw_only=True)

    @attr_type_rewrite_pattern
    def convert_type(self, typ: qecl.LogicalCodeblockType) -> qecp.PhysicalCodeblockType:
        """Type conversion rewrite pattern for logical codeblock types."""
        if typ.k.value.data != self.qec_code.k:
            raise CompileError(
                f"Failed to convert type {typ} with QEC code '{self.qec_code}'; codeblock has "
                f"k = {typ.k.value.data} but QEC code has k = {self.qec_code.k}"
            )

        return qecp.PhysicalCodeblockType(typ.k, self.qec_code.n)


@dataclass
class HyperRegisterTypeConversion(TypeConversionPattern):
    """Hyper-register type conversion pattern from qecl.hyperreg -> qecp.hyperreg."""

    qec_code: QecCode = field(kw_only=True)

    @attr_type_rewrite_pattern
    def convert_type(self, typ: qecl.LogicalHyperRegisterType) -> qecp.PhysicalHyperRegisterType:
        """Type conversion rewrite pattern for physical codeblock types."""
        if typ.k.value.data != self.qec_code.k:
            raise CompileError(
                f"Failed to convert type {typ} with QEC code '{self.qec_code}'; hyper-register "
                f"has k = {typ.k.value.data} but QEC code has k = {self.qec_code.k}"
            )

        return qecp.PhysicalHyperRegisterType(typ.width, typ.k, self.qec_code.n)


# MARK: Alloc/Dealloc Patterns


@dataclass
class AllocationConversion(RewritePattern):
    """Op conversion pattern from qecl.alloc -> qecp.alloc."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: qecl.AllocOp, rewriter: PatternRewriter):
        """Op conversion rewrite pattern for lowering ops that allocate codeblocks."""
        rewriter.replace_op(op, qecp.AllocOp(op.result_types[0]))


@dataclass
class DeallocationConversion(RewritePattern):
    """Op conversion pattern from qecl.dealloc -> qecp.dealloc."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: qecl.DeallocOp, rewriter: PatternRewriter):
        """Op conversion rewrite pattern for lowering ops that allocate codeblocks."""
        rewriter.replace_op(op, qecp.DeallocOp(op.hyper_reg))


@dataclass
class DeallocCodeBlockConversion(RewritePattern):
    """Op conversion pattern from qecl.dealloc_cb -> qecp.dealloc_cb."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: qecl.DeallocCodeblockOp, rewriter: PatternRewriter):
        """Op conversion rewrite pattern for lowering ops that allocate codeblocks."""
        rewriter.replace_op(op, qecp.DeallocCodeblockOp(op.codeblock))


# MARK: Extract/Insert Patterns


@dataclass
class ExtractBlockConversion(RewritePattern):
    """Op conversion pattern from qecl.extract_block -> qecp.extract_block."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: qecl.ExtractCodeblockOp, rewriter: PatternRewriter):
        """Op conversion rewrite pattern for lowering ops that allocate codeblocks."""
        idx = _get_idx_value_or_attr_from_extract_or_insert_op(op, rewriter)
        rewriter.replace_op(op, qecp.ExtractCodeblockOp(op.hyper_reg, idx))


@dataclass
class InsertBlockConversion(RewritePattern):
    """Op conversion pattern from qecl.insert_block -> qecp.insert_block."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: qecl.InsertCodeblockOp, rewriter: PatternRewriter):
        """Op conversion rewrite pattern for lowering ops that allocate codeblocks."""
        idx = _get_idx_value_or_attr_from_extract_or_insert_op(op, rewriter)
        rewriter.replace_op(op, qecp.InsertCodeblockOp(op.in_hyper_reg, idx, op.codeblock))


# MARK: Encode Op Pattern


@dataclass
class EncodeOpConversion(RewritePattern):
    """Converts qecl.encode [zero] to the equivalent subroutine of qecp gates"""

    qec_code: QecCode
    encode_subroutine: func.FuncOp

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: qecl.EncodeOp, rewriter: PatternRewriter):
        """Rewrite pattern for `qecl.encode [zero]` op"""

        if not op.init_state.data == "zero":  # pragma: no cover
            raise NotImplementedError(
                "Lowering qecl.EncodeOp to the qecp dialect is only implemented "
                "for init_state 'zero'"
            )

        in_codeblock = cast(
            qecl.LogicalCodeBlockSSAValue | qecp.PhysicalCodeBlockSSAValue, op.in_codeblock
        )

        if (k := in_codeblock.type.k.value.data) != self.qec_code.k:  # pragma: no cover
            raise CompileError(
                f"Circuit expressed in the qecl dialect with k={k} is not compatible with "
                f"lowering to a code with k={self.qec_code.k}"
            )

        callee = builtin.SymbolRefAttr(self.encode_subroutine.sym_name)
        arguments = (in_codeblock,)
        return_types = self.encode_subroutine.function_type.outputs.data
        callOp = func.CallOp(callee, arguments, return_types)

        rewriter.replace_op(op, callOp)


# MARK: Fabricate Op Pattern


@dataclass
class FabricateOpConversion(RewritePattern):
    """Converts qecl.fabricate to the equivalent subroutine of qecp gates"""

    qec_code: QecCode
    fabricate_subroutines: dict[str, func.FuncOp]

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: qecl.FabricateOp, rewriter: PatternRewriter):
        """Rewrite pattern for `qecl.fabricate` op"""

        supported_states = list(self.fabricate_subroutines)
        if op.init_state.data not in supported_states:  # pragma: no cover
            raise NotImplementedError(
                f"Lowering qecl.FabricateOp to the qecp dialect is only implemented "
                f"for the following init_states: {supported_states}"
            )

        if (k := op.out_codeblock.type.k.value.data) != self.qec_code.k:  # pragma: no cover
            raise CompileError(
                f"Circuit expressed in the qecl dialect with k={k} is not compatible with "
                f"lowering to a code with k={self.qec_code.k}"
            )

        subroutine = self.fabricate_subroutines[op.init_state.data]
        callee = builtin.SymbolRefAttr(subroutine.sym_name)
        return_types = subroutine.function_type.outputs.data
        callOp = func.CallOp(callee, arguments=(), return_types=return_types)
        rewriter.replace_op(op, callOp)


# MARK: QEC Cycle Op Pattern


@dataclass
class QecCycleOpConversion(RewritePattern):
    """Converts qecl.qec to the equivalent subroutine of qecp gates."""

    qec_code: QecCode
    qec_cycle_subroutine: func.FuncOp

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: qecl.QecCycleOp, rewriter: PatternRewriter):
        """Rewrite pattern for `qecl.qec` ops."""

        in_codeblock = cast(
            qecl.LogicalCodeBlockSSAValue | qecp.PhysicalCodeBlockSSAValue, op.in_codeblock
        )

        if (k := in_codeblock.type.k.value.data) != self.qec_code.k:  # pragma: no cover
            raise CompileError(
                f"Circuit expressed in the qecl dialect with k={k} is not compatible with "
                f"lowering to a code with k={self.qec_code.k}"
            )

        callee = builtin.SymbolRefAttr(self.qec_cycle_subroutine.sym_name)
        arguments = (in_codeblock,)
        return_types = self.qec_cycle_subroutine.function_type.outputs.data
        callOp = func.CallOp(callee, arguments, return_types)

        rewriter.replace_op(op, callOp)


# MARK: Measure Op Pattern


@dataclass(frozen=True)
class MeasureOpConversion(RewritePattern):
    """Converts `qecl.measure` ops to a call to a subroutine that performs a transversal measurement
    on the physical codeblock.

    In order to make the corresponding logical measurement outcome(s) of the `qecl.measure` op
    available for subsequent use, this pattern also inserts operations that perform physical-
    measurement decoding on the results of the transversal measurements, which return the
    corresponding k logical measurement outcomes. The method to perform this decoding is to compute
    the parity of the physical measurement results that correspond to the qubits acted on by the
    logical Pauli observable. Currently, only logical Pauli Z observables (computational basis) are
    supported.

    While this rewrite pattern may appear as though it supports arbitrary values of k, it is
    important to note that as implemented, it does not consider the `idx` attribute/operand of the
    `qecl.measure` op, which indicates the position of the logical qubit within the codeblock to
    measure. Therefore, for codes with k > 1, it is not possible to perform a measurement that
    corresponds to a single logical qubit within the codeblock since the measurement is transversal
    and collapses the entire state of the codeblock.
    """

    qec_code: QecCode

    measure_subroutine: func.FuncOp | None
    physical_meas_decode_subroutine: func.FuncOp | None

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: qecl.MeasureOp, rewriter: PatternRewriter):
        """Rewrite pattern for `qecl.measure` ops."""

        k = op.out_codeblock.type.k.value.data

        # The type-converter should already raise a CompileError if the values of k don't agree;
        # assert just in case.
        assert k == self.qec_code.k, (
            f"Value mismatch: codeblock {op.out_codeblock} has k = {k} but QEC code has "
            f"k = {self.qec_code.k}"
        )

        assert (
            self.measure_subroutine is not None
        ), f"Program contains at least one '{op.name}' op but the measurement subroutine is None"

        assert self.physical_meas_decode_subroutine is not None, (
            f"Program contains at least one '{op.name}' op but the decode-physical-measurement "
            "subroutine is None"
        )

        ops_to_insert = (
            measure_call_op := func.CallOp(
                callee=SymbolRefAttr(self.measure_subroutine.sym_name),
                arguments=(op.in_codeblock,),
                return_types=self.measure_subroutine.function_type.outputs.data,
            ),
            decode_call_op := func.CallOp(
                callee=SymbolRefAttr(self.physical_meas_decode_subroutine.sym_name),
                arguments=(measure_call_op.results[0],),
                return_types=self.physical_meas_decode_subroutine.function_type.outputs.data,
            ),
            extract_idx_op := arith.ConstantOp.from_int_and_width(0, IndexType()),
            tensor_extract_op := tensor.ExtractOp(
                decode_call_op.results[0], indices=extract_idx_op.result, result_type=i1
            ),
        )

        new_results = (tensor_extract_op.result, measure_call_op.results[1])

        rewriter.replace_op(op, ops_to_insert, new_results=new_results)


# MARK: Transversal Gate Patterns


@dataclass(frozen=True)
class TransversalGateConversion(RewritePattern):
    """Converts transversal single-qubit `qecl` gate ops specified in the QEC code definition to
    a call to a subroutine that performs the transversal gate on the physical codeblock.

    As implemented, this pattern does not use the `idx` attribute/operand of the logical gate
    op, which indicates the position of the logical qubit within the codeblock to act on. The
    current implementation for specifying gates also doesn't allow for specifying different patterns
    for different qubits within a codeblock. We assume `k=1` and therefore `idx=0`.
    """

    qec_code: QecCode

    gate_subroutines: dict[str, func.FuncOp]

    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: qecl.SingleQubitLogicalGateOp | qecl.CnotOp, rewriter: PatternRewriter
    ):
        """Rewrite pattern for ``qecl.SingleQubitLogicalGateOp`` ops and `qecl.CnotOp`` ops,
        if they are defined as transversal in the provided QEC code."""

        gate_name = op.name.split(".")[1]  # op.name is "qecl.gate_name"

        if getattr(op, "adjoint", None):
            gate_name = f"{gate_name}_adj"

        op_codeblocks = (
            (op.in_ctrl_codeblock, op.in_trgt_codeblock)
            if gate_name in self.qec_code.transversal_2q_gates
            else (op.in_codeblock,)
        )

        k = op_codeblocks[0].type.k.value.data

        # The type-converter should already raise a CompileError if the values of k don't agree;
        # assert just in case.
        assert k == self.qec_code.k, (
            f"Value mismatch: codeblock {op.out_codeblock} has k = {k} but QEC code has "
            f"k = {self.qec_code.k}"
        )

        if k > 1:
            raise NotImplementedError(
                "Lowering logical gates to the `qecp` dialect is not implemented for k > 1 codes"
            )

        gate_subroutine = self.gate_subroutines.get(gate_name, None)

        if gate_subroutine is None:
            # gates that aren't defined transversally in the QEC code are ignored here
            # they will need to be handled by a different pattern
            return

        subroutine_call_op = func.CallOp(
            callee=SymbolRefAttr(gate_subroutine.sym_name),
            arguments=op_codeblocks,
            return_types=tuple(cb.type for cb in op_codeblocks),
        )

        rewriter.replace_op(op, subroutine_call_op)


# MARK: Signature update


@dataclass(frozen=True)
class UpdateFunctionSignatures(RewritePattern):
    """Update types for any FuncOps in the IR whose input/output types have changed."""

    # pylint: disable=unused-argument
    @op_type_rewrite_pattern
    def match_and_rewrite(self, funcop: func.FuncOp, rewriter: PatternRewriter):
        """Match all FuncOps and call their update_function_type method"""

        funcop.update_function_type()


# MARK: Conversion Pass


@dataclass(frozen=True)
class ConvertQecLogicalToQecPhysicalPass(ModulePass):
    """
    Convert QEC logical instructions to QEC physical instructions.
    """

    name = "convert-qecl-to-qecp"

    qec_code: QecCode

    # To specify the number of errors to be injected in the noise subroutine,
    # which is needed for the convert-qecl-noise-to-qecp-noise pass.
    number_errors: int = 1

    def __post_init__(self):
        # This method handles the case where `qec_code` is given as a dictionary rather than a
        # `QecCode` object. This is possible when the pass is registered in the IR and applied via
        # the `transform.apply_registered_pass` op, in which case the QecCode pass option is
        # represented as a dictionary attribute. Converting it from this dictionary attribute back
        # to a QecCode object allows for regular usage of this variable.
        if isinstance(self.qec_code, dict):
            # Because the class is frozen, we cannot assign to self.qec_code directly.
            # We use object.__setattr__ to bypass the frozen restriction.
            new_code = QecCode.from_dict(self.qec_code)
            object.__setattr__(self, "qec_code", new_code)
        elif isinstance(self.qec_code, str):
            new_code = QecCode.get(self.qec_code)
            object.__setattr__(self, "qec_code", new_code)

    # pylint: disable=unused-argument
    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        """Apply the convert-qecl-to-qecp pass."""
        if self.qec_code.k != 1:
            raise NotImplementedError(
                f"The {self.name} pass only supports QEC codes where the number of logical qubits "
                f"per codeblock, k, is 1, but got k = {self.qec_code.k}"
            )

        # n is the number of physical data qubits from the QEC code.
        ConvertQECLNoiseOpToQECPNoisePass(
            n=self.qec_code.n, number_errors=self.number_errors
        ).apply(ctx, op)

        # establish which optional subroutines will be needed for this circuit
        uses_measure = False
        circuit_gate_ops = set()
        used_init_states = set()

        for inner_op in op.walk():
            if isinstance(inner_op, (qecl.SingleQubitLogicalGateOp, qecl.CnotOp)):
                gate_name = inner_op.name.split(".")[1]
                if getattr(inner_op, "adjoint", False):
                    gate_name += "_adj"
                circuit_gate_ops.add(gate_name)
            elif isinstance(inner_op, qecl.FabricateOp):
                used_init_states.add(inner_op.init_state.data)
            elif isinstance(inner_op, qecl.MeasureOp):
                uses_measure = True

        module_block = op.regions[0].blocks.first
        assert module_block is not None, "Module has no block"

        # Insert subroutines that implement the QEC protocols
        encode_subroutine = self.create_encode_subroutine()
        module_block.add_op(encode_subroutine)

        qec_cycle_subroutine = self.create_qec_cycle_subroutine()
        module_block.add_op(qec_cycle_subroutine)

        # Insert measurement subroutines
        measure_subroutine = None
        physical_meas_decode_subroutine = None

        if uses_measure:
            measure_subroutine = self.create_measure_subroutine()
            mres_tensor_type = measure_subroutine.function_type.outputs.data[0]
            assert isinstance(mres_tensor_type, TensorType)
            physical_meas_decode_subroutine = self.create_physical_meas_decode_subroutine(
                mres_tensor_type
            )
            module_block.add_op(measure_subroutine)
            module_block.add_op(physical_meas_decode_subroutine)

        # Insert subroutines for state evolution ops
        fabricate_subroutines = self.create_fabricate_subroutines(used_init_states)
        for subroutine in fabricate_subroutines.values():
            module_block.add_op(subroutine)

        # 1Q gate and 2Q gate subroutines are returned as dicts storing
        # {"gate_name": subroutine_funcop}
        transversal_gate_subroutines = self.create_transversal_1Qgate_subroutines(
            circuit_gate_ops
        ) | self.create_transversal_2Qgate_subroutines(circuit_gate_ops)
        for subroutine in transversal_gate_subroutines.values():
            module_block.add_op(subroutine)

        PatternRewriteWalker(
            GreedyRewritePatternApplier(
                [
                    CodeblockTypeConversion(qec_code=self.qec_code),
                    HyperRegisterTypeConversion(qec_code=self.qec_code),
                    AllocationConversion(),
                    DeallocationConversion(),
                    DeallocCodeBlockConversion(),
                    InsertBlockConversion(),
                    ExtractBlockConversion(),
                    EncodeOpConversion(qec_code=self.qec_code, encode_subroutine=encode_subroutine),
                    FabricateOpConversion(
                        qec_code=self.qec_code, fabricate_subroutines=fabricate_subroutines
                    ),
                    QecCycleOpConversion(
                        qec_code=self.qec_code, qec_cycle_subroutine=qec_cycle_subroutine
                    ),
                    MeasureOpConversion(
                        qec_code=self.qec_code,
                        measure_subroutine=measure_subroutine,
                        physical_meas_decode_subroutine=physical_meas_decode_subroutine,
                    ),
                    TransversalGateConversion(
                        qec_code=self.qec_code,
                        gate_subroutines=transversal_gate_subroutines,
                    ),
                    UpdateFunctionSignatures(),
                ]
            )
        ).rewrite_module(op)

    # MARK: Insert tanner graphs

    def insert_tanner_graph_ops_into_block(
        self, block: Block
    ) -> tuple[OpResult[qecp.TannerGraphType], OpResult[qecp.TannerGraphType]]:
        """Insert Tanner graph operations into the given block.

        The operations are inserted at the beginning of the block.

        Returns the X and Z Tanner graph SSA values from the `qecp.assemble_tanner` ops (we assume
        a CSS code here and therefore have separate X and Z Tanner graphs).
        """
        x_tanner_row_idx_array, x_tanner_col_ptr_array = parity_check_matrix_to_tanner_csc(
            self.qec_code.x_tanner
        )
        x_tanner_row_idx_const_op = arith.ConstantOp(
            builtin.DenseIntOrFPElementsAttr.from_list(
                type=builtin.TensorType(i32, shape=x_tanner_row_idx_array.shape),
                data=x_tanner_row_idx_array.tolist(),
            )
        )
        x_tanner_col_ptr_const_op = arith.ConstantOp(
            builtin.DenseIntOrFPElementsAttr.from_list(
                type=builtin.TensorType(i32, shape=x_tanner_col_ptr_array.shape),
                data=x_tanner_col_ptr_array.tolist(),
            )
        )
        assemble_x_tanner_op = qecp.AssembleTannerGraphOp(
            row_idx=x_tanner_row_idx_const_op,
            col_ptr=x_tanner_col_ptr_const_op,
            tanner_graph_type=qecp.TannerGraphType(
                x_tanner_row_idx_array.shape[0], x_tanner_col_ptr_array.shape[0], i32
            ),
        )

        z_tanner_row_idx_array, z_tanner_col_ptr_array = parity_check_matrix_to_tanner_csc(
            self.qec_code.z_tanner
        )
        z_tanner_row_idx_const_op = arith.ConstantOp(
            builtin.DenseIntOrFPElementsAttr.from_list(
                type=builtin.TensorType(i32, shape=z_tanner_row_idx_array.shape),
                data=z_tanner_row_idx_array.tolist(),
            )
        )
        z_tanner_col_ptr_const_op = arith.ConstantOp(
            builtin.DenseIntOrFPElementsAttr.from_list(
                type=builtin.TensorType(i32, shape=z_tanner_col_ptr_array.shape),
                data=z_tanner_col_ptr_array.tolist(),
            )
        )
        assemble_z_tanner_op = qecp.AssembleTannerGraphOp(
            row_idx=z_tanner_row_idx_const_op,
            col_ptr=z_tanner_col_ptr_const_op,
            tanner_graph_type=qecp.TannerGraphType(
                z_tanner_row_idx_array.shape[0], z_tanner_col_ptr_array.shape[0], i32
            ),
        )

        ops_to_insert = (
            x_tanner_row_idx_const_op,
            x_tanner_col_ptr_const_op,
            assemble_x_tanner_op,
            z_tanner_row_idx_const_op,
            z_tanner_col_ptr_const_op,
            assemble_z_tanner_op,
        )

        if block.first_op is None:
            block.add_ops(ops_to_insert)
        else:
            block.insert_ops_before(ops_to_insert, block.first_op)

        return assemble_x_tanner_op.tanner_graph, assemble_z_tanner_op.tanner_graph

    # MARK: Measure subroutine

    def create_measure_subroutine(self) -> func.FuncOp:
        """Create the subroutine that performs the transversal measurement of a physical codeblock
        in the computational basis.

        The physical measurement operations are applied on the codeblock qubits as defined in the
        logical Pauli Z operation of the QEC code. For instance, if the QEC defines the logical
        Pauli Z operation as "ZIZIZI", codeblock qubits 0, 2, and 3 are measured, and their outcomes
        are returned as a tensor<3xi1>. For logical Pauli Z operations that contain _physical_ Pauli
        gates other than Z, the appropriate diagonalizing gates are applied before measuring (i.e.,
        H for Pauli X measurements and HS† for Pauli Y measurements).

        Note that this method does not insert the subroutine into the module op. Instead it returns
        the built func.FuncOp object that can then be subsequently inserted where desired.
        """
        codeblock_type = qecp.PhysicalCodeblockType(self.qec_code.k, self.qec_code.n)
        block = Block(arg_types=(codeblock_type,))

        # TODO: This should be fairly easy to adapt to other logical Pauli measurements
        pauli_z_gate_ops = self.qec_code.transversal_1q_gates.get("z")

        if pauli_z_gate_ops is None or len(pauli_z_gate_ops) == 0:
            raise CompileError(
                f"Failed to create transversal-measurement subroutine: the QEC code "
                f"'{self.qec_code}' does not specify a logical Pauli Z operation"
            )

        assert len(pauli_z_gate_ops) == self.qec_code.n, (
            f"Invalid definition of logical Pauli Z operation: QEC code '{self.qec_code.name}' "
            f"defines a physical codeblock size of n = {self.qec_code.n}, but the Pauli Z "
            f"operation definition has length {len(pauli_z_gate_ops)}"
        )

        # Get the indices of the gates in the definition of the logical Pauli Z op that are not
        # Identity. This gives the indices in the codeblock to be measured.
        non_identity_idx = [idx for idx, op in enumerate(pauli_z_gate_ops) if op != "I"]

        with ImplicitBuilder(block):
            in_codeblock = cast(BlockArgument[qecp.PhysicalCodeblockType], block.args[0])

            # Extract qubits at indices in codeblock where the op is not Identity
            extract_ops = [qecp.ExtractQubitOp(in_codeblock, i) for i in non_identity_idx]
            qubits = [ext_op.qubit for ext_op in extract_ops]

            # Insert diagonalizing gates
            for i, cb_idx in enumerate(non_identity_idx):
                gate_op = pauli_z_gate_ops[cb_idx]
                match gate_op:
                    case "Z":
                        pass
                    case "X":
                        hadamard_op = qecp.HadamardOp(qubits[i])
                        qubits[i] = hadamard_op.out_qubit
                    case "Y":
                        s_adj_op = qecp.SOp(qubits[i], adjoint=True)
                        hadamard_op = qecp.HadamardOp(s_adj_op)
                        qubits[i] = hadamard_op.out_qubit
                    case _:  # pragma: no cover
                        raise CompileError(
                            f"Gate in logical Pauli Z definition cannot be diagonalized for "
                            f"measurement: '{gate_op}'. Only gates ('X', 'Y', 'Z') are supported"
                        )

            # Measure and re-insert to codeblock
            measure_ops = [qecp.MeasureOp(qubit) for qubit in qubits]
            out_qubits = [op.out_qubit for op in measure_ops]

            codeblock = in_codeblock
            for i, out_qubit in zip(non_identity_idx, out_qubits, strict=True):
                insert_op = qecp.InsertQubitOp(codeblock, i, out_qubit)
                codeblock = insert_op.out_codeblock

            # Pack measurement results into tensor
            mres_values = [op.mres for op in measure_ops]
            mres_tensor_from_elements_op = tensor.FromElementsOp(*mres_values)

            func.ReturnOp(mres_tensor_from_elements_op.result, codeblock)

        measure_subroutine = func.FuncOp(
            name=f"measure_transversal_{self.qec_code.name}",
            function_type=(
                (codeblock_type,),
                (
                    mres_tensor_from_elements_op.result.type,
                    codeblock_type,
                ),
            ),
            region=Region(block),
            visibility="private",  # so that the `-symbol-dce` pass can remove if unused
        )

        return measure_subroutine

    # MARK: Meas_decode subroutine

    def create_physical_meas_decode_subroutine(self, in_tensor_type: TensorType) -> func.FuncOp:
        """Create the subroutine that performs the physical-measurement decoding of a transversal
        measurement in the computational basis, and returns the corresponding k logical measurement
        outcomes.

        The logical measurement outcome is determined by a parity check of the physical measurements
        corresponding to the indices of the PauliZ operation - i.e. for a code where a transversal Z
        gate is applied on indices [1, 2, 4], a logical Z measurement is determined by a parity
        check of physical measurements at indices [1, 2, 4] of the codeblock. Since the transversal-
        measurement subroutine only returns the measurement results of the non-identity elements of
        the logical Pauli Z gate, this decoding subroutine simply computes the XOR of all elements
        in the input tensor of bits.

        Note that this method does not insert the subroutine into the module op. Instead it returns
        the built func.FuncOp object that can then be subsequently inserted where desired.
        """
        out_tensor_type = TensorType(i1, shape=(self.qec_code.k,))
        block = Block(arg_types=(in_tensor_type,))

        # TODO: When we support codes with k > 1, we will need to update how we compute the
        # multiple logical measurement results and how we pack them into the output tensor

        with ImplicitBuilder(block):
            in_phys_meas_tensor = cast(BlockArgument[TensorType[I1]], block.args[0])

            # Build a linalg.reduce op to XOR all elements in the input tensor
            # of measurement results

            # First create the destination tensor to hold the scalar result
            c0 = arith.ConstantOp.from_int_and_width(0, i1)
            empty_tensor_op = tensor.EmptyOp([], TensorType(i1, shape=()))
            init_tensor = linalg.FillOp((c0.result,), (empty_tensor_op.tensor,))

            # Then build the linalg.reduce op
            reduce_block = Block(arg_types=(i1, i1))

            with ImplicitBuilder(reduce_block):
                in_arg = cast(BlockArgument[I1], reduce_block.args[0])
                out_arg = cast(BlockArgument[I1], reduce_block.args[1])

                xor_op = arith.XOrIOp(in_arg, out_arg)
                linalg.YieldOp(xor_op.result)

            reduce_op = linalg.ReduceOp(
                input=in_phys_meas_tensor,
                init=init_tensor.results[0],
                dimensions=DenseArrayBase.from_list(i64, [0]),
                region=Region(reduce_block),
            )

            expand_op = tensor.ExpandShapeOp(
                reduce_op.result[0],
                dynamic_output_shape=[],
                reassociation=ArrayAttr([]),
                static_output_shape=DenseArrayBase.from_list(i64, [1]),
                result_type=out_tensor_type,
            )

            func.ReturnOp(expand_op.result)

        physical_meas_decode_subroutine = func.FuncOp(
            name=f"decode_physical_measurements_{self.qec_code.name}",
            function_type=(
                (in_tensor_type,),
                (out_tensor_type,),
            ),
            region=Region(block),
            visibility="private",  # so that the `-symbol-dce` pass can remove if unused
        )

        return physical_meas_decode_subroutine

    # MARK: Encode subroutine

    @staticmethod
    def _mres_to_index(mres):
        """Zero-extend an i1 measurement result to i64, then cast to index."""
        ext_i64 = arith.ExtUIOp(mres, IntegerType(64)).result
        return arith.IndexCastOp(ext_i64, target_type=IndexType()).result

    def _apply_encoding_correction_steane(
        self, measure_ops, encoded_codeblock
    ) -> OpResult[qecp.PhysicalCodeblockType]:
        """Apply syndrome-based Pauli-Z correction for Steane code (0-indexed qubits 0..6)."""
        m0_idx = self._mres_to_index(measure_ops[0].mres)
        m1_idx = self._mres_to_index(measure_ops[1].mres)
        m2_idx = self._mres_to_index(measure_ops[2].mres)

        c2 = arith.ConstantOp.from_int_and_width(2, IndexType()).result
        c4 = arith.ConstantOp.from_int_and_width(4, IndexType()).result

        # s = 4*m0 + 2*m1 + m2
        syndrome = arith.AddiOp(
            arith.AddiOp(
                arith.MuliOp(c4, m0_idx).result,
                arith.MuliOp(c2, m1_idx).result,
            ).result,
            m2_idx,
        ).result

        lut = [-1, 6, 4, 5, 0, 3, 1, 2]
        lut_op = arith.ConstantOp(
            builtin.DenseIntOrFPElementsAttr.from_list(
                type=TensorType(IndexType(), shape=(len(lut),)), data=lut
            )
        )

        corr_idx = tensor.ExtractOp(
            lut_op.result, [syndrome], result_type=IndexType()
        ).result
        
        minus_one_idx = arith.ConstantOp.from_int_and_width(-1, IndexType()).result
        do_corr = arith.CmpiOp(corr_idx, minus_one_idx, "ne").result

        codeblock_type = encoded_codeblock.type

        true_block = Block()
        with ImplicitBuilder(true_block):
            q = qecp.ExtractQubitOp(codeblock=encoded_codeblock, idx=corr_idx).qubit
            q_z = qecp.PauliZOp(in_qubit=q).out_qubit
            cb_corr = qecp.InsertQubitOp(
                in_codeblock=encoded_codeblock,
                idx=corr_idx,
                qubit=q_z,
            ).out_codeblock
            scf.YieldOp(cb_corr)

        false_block = Block()
        with ImplicitBuilder(false_block):
            scf.YieldOp(encoded_codeblock)
            
        return scf.IfOp(
            do_corr,
            [codeblock_type],
            Region(true_block),
            Region(false_block),
        ).results[0]

    def create_encode_subroutine(self) -> func.FuncOp:
        codeblock_type = qecp.PhysicalCodeblockType(self.qec_code.k, self.qec_code.n)
        input_types = (codeblock_type,)
        output_types = (codeblock_type,)

        block = Block(arg_types=input_types)

        with ImplicitBuilder(block):
            (codeblock,) = block.args

            # allocate auxiliary qubits

            aux_allocate_ops = (qecp.AllocAuxQubitOp() for _ in self.qec_code.x_tanner)
            aux_qubits = [op.results[0] for op in aux_allocate_ops]
            # apply X-check gate+measurement pattern
            measure_ops, encoded_codeblock = self.check_pattern(
                aux_qubits, codeblock, check_type=CheckType.X
            )
            # deallocate the auxiliary qubits
            for meas_op in measure_ops:
                qecp.DeallocAuxQubitOp(meas_op.results[1])

            # apply correction for steane code
            if self.qec_code.name.lower() == "steane":
                result_codeblock = self._apply_encoding_correction_steane(
                    measure_ops, encoded_codeblock
                )
            else:
                warnings.warn(
                    f"The encoding protocol for code '{self.qec_code.name}' is not fully implemented",
                    UserWarning,
                )
                result_codeblock = encoded_codeblock

            func.ReturnOp(result_codeblock)

        return func.FuncOp(
            name=f"encode_zero_{self.qec_code.name}",
            function_type=(input_types, output_types),
            visibility="private",
            region=Region([block]),
        )

    # MARK: Fabricate subroutines

    def create_fabricate_subroutines(self, used_init_states: set[str]) -> dict[str, func.FuncOp]:
        """Create a subroutine that allocates a codeblock and encodes it in the magic state for
        the QEC code (based on the tanner graph), and returns the encoded codeblock. This is a
        non-fault tolerant encoding intended for use on a simulator, and not a distillation process
        for generating a magic state from many noisy copies.

        Args:
            used_init_states (set[str]): the init_states used in the circuit being compiled.
                The function will create only the subroutines relevant to the current circuit. If
                an empty set is given, the function returns an empty dictionary.

        The encoding process follows the third option for magic state encoding described in
        https://arxiv.org/pdf/1303.4291 (Sec. II), with the modification that when using it to
        apply a T-gate, the correction is SX as described in Nielsen & Chuang, (Section 10.6.2),
        rather than a single NOT gate. This produces the correct result for circuit simulations.

        The encoding method involves putting the initial QEC physical qubit in the desired state
        via application of a Hadamard and physical T gate, and then using the gate encoding for the
        zero state to create the desired state for the codeblock. Note that we do not use the
        syndrome-measurement based encoding that we use for `encode [zero]`; the unitary
        encoder maps an arbitrary input |psi> -> |psi_L>, whereas the stabilizer-measurement
        encoding procedure only projects the input state onto the codespace.

        Note that this method does not insert the subroutine into the module op. Instead it
        returns the built func.FuncOp object that can then be subsequently inserted where desired.
        """
        if not used_init_states:
            return {}

        unitary_encoding_info = self.qec_code.unitary_encoding

        required_keys = {"state_prep_index", "ops"}
        if not required_keys.issubset(unitary_encoding_info):  # pragma: no cover
            raise CompileError(
                f"QEC code '{self.qec_code.name}' does not define a unitary encoding "
                f"(missing {required_keys - set(unitary_encoding_info)}); cannot lower "
                f"qecl.fabricate [magic] for this code."
            )

        subroutines = {}

        for init_state in used_init_states:

            assert init_state in {
                "magic",
                "magic_conj",
            }, "Only initial states 'magic' and 'magic_conj' are implemented for qecl.fabricate"

            codeblock_type = qecp.PhysicalCodeblockType(self.qec_code.k, self.qec_code.n)
            input_types = ()
            output_types = (codeblock_type,)

            block = Block(arg_types=input_types)

            with ImplicitBuilder(block):
                codeblock = qecp.AllocCodeblockOp(
                    codeblock_type=qecp.PhysicalCodeblockType(self.qec_code.k, self.qec_code.n)
                )

                # extract qubits
                extract_ops = [qecp.ExtractQubitOp(codeblock, i) for i in range(self.qec_code.n)]
                magic_state_qubits = {i: ext_op.results[0] for i, ext_op in enumerate(extract_ops)}

                # apply H and T to the state prep input qubit
                state_prep_index = unitary_encoding_info["state_prep_index"]
                next_op = qecp.HadamardOp(magic_state_qubits[state_prep_index])
                if init_state == "magic":
                    next_op = qecp.TOp(next_op.results[0])
                elif init_state == "magic_conj":
                    next_op = qecp.TOp(next_op.results[0], adjoint=True)
                magic_state_qubits[state_prep_index] = next_op.results[0]

                # Perform unitary encoding circuit for the code
                for op, wire_idxs in unitary_encoding_info["ops"]:
                    op_out = qecp_gate_op_from_string(op)(
                        *[magic_state_qubits[idx] for idx in wire_idxs]
                    )
                    for i, idx in enumerate(wire_idxs):
                        magic_state_qubits[idx] = op_out.results[i]

                # insert data qubits back into the codeblock
                encoded_codeblock = codeblock
                for i in range(self.qec_code.n):
                    insert_op = qecp.InsertQubitOp(encoded_codeblock, i, magic_state_qubits[i])
                    encoded_codeblock = insert_op.results[0]

                # return the encoded codeblock
                func.ReturnOp(encoded_codeblock)

            funcOp = func.FuncOp(
                name=f"fabricate_{init_state}_{self.qec_code.name}",
                function_type=(input_types, output_types),
                visibility="private",
                region=Region([block]),
            )

            subroutines[init_state] = funcOp

        return subroutines

    # MARK: 1Q gate subroutines

    def create_transversal_1Qgate_subroutines(
        self, circuit_gate_ops: set[str]
    ) -> dict[str, func.FuncOp]:
        """Create the subroutines that performs transversal 1-qubit gates on a physical codeblock.

        Args:
            circuit_gate_ops (set[str]): the gate ops found in the circuit being compiled.
                The function will create only the subroutines relevant to the current circuit.

        The subroutines are built based on the gate and codeblock indices defined in the specified
        ``QecCode``. For example, a code that specifies ``{"x": ("I", "I", "X", "X", "I")}`` as a
        transversal gate will lower ``qecl.x`` to ``qecp.x`` at indices 2 and 3. The `qecp.identity`
        operator is applied at all other indices in the codeblock.

        Note that this method does not insert the subroutine into the module op. Instead it returns
        a dict containing func.FuncOp objects that can then be subsequently inserted where desired.
        """
        subroutines = {}
        single_qubit_gates = self.qec_code.transversal_1q_gates
        if "identity" not in single_qubit_gates:
            # for identity, no need to add any non-Identity gates
            single_qubit_gates["identity"] = ("I",) * self.qec_code.n

        codeblock_type = qecp.PhysicalCodeblockType(self.qec_code.k, self.qec_code.n)
        input_types = (codeblock_type,)
        output_types = (codeblock_type,)

        for gate_name, gate_ops in single_qubit_gates.items():

            if gate_name not in circuit_gate_ops:
                # skip this one if it's not included in the circuit ops
                continue

            assert len(gate_ops) == self.qec_code.n, (
                f"Invalid definition of transversal gate '{gate_name}': QEC code "
                f"'{self.qec_code.name}' defines a physical codeblock size of "
                f"n = {self.qec_code.n}, but gate definition has length {len(gate_ops)}"
            )

            block = Block(arg_types=input_types)

            with ImplicitBuilder(block):
                (in_codeblock,) = block.args

                # extract qubits
                extract_ops = [qecp.ExtractQubitOp(in_codeblock, i) for i in range(self.qec_code.n)]
                qubits = [ext_op.results[0] for ext_op in extract_ops]

                transversal_gate = [
                    qecp_gate_op_from_string(gate_op)(qb)
                    for gate_op, qb in zip(gate_ops, qubits, strict=True)
                ]

                qubits_out = [op.results[0] for op in transversal_gate]

                codeblock = in_codeblock
                for i in range(self.qec_code.n):
                    insert_op = qecp.InsertQubitOp(codeblock, i, qubits_out[i])
                    codeblock = insert_op.results[0]

                # return the encoded codeblock
                func.ReturnOp(codeblock)

            funcOp = func.FuncOp(
                name=f"{gate_name}_{self.qec_code.name}",
                function_type=(input_types, output_types),
                visibility="private",
                region=Region([block]),
            )

            subroutines[gate_name] = funcOp

        return subroutines

    # MARK: 2Q gate subroutines

    def create_transversal_2Qgate_subroutines(
        self, circuit_gate_ops: set[str]
    ) -> dict[str, func.FuncOp]:
        """Create the subroutines that perform transversal 2-qubit gates on a physical codeblock.

        Args:
            circuit_gate_ops (set[str]): the gate ops found in the circuit being compiled.
                The function will create only the subroutines relevant to the current circuit.

        This implementation assumes the gate is applied transversally between all corresponding
        qubit pairs in the two codeblocks.

        Note that this method does not insert the subroutine into the module op. Instead it returns
        a dict containing func.FuncOp objects that can then be subsequently inserted where desired.
        """
        subroutines = {}

        codeblock_type = qecp.PhysicalCodeblockType(self.qec_code.k, self.qec_code.n)
        input_types = (codeblock_type, codeblock_type)
        output_types = (codeblock_type, codeblock_type)

        for gate_name, gate_op in self.qec_code.transversal_2q_gates.items():

            if gate_name not in circuit_gate_ops:
                # skip this one if it's not included in the circuit ops
                continue

            block = Block(arg_types=input_types)

            with ImplicitBuilder(block):
                ctrl_codeblock_in, trgt_codeblock_in = block.args

                # extract all the qubits in both ctrl and target blocks
                ctrl_extract_ops = [
                    qecp.ExtractQubitOp(ctrl_codeblock_in, i) for i in range(self.qec_code.n)
                ]
                trgt_extract_ops = [
                    qecp.ExtractQubitOp(trgt_codeblock_in, i) for i in range(self.qec_code.n)
                ]
                ctrl_qubits = [ext_op.results[0] for ext_op in ctrl_extract_ops]
                trgt_qubits = [ext_op.results[0] for ext_op in trgt_extract_ops]

                # apply the gate to each pair of qubits
                transversal_gate = [
                    qecp_gate_op_from_string(gate_op)(ctrl_qb, trgt_qb)
                    for ctrl_qb, trgt_qb in zip(ctrl_qubits, trgt_qubits)
                ]

                ctrl_qbs_out = [op.results[0] for op in transversal_gate]
                trgt_qbs_out = [op.results[1] for op in transversal_gate]

                # insert the qubits in their respective blocks
                ctrl_cb = ctrl_codeblock_in
                for i in range(self.qec_code.n):
                    ctrl_insert = qecp.InsertQubitOp(ctrl_cb, i, ctrl_qbs_out[i])
                    ctrl_cb = ctrl_insert.results[0]

                trgt_cb = trgt_codeblock_in
                for i in range(self.qec_code.n):
                    trgt_insert = qecp.InsertQubitOp(trgt_cb, i, trgt_qbs_out[i])
                    trgt_cb = trgt_insert.results[0]

                # return the codeblocks
                func.ReturnOp(ctrl_cb, trgt_cb)

            funcOp = func.FuncOp(
                name=f"{gate_name}_{self.qec_code.name}",
                function_type=(input_types, output_types),
                visibility="private",
                region=Region([block]),
            )

            subroutines[gate_name] = funcOp

        return subroutines

    # MARK: Check pattern

    def check_pattern(
        self,
        in_aux_qbs: Iterable[qecp.QecPhysicalQubitSSAValue],
        in_codeblock: qecp.PhysicalCodeBlockSSAValue,
        check_type: CheckType,
    ) -> tuple[list[qecp.MeasureOp], qecp.PhysicalCodeBlockSSAValue]:
        """Contains the ops to perform a QEC check on the provided auxiliary qubits and codeblock.
        Intended to be called inside `builder.ImplicitBuilder` to add these operations to a block.

        This implementation uses the convention where all two-qubit gates are CNOTs - for example,
        see Figure 5a. and Figure 5d. in arXiv: 2304.08678

        This pattern includes measurement of the auxiliary qubits, and returns the MeasureOps, as
        well as the codeblock after the check pattern has been applied. It is not responsible for
        aux qubit allocation, aux qubit deallocation, or handling of measurement outputs (for
        example sending them to a decoder).

        Args:
            aux_qbs_in (Iterable[qecp.QecPhysicalQubitSSAValue]): The auxiliary qubits to be used
                in the check
            codeblock (qecp.PhysicalCodeBlockSSAValue): The codeblock of data-qubits to be used
                in the check
            check_type (CheckType): Which check pattern will be performed.

        Returns:
            Iterable[qecp.MeasureOp]: a list of the ops measuring the auxiliary qubits
            qecp.PhysicalCodeblockType: the codeblock after the check pattern has been applied
        """

        aux_qubits = in_aux_qbs
        tanner_graph, cnot_fn = self._get_cnot_and_tanner_graph(check_type)

        if check_type == CheckType.X:
            # auxiliary qubits are prepared in the |+> state
            hadamard_ops = [qecp.HadamardOp(qb) for qb in aux_qubits]
            aux_qubits = [h_op.results[0] for h_op in hadamard_ops]

        # extract data qubits
        extract_ops = [qecp.ExtractQubitOp(in_codeblock, i) for i in range(self.qec_code.n)]
        data_qubits = [ext_op.results[0] for ext_op in extract_ops]

        # apply CNOTs between data and auxiliary qubits based on tanner graph
        aux_qbs_out = []
        for aux_qb, row in zip(aux_qubits, tanner_graph):
            data_qbs_out = []
            for data_qb, val in zip(data_qubits, row, strict=True):
                if val:
                    aux_qb, data_qb = cnot_fn(aux_qb, data_qb)
                data_qbs_out.append(data_qb)
            data_qubits = data_qbs_out
            aux_qbs_out.append(aux_qb)

        # insert data qubits back into the codeblock
        codeblock = in_codeblock
        for i in range(self.qec_code.n):
            insert_op = qecp.InsertQubitOp(codeblock, i, data_qbs_out[i])
            codeblock = insert_op.results[0]

        if check_type == "X":
            # re-set auxiliary qubits
            hadamard_ops = [qecp.HadamardOp(aux) for aux in aux_qbs_out]
            aux_qbs_out = [h_op.results[0] for h_op in hadamard_ops]

        # measure auxiliary qubits
        measure_ops = [qecp.MeasureOp(qb) for qb in aux_qbs_out]

        return measure_ops, codeblock

    def _get_cnot_and_tanner_graph(self, check_type: CheckType) -> tuple[np.ndarray, Callable]:
        """Get the appropriate tanner graph and the function for applying CNOTs in an
        QEC check based on the check type."""

        if check_type == CheckType.X:
            # we use CNOT(aux, data) and X-tanner graph
            tanner_graph = self.qec_code.x_tanner

            def cnot_fn(aux_qb, data_qb):
                cnot_op = qecp.CnotOp(aux_qb, data_qb)
                aux_qb, data_qb = cnot_op.results
                return aux_qb, data_qb

        elif check_type == CheckType.Z:
            # we use CNOT(data, aux) and Z-tanner graph
            tanner_graph = self.qec_code.z_tanner

            def cnot_fn(aux_qb, data_qb):
                cnot_op = qecp.CnotOp(data_qb, aux_qb)
                data_qb, aux_qb = cnot_op.results
                return aux_qb, data_qb

        else:
            raise CompileError(
                f"Only CSS codes are supported, check_type must be X or Z but received {check_type}"
            )

        return tanner_graph, cnot_fn

    # MARK: QEC cycle subroutine

    def create_qec_cycle_subroutine(self) -> func.FuncOp:
        """Create a subroutine that performs a cycle of QEC on an input physical codeblock.

        The generated subroutine assumes a CSS QEC code and performs separate X and Z corrections,
        as defined by this pass's X and Z Tanner graph data for the code. Recall that X-Tanner
        graphs define the X stabilizer components of the code, which are used to identify Z
        errors, and conversely Z-Tanner graphs define the Z stabilizer components of the code, which
        are used to identify X errors.

        For each of the X and Z components of the QEC protocol, the subroutine allocates auxiliary
        qubits for error-syndrome measurement (ESM) based on the number of rows in the respective
        Tanner graph. After obtaining the ESM, it deallocates the auxiliary qubits and feeds the ESM
        into a call to the ESM decoder, which returns the indices in the physical codeblock where
        the detected error(s) occurred. It then iterates over these codeblock indices, applies the
        respective correction, and finally returns the updated physical codeblock SSA value.

        Tanner graph SSA values are produced by ``qecp.assemble_tanner`` at the start of this
        function's entry block so the subroutine body remains isolated from the enclosing module
        (MLIR functions are isolated from above).

        Note that this method does not insert the subroutine into the module op. Instead it returns
        the built func.FuncOp object that can then be subsequently inserted where desired.
        """

        codeblock_type = qecp.PhysicalCodeblockType(self.qec_code.k, self.qec_code.n)
        input_types = (codeblock_type,)
        output_types = (codeblock_type,)

        block = Block(arg_types=input_types)
        tanner_x, tanner_z = self.insert_tanner_graph_ops_into_block(block)

        with ImplicitBuilder(block):
            in_codeblock = cast(BlockArgument[qecp.PhysicalCodeblockType], block.args[0])

            # Apply X checks pattern for Z corrections
            x_out_codeblock = self._qec_cycle_css_pattern(in_codeblock, CheckType.X, tanner_x)

            # Apply Z checks pattern for X corrections
            z_out_codeblock = self._qec_cycle_css_pattern(x_out_codeblock, CheckType.Z, tanner_z)

            # Return the corrected codeblock
            func.ReturnOp(z_out_codeblock)

        funcOp = func.FuncOp(
            name=f"qec_cycle_{self.qec_code.name}",
            function_type=(input_types, output_types),
            visibility="private",
            region=Region([block]),
        )

        return funcOp

    def _qec_cycle_css_pattern(
        self,
        in_codeblock: qecp.PhysicalCodeBlockSSAValue,
        check_type: CheckType,
        tanner_graph: qecp.TannerGraphSSAValue,
    ) -> OpResult[qecp.PhysicalCodeblockType]:
        """Build the operations that perform a single X or Z component of a CSS QEC cycle on the
        given `in_codeblock`.

        This method is intended to be a helper function to `create_qec_cycle_subroutine()` and to be
        called inside a `builder.ImplicitBuilder` context to automatically add these operations to a
        block.
        """
        # Allocate auxiliary qubits for ESM checks
        match check_type:
            case CheckType.X:
                aux_allocate_ops = (qecp.AllocAuxQubitOp() for row in self.qec_code.x_tanner)
            case CheckType.Z:
                aux_allocate_ops = (qecp.AllocAuxQubitOp() for row in self.qec_code.z_tanner)
            case _:  # pragma: no cover
                assert False, f"Unknown CheckType: '{check_type}'"

        aux_qubits = [
            cast(OpResult[qecp.QecPhysicalQubitType], op.results[0]) for op in aux_allocate_ops
        ]

        # Apply gate+measurement pattern for the check
        measure_ops, post_check_codeblock = self.check_pattern(
            aux_qubits, in_codeblock, check_type=check_type
        )

        # Checks are done; deallocate the auxiliary qubits
        for x_meas_op in measure_ops:
            qecp.DeallocAuxQubitOp(x_meas_op.out_qubit)

        # Pack measurement results into a tensor for decoding
        pack_mres_tensor_op = tensor.FromElementsOp.build(
            operands=([meas_op.mres for meas_op in measure_ops],),
            result_types=(TensorType(i1, shape=(len(measure_ops),)),),
        )

        # Decode ESM syndrome
        num_correctable_errors = self.qec_code.correctable_errors
        decode_esm_op = qecp.DecodeEsmCssOp(
            tanner_graph=tanner_graph,
            esm=pack_mres_tensor_op.result,
            err_idx_type=TensorType(IndexType(), shape=(num_correctable_errors,)),
        )
        decode_esm_op.properties["check_type"] = StringAttr(check_type.value.lower())

        # Apply correction(s)
        err_indices = cast(OpResult[TensorType[IndexType]], decode_esm_op.err_idx)

        assert err_indices.type == (
            expected_type := TensorType(IndexType(), shape=(num_correctable_errors,))
        ), (
            f"Expected result of op '{decode_esm_op}' to have type '{expected_type}', "
            f"but got '{err_indices.type}'"
        )

        # Build a for loop that iterates over each error index
        lb_op = arith.ConstantOp.from_int_and_width(0, IndexType())
        ub_op = arith.ConstantOp.from_int_and_width(num_correctable_errors, IndexType())
        step_op = arith.ConstantOp.from_int_and_width(1, IndexType())

        for_body = Block(
            [],
            arg_types=(builtin.IndexType(), post_check_codeblock.type),
        )

        for_each_err_idx_op = scf.ForOp(
            lb=lb_op,
            ub=ub_op,
            step=step_op,
            iter_args=(post_check_codeblock,),
            body=for_body,
        )

        with ImplicitBuilder(for_each_err_idx_op.body):
            indvar = cast(BlockArgument[IndexType], for_each_err_idx_op.body.block.args[0])
            codeblock = cast(
                BlockArgument[qecp.PhysicalCodeblockType],
                for_each_err_idx_op.body.block.args[1],
            )

            extract_err_idx_op = tensor.ExtractOp(
                err_indices, indices=indvar, result_type=IndexType()
            )
            err_idx = cast(OpResult[IndexType], extract_err_idx_op.result)

            # Now we have the error index for this iteration in the for loop. Next we check if its
            # value indicates that an error was detected (idx != -1), or if no error was detected
            # (idx == -1).
            cast_index_op = arith.IndexCastOp(err_idx, target_type=i64)
            minus_1_const_op = arith.ConstantOp.from_int_and_width(-1, 64)
            apply_corr_cond_op = arith.CmpiOp(cast_index_op.result, minus_1_const_op.result, "ne")

            if_apply_corr_op = scf.IfOp(
                apply_corr_cond_op.result,
                return_types=(codeblock.type,),
                true_region=Region(Block()),
                false_region=Region(Block()),
            )

            with ImplicitBuilder(if_apply_corr_op.true_region):
                # This branch is for the case where a correctable error was detected
                extract_err_qubit_op = qecp.ExtractQubitOp(codeblock=codeblock, idx=err_idx)
                err_qubit = extract_err_qubit_op.qubit

                match check_type:
                    case CheckType.X:
                        corr_qubit_op = qecp.PauliZOp(in_qubit=err_qubit)
                    case CheckType.Z:
                        corr_qubit_op = qecp.PauliXOp(in_qubit=err_qubit)
                    case _:  # pragma: no cover
                        assert False, f"Unknown CheckType: '{check_type}'"

                insert_err_qubit_op = qecp.InsertQubitOp(
                    in_codeblock=codeblock, idx=err_idx, qubit=corr_qubit_op.out_qubit
                )

                scf.YieldOp(insert_err_qubit_op.out_codeblock)

            with ImplicitBuilder(if_apply_corr_op.false_region):
                # This branch is for the case where no correctable error was detected
                scf.YieldOp(codeblock)

            out_codeblock = cast(OpResult[qecp.PhysicalCodeblockType], if_apply_corr_op.results[0])

            scf.YieldOp(out_codeblock)

        return for_each_err_idx_op.results[0]


convert_qecl_to_qecp_pass = compiler_transform(ConvertQecLogicalToQecPhysicalPass)
