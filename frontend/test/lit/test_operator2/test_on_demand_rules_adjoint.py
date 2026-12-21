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

"""Test the compiler's on-demand decomposition-rule entry point for adjoint rules."""

# RUN: %PYTHON %s | FileCheck %s

# pylint: disable = line-too-long,unused-argument,missing-function-docstring

import pennylane2 as qp
from operator2_dummy_gates import NoParams, SingleParam
from pennylane2.typing import Float, Wire

from catalyst.decomposition.on_demand_rules import (
    compile_on_demand_decomposition_rules,
)


def _base_rule():
    def base_resource_fn(reg):
        return {SingleParam(x=Float, reg=Wire[2]): 1}

    @qp.register_resources(base_resource_fn)
    def base_rule(reg):
        SingleParam(x=0.1, reg=reg[0:2])

    return base_rule


def _adj_rule():
    """A rule for ``Adjoint(NoParams)``."""

    def adj_resource_fn(base):
        return {SingleParam(x=Float, reg=Wire[2]): 2}

    @qp.register_resources(adj_resource_fn)
    def adj_rule(base):
        SingleParam(x=0.2, reg=base.wires[0:2])
        SingleParam(x=0.3, reg=base.wires[0:2])

    return adj_rule


def test_on_demand_adjoint_id_routes_to_adjoint_rules():
    """Requesting an adjoint operator yields an adjoint-only reachable closure."""
    with qp.decomposition.local_decomps():
        qp.add_decomps(NoParams, _base_rule())
        qp.add_decomps("Adjoint(NoParams)", _adj_rule())

        out = compile_on_demand_decomposition_rules(
            [
                {
                    "op_name": "NoParams",
                    "dynamic_shape": {},
                    "wire_lens": {"reg": 2},
                    "static_data": {},
                    "is_custom_op": False,
                    "adjoint": True,
                }
            ],
        )

        print(out)

    # CHECK: module {
    # CHECK-DAG: func.func private @__builtin_adj_rule{{(_[0-9]+)?}}{{.*}}"SingleParam"{{.*}}target_gate = #quantum.op_specialization<"NoParams", wires = [reg: 2], adjoint>
    # CHECK-DAG: func.func private @__builtin_base_rule{{(_[0-9]+)?}}{{.*}}"SingleParam"{{.*}}, adjoint>{{.*}}target_gate = #quantum.op_specialization<"NoParams", wires = [reg: 2], adjoint>
    # CHECK: qref.adjoint


test_on_demand_adjoint_id_routes_to_adjoint_rules()
