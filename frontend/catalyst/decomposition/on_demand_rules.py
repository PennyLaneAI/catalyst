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

"""Coordinate on-demand rule discovery and compilation for the compiler callback."""

import warnings

from pennylane2.core.operator import get_op_class_by_name

from catalyst.decomposition.capture_session import (
    DecompositionScope,
    OpDecompRequest,
    RuleIdentity,
)
from catalyst.decomposition.modifier_state import ModifierState
from catalyst.decomposition.op_specialization import OpSpecialization
from catalyst.decomposition.rule_lowering_warning import RuleLoweringWarning


def _modifiers(fields: dict) -> ModifierState:
    """Return the modifiers the compiler describes, by default those of an unmodified operator."""
    return ModifierState(
        adjoint=fields.get("adjoint", False),
        control_count=fields.get("num_ctrls", 0),
        num_work_wires=fields.get("num_work_wires", 0),
        work_wire_type=fields.get("work_wire_type", "borrowed"),
    )


def _specialization(fields: dict) -> OpSpecialization:
    """Rebuild a specialization the compiler describes field by field."""
    return OpSpecialization(
        fields["name"],
        tuple((param, tuple(types)) for param, types in fields["params"].items()),
        tuple(sorted(fields["wires"].items())),
        fields["static"],
        fields["uid"],
        _modifiers(fields),
    )


def _rule_identities(rules: list[dict]) -> frozenset[RuleIdentity]:
    """Return the identities of the rules the compiler already has.

    The compiler shares the description of a specialization across the rules it recurs in, so
    each description is serialized once.
    """
    serialized = {}

    def serialize(fields: dict) -> str:
        if id(fields) not in serialized:
            serialized[id(fields)] = _specialization(fields).serialize()
        return serialized[id(fields)]

    return frozenset(
        RuleIdentity(
            serialize(rule["target_gate"]),
            rule["frontend_name"],
            tuple(
                sorted({serialize(fields): count for fields, count in rule["resources"]}.items())
            ),
        )
        for rule in rules
    )


def compile_on_demand_decomposition_rules(
    requests: list[dict], available_rules: list[dict] | None = None
) -> str:
    """Return one MLIR module with the combined reachable closure of the requested operators.

    Resolve each class through PennyLane's OperatorRegistry and seed one DecompositionScope.
    Shared discovery and tracing deduplicate dependencies and combine modifier states for the
    same base identity.

    Args:
        requests (list[dict]): Each request describes the base operator with ``op_name``,
            ``dynamic_shape``, ``wire_lens`` and ``static_data``, with parameters in operand
            order, and an optional ``uid``. Optional ``is_custom_op`` defaults to False and
            ``extra_data`` to an empty dict. The optional modifiers ``adjoint``, ``num_ctrls``,
            ``num_work_wires`` and ``work_wire_type`` default to an unmodified operator.
        available_rules (list[dict]): Rules the compiler already has, each with its
            ``target_gate``, ``frontend_name`` and ``resources``, a list of (specialization, count)
            pairs. A specialization is described by its ``name``, ``params`` in operand order,
            ``wires``, ``static`` data as MLIR prints it, ``uid`` and modifiers. These rules are
            not retraced; discovery still follows their dependencies. Defaults to no available
            rules.

    Returns:
        str: a module holding the combined reachable rule closure
    """
    scope = DecompositionScope()
    for data in requests:
        op_name = data["op_name"]
        try:
            op_cls = get_op_class_by_name(op_name)
        except KeyError:
            # A standalone compiler may not have classes defined in the calling process.
            warnings.warn(
                f"Cannot load decomposition rules for {op_name}: no Operator2 class with this name "
                "is registered in the compiler's Python process.",
                category=RuleLoweringWarning,
            )
            continue

        modifiers = _modifiers(data)
        scope.record_root(
            OpDecompRequest(
                base=OpSpecialization.build(
                    op_name,
                    data["dynamic_shape"],
                    data["wire_lens"],
                    data["static_data"],
                    uid=data.get("uid"),
                ),
                op_name=op_name,
                op_cls=op_cls,
                dynamic_shape=data["dynamic_shape"],
                wire_lens=data["wire_lens"],
                static_data=data["static_data"],
                extra_data=data.get("extra_data") or {},
                is_custom_op=data.get("is_custom_op", False),
                modifier_state=modifiers,
            )
        )

    if not scope.roots:
        return "module {}"

    # Defer the interpreter import until the compiler invokes this callback.
    from catalyst.decomposition.rule_compilation import (  # pylint: disable=import-outside-toplevel
        _capture_rule_module,
    )

    identities = _rule_identities(available_rules or [])
    return str(_capture_rule_module(scope, precompiled_rule_identities=identities))
