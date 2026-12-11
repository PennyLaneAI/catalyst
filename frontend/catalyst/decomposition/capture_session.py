# Copyright 2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Managed state for the decomposition rule discovery and capture mechanism."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

import pennylane2 as qp
from jax.extend.core import ClosedJaxpr
from pennylane2.core.operator import abstractify

from catalyst.decomposition.graph_op_id import GraphOpID
from catalyst.decomposition.modifier_state import ModifierState
from catalyst.decomposition.type_utils import SerializedGraphOpID

Operator = getattr(qp.core, "Operator2", None) or qp.core.Operator

ResourceEntry = tuple[SerializedGraphOpID, int]


@dataclass(frozen=True)
class RuleIdentity:
    """Dataclass with information needed to distinguish unique decomposition rules.

    Attributes:
        target_gate: The GraphOpID of the gate this decomposition rule applies to
        frontend_name: the name used to identify this decomposition rule in the frontend
        resources: sorted pairs of GraphOpIDs and integer resource counts for the rule.
    """

    target_gate: SerializedGraphOpID
    frontend_name: str
    resources: tuple[ResourceEntry, ...]

    def __post_init__(self) -> None:
        """Require canonical resource ordering for cache lookup and deduplication."""
        assert self.resources == tuple(
            sorted(self.resources)
        ), "RuleIdentity resources must be sorted for correctness."


@dataclass(frozen=True)
class OpDecompRequest:
    """Dataclass with information needed to discover decomposition rules for one operator (variant).

    Attributes:
        base_id: Canonical GraphOpID of the unmodified base operator. Used as the traversal key and
            as the starting point for adjoint/control target IDs. Intentionally excludes modifiers.
        op_name: Frontend operator name used to query PennyLane's decomposition registry.
        op_cls: Concrete Operator class used for registry lookup and to rebuild the base for
            registered symbolic rules.
        dynamic_shape: Non-hybrid dynamic argument names mapped to MLIR-style type spellings, in
            operand order.
        wire_lens: Qubit argument names (wire arguments and qubit-carrying hybrid arguments)
            mapped to their lengths, in operand order.
        static_data: Compiler-known static/compilable arguments used by applicability, resource
            computation, and rule bodies.
        extra_data: Abstract hybrid-argument pytrees used to reconstruct rule arguments without
            retaining values or tracers from a specific program instance.
        is_custom_op: Whether the operator uses the positional, scalar-f64 signature of qref.custom.
        modifier_state: Modifiers carried by the encountered operation, including those of the
            adjoint and control transform regions around it.
    """

    base_id: SerializedGraphOpID
    op_name: str
    op_cls: type | None
    dynamic_shape: dict
    wire_lens: dict
    static_data: dict
    extra_data: dict
    is_custom_op: bool
    modifier_state: ModifierState = ModifierState()

    @classmethod
    def from_operation(
        cls,
        op: Operator,
        modifier_context: ModifierState = ModifierState(),
    ) -> "OpDecompRequest":
        """Build a request from a settled captured Operator instance.

        A rule is a template keyed by the operator's identity, so only shapes, dtypes and pytree
        structure may reach it. The operator is abstractified first: that canonicalizes the
        properties by removing tracers (no leaks) and giving shapes/dtypes to Python constants.

        Ambient modifiers compose with symbolic wrappers already carried by ``op``: adjoints
        cancel pairwise, while control counts and work wires add.
        """
        with qp.capture.pause():
            op = abstractify(op)

        graph_op_id = GraphOpID(op)
        base = graph_op_id.op
        static_data = {
            name: getattr(base, name) for name in (*base.compilable_argnames, *base.static_argnames)
        }
        return cls(
            base_id=graph_op_id.getBaseGraphOpId(),
            op_name=graph_op_id.get_operator_name(),
            op_cls=type(base),
            dynamic_shape={
                name: types
                for name, types in graph_op_id.dynamic_shape.items()
                if name not in base.hybrid_argnames
            },
            wire_lens=dict(graph_op_id.wire_lens),
            static_data=static_data,
            extra_data=base.hybrid_args,
            is_custom_op=graph_op_id.is_custom_op,
            modifier_state=modifier_context.compose(graph_op_id.modifiers),
        )


@dataclass
class TracedRule:
    """Wrapper for traced decomposition rules and associated metadata.

    Each rule is associated with an identifier to avoid compiling the same named alternative
    more than once while preserving distinct alternatives with identical resource counts.

    Attributes:
        prepared_rule_fn: Adapted rule callable retained for naming and lowering the function.
        closed_jaxpr: Converted Catalyst JAXPR containing the rule body, or an empty JAXPR
            retaining only its signature when body compilation is skipped.
        target_gate: Full GraphOpID of the operation decomposed by the rule.
        resources: GraphOpID-to-multiplicity mapping produced by the rule.
        frontend_name: PennyLane rule name used for fixed and alternative rule selection.
    """

    prepared_rule_fn: Callable[..., None]
    closed_jaxpr: ClosedJaxpr
    target_gate: SerializedGraphOpID
    resources: dict[SerializedGraphOpID, int]
    frontend_name: str

    @property
    def identifier(self) -> RuleIdentity:
        """Rule identifier for deduplication."""
        return RuleIdentity(
            self.target_gate, self.frontend_name, tuple(sorted(self.resources.items()))
        )


@dataclass
class DecompositionScope:
    """A context to collect decomposition requests and the resulting traced rules.

    Attributes:
        roots: Map of (base) GraphOpID to a request object and observed modifier states.
        definitions: Map of rule identifiers to traced rules, in first-seen order.
        estimate_decomps: Whether to prepare rules for resource estimation without tracing bodies.
    """

    roots: dict[SerializedGraphOpID, tuple[OpDecompRequest, set[ModifierState]]] = field(
        default_factory=dict
    )
    definitions: dict[RuleIdentity, TracedRule] = field(default_factory=dict)
    estimate_decomps: bool = False

    def record_root(self, request: OpDecompRequest) -> None:
        """Record root nodes for later decomp rule capture, which are explored recursively."""
        previous = self.roots.get(request.base_id)
        if previous is None:
            self.roots[request.base_id] = (request, {request.modifier_state})
        else:
            previous[1].add(request.modifier_state)

    def record_definition(self, traced_rule: TracedRule) -> None:
        """Record a definition once, preserving first-seen order."""
        self.definitions.setdefault(traced_rule.identifier, traced_rule)

    def merge_roots(self, other: "DecompositionScope") -> None:
        """Record every root (and observed modifier state) of ``other`` in this scope."""
        for base_id, (request, modifier_states) in other.roots.items():
            previous = self.roots.get(base_id)
            if previous is None:
                self.roots[base_id] = (request, set(modifier_states))
            else:
                previous[1].update(modifier_states)


_ROOT_COLLECTORS: list[DecompositionScope] = []


@contextmanager
def collect_decomposition_roots() -> Iterator[DecompositionScope]:
    """Collect the decomposition roots of every kernel traced within this context.

    While active, kernels forward their decomposition roots to the yielded scope instead of
    capturing and binding the reachable rules themselves. This allows the roots of a whole
    program to be gathered (e.g., for precompilation) without paying for rule capture.
    """
    collector = DecompositionScope()
    _ROOT_COLLECTORS.append(collector)
    try:
        yield collector
    finally:
        _ROOT_COLLECTORS.remove(collector)


def active_root_collector() -> DecompositionScope | None:
    """Return the innermost active root collector, if any."""
    return _ROOT_COLLECTORS[-1] if _ROOT_COLLECTORS else None
