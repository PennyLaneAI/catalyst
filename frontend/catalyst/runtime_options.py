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

"""Execution settings carried separately from circuit arguments and compilation options."""

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import pennylane2 as qp
from jax.tree_util import tree_flatten

from catalyst.tracing.contexts import EvaluationContext
from catalyst.utils import wrapper

if TYPE_CHECKING:
    from catalyst.compiled_functions import SharedObjectManager
    from catalyst.jit import QJIT


@dataclass(frozen=True)
class RuntimeOptions:
    """Immutable execution settings accepted by :meth:`~catalyst.QJIT.with_runtime_options`.

    Args:
        tracking_file (str, os.PathLike, None): Fresh destination for a flat resource-tracking
            JSON report. ``None`` disables tracking. An existing file is never overwritten.

    Tracking requires a QJIT directly wrapping a single QNode, executing synchronously in this
    process. Async QNodes, remote or executor-dispatched placements, nested compiled calls,
    and JAX transformations are unsupported. Overlapping top-level runtime invocations are
    unsupported.

    The report is written after successful execution. Configuration, execution, and output errors
    propagate to the caller, and runtime teardown clears invocation state before the next call.

    Example:
        ``tracked = circuit.with_runtime_options(tracking_file="resources.json")``
        followed by ``result = tracked(*args, **kwargs)``.
    """

    tracking_file: str | os.PathLike[str] | None = None

    def __post_init__(self):
        if self.tracking_file is None:
            return
        path = os.fspath(self.tracking_file)
        if not isinstance(path, str):
            raise TypeError(
                "tracking_file must be a string or a path-like object returning a string"
            )
        if not path or "\x00" in path:
            raise ValueError("tracking_file must be a non-empty path without null characters")
        object.__setattr__(self, "tracking_file", path)

    def bind(self, qjit: "QJIT") -> "_QJITWithRuntimeOptions":
        """Validate settings and bind them to the original QJIT without compiling it."""
        self.validate(qjit)
        return _QJITWithRuntimeOptions(qjit, self)

    def validate(self, qjit: "QJIT") -> None:
        """Check that the program and execution mode support the requested settings."""
        if self.tracking_file is None:
            return
        qnode = qjit.original_function
        if not isinstance(qnode, qp.QNode):
            raise ValueError("Runtime tracking can only be applied to a qjit'd QNode.")
        if qjit.compile_options.async_qnodes:
            raise NotImplementedError("Runtime tracking does not support asynchronous QNodes.")
        placement = getattr(qnode.device, "placement", None)
        if placement is not None and any(
            node.remote or node.executor is not None or node.executor_options is not None
            for node in (placement.controller, *placement.coprocessors)
        ):
            raise NotImplementedError(
                "Runtime tracking does not support remote or executor-dispatched placements."
            )

    def validate_call(self, qjit: "QJIT", args: tuple, kwargs: dict) -> None:
        """Revalidate settings and reject call contexts that cannot carry them to execution."""
        if self.tracking_file is None:
            return
        self.validate(qjit)
        if EvaluationContext.is_tracing() or any(
            isinstance(arg, jax.core.Tracer) for arg in tree_flatten((args, kwargs))[0]
        ):
            raise NotImplementedError(
                "Runtime tracking requires a direct synchronous call, outside JAX "
                "transformations and compiled workflows."
            )

    @contextmanager
    def apply(self, shared_object: "SharedObjectManager"):
        """Configure the initialized runtime and complete options after successful execution."""
        finish_tracking = (
            shared_object.configure_tracking(self.tracking_file)
            if self.tracking_file is not None
            else None
        )
        yield
        if finish_tracking is not None:
            wrapper.invoke_finish_tracking(finish_tracking)


@dataclass(frozen=True)
class _QJITWithRuntimeOptions:
    """A callable retaining its original QJIT and immutable execution settings."""

    qjit: "QJIT"
    options: RuntimeOptions

    def __call__(self, *args, **kwargs):
        return self.qjit._call(args, kwargs, runtime_options=self.options)
