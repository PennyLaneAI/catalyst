# Copyright 2024-2025 Xanadu Quantum Technologies Inc.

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
This module is a collection of public API extensions for programming with Catalyst frontends.
"""

from catalyst.api_extensions.callbacks import accelerate, pure_callback
from catalyst.api_extensions.control_flow import (
    Cond,
    ForLoop,
    Switch,
    WhileLoop,
    cond,
    for_loop,
    switch,
    while_loop,
)
from catalyst.api_extensions.differentiation import grad, jacobian, jvp, value_and_grad, vjp
from catalyst.api_extensions.error_mitigation import (
    exponential_extrapolate,
    mitigate_with_rem,
    mitigate_with_zne,
    polynomial_extrapolate,
)
from catalyst.api_extensions.function_maps import vmap
from catalyst.api_extensions.quantum_operators import (
    HybridAdjoint,
    HybridCtrl,
    MidCircuitMeasure,
    MidCircuitPauliMeasure,
    adjoint,
    ctrl,
    measure,
    pauli_measure,
)


def flatten(qjit_fn):
    """Return a function that produces the compiled tape of a ``qjit``-compiled program.

    See :func:`catalyst.python_interface.tape_extract.flatten`.
    """
    # Imported lazily: the tape extraction depends on ``catalyst.jit`` and xDSL.
    # pylint: disable-next=import-outside-toplevel
    from catalyst.python_interface.tape_extract import flatten as _flatten

    return _flatten(qjit_fn)


__all__ = (
    "accelerate",
    "pure_callback",
    "cond",
    "for_loop",
    "switch",
    "while_loop",
    "ctrl",
    "grad",
    "value_and_grad",
    "jacobian",
    "vjp",
    "jvp",
    "mitigate_with_zne",
    "mitigate_with_rem",
    "polynomial_extrapolate",
    "exponential_extrapolate",
    "vmap",
    "measure",
    "pauli_measure",
    "adjoint",
    "ctrl",
    "flatten",
)
