# Copyright 2022-2023 Xanadu Quantum Technologies Inc.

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
Utility code for adding common functions to MLIR modules.
"""

from jax.interpreters.mlir import ir
from jaxlib.mlir.dialects._func_ops_gen import FuncOp


def gen_setup(ctx, seed):
    """
    This function returns an MLIR module with the "setup" function. The setup
    function is a function that needs to be called before calling a
    JIT-compiled function. It initializes the runtime context and applies invocation options.
    """
    if seed != None:
        txt = f"""
func.func @setup(%options: !llvm.ptr) -> () {{
    "quantum.init"() {{seed = {seed} : i32}} : () -> ()
    func.call @__catalyst__rt__set_runtime_options(%options) : (!llvm.ptr) -> ()
    return
}}
func.func private @__catalyst__rt__set_runtime_options(!llvm.ptr)
"""
    else:
        txt = """
func.func @setup(%options: !llvm.ptr) -> () {
    "quantum.init"() : () -> ()
    func.call @__catalyst__rt__set_runtime_options(%options) : (!llvm.ptr) -> ()
    return
}
func.func private @__catalyst__rt__set_runtime_options(!llvm.ptr)
"""
    return ir.Module.parse(txt, ctx)


def gen_teardown(ctx):
    """
    This function returns an MLIR module with the "teardown" function. The
    teardown function is a function that needs to be called after calling a
    JIT-compiled function. It completes successful invocation output and destroys the runtime
    context, including when output publication fails.
    """
    txt = """
func.func @teardown(%successful: i1) -> () {
    func.call @__catalyst__rt__finalize_with_status(%successful) : (i1) -> ()
    return
}
func.func private @__catalyst__rt__finalize_with_status(i1)
"""
    return ir.Module.parse(txt, ctx)


def inject_functions(module, ctx, seed):
    """
    This function appends functions to the input module.
    """
    # Add C interface for the quantum function.
    module.body.operations[0].attributes["llvm.emit_c_interface"] = ir.UnitAttr.get(context=ctx)

    setup_module = gen_setup(ctx, seed)
    for operation in list(setup_module.body.operations):
        module.body.append(operation)

    teardown_module = gen_teardown(ctx)
    for operation in list(teardown_module.body.operations):
        module.body.append(operation)

    mlir_qfunc = module.body.operations[0]
    assert isinstance(mlir_qfunc, FuncOp)
