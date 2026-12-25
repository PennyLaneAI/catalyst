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
"""This module contains functions for lowering, compiling, and linking
MLIR/LLVM representations.
"""

import glob
import importlib
import io
import logging
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings
from os import path
from typing import List, Optional

from jaxlib.mlir.ir import Module
from pennylane2.logging import debug_logger, debug_logger_init

from catalyst.pipelines import CompileOptions, KeepIntermediateLevel
from catalyst.utils.exceptions import CompileError
from catalyst.utils.filesystem import Directory
from catalyst.utils.runtime_environment import get_cli_path, get_lib_path

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

package_root = os.path.dirname(__file__)

DEFAULT_CUSTOM_CALLS_LIB_PATH = path.join(package_root, "utils")


@debug_logger
def run_writing_command(command: List[str], compile_options: Optional[CompileOptions]) -> None:
    """Run the command after optionally announcing this fact to the user.

    Args:
        command (List[str]): command to be sent to a subprocess.
        compile_options (Optional[CompileOptions]): compile options.
    """

    if compile_options.verbose:
        print(f"[SYSTEM] {' '.join(command)}", file=compile_options.logfile)
    subprocess.run(command, check=True)


class LinkerDriver:
    """Compiler used to drive the linking stage.
    In order to avoid relying on a single linker at run time and allow the user some flexibility,
    this class defines a compiler resolution order where multiple known compilers are attempted.
    The order is defined as follows:
    1. A user specified compiler via the environment variable CATALYST_CC. It is expected that the
        user provided compiler is flag compatible with GCC/Clang.
    2. clang: Priority is given to clang to maintain an LLVM toolchain through most of the process.
    3. gcc: Usually configured to link with LD.
    4. c99: Usually defaults to gcc, but no linker interface is specified.
    5. c89: Usually defaults to gcc, but no linker interface is specified.
    6. cc: Usually defaults to gcc, however POSIX states that it is deprecated.
    """

    _default_fallback_compilers = ["clang", "gcc", "c99", "c89", "cc"]

    @staticmethod
    @debug_logger
    def get_default_flags(options):
        """Re-compute the path where the libraries exist.

        The use case for this is if someone is in a python jupyter notebook and
        needs to change the environment mid computation.
        Returns
            (List[str]): The default flag list.
        """
        mlir_lib_path = get_lib_path("llvm", "MLIR_LIB_DIR")
        rt_lib_path = get_lib_path("runtime", "RUNTIME_LIB_DIR")

        # Adds RUNTIME_LIB_DIR to the Python system path to allow the catalyst_callback_registry
        # to be importable.
        sys.path.append(rt_lib_path)
        # pylint: disable=import-outside-toplevel
        import catalyst_callback_registry as registry  # type: ignore[import-not-found]

        # We use MLIR's C runner utils library in the registry.
        # In order to be able to dlopen that library we need to know the path
        # So we set the path here.
        registry.set_mlir_lib_path(mlir_lib_path)

        lib_path_flags = [
            f"-Wl,-rpath,{mlir_lib_path}",
            f"-L{mlir_lib_path}",
        ]

        if rt_lib_path != mlir_lib_path:
            lib_path_flags += [
                f"-Wl,-rpath,{rt_lib_path}",
                f"-L{rt_lib_path}",
            ]
        else:
            pass  # pragma: nocover

        # Discover the custom call library provided by the frontend & add it to the rpath and -L.
        lib_path_flags += [
            f"-Wl,-rpath,{DEFAULT_CUSTOM_CALLS_LIB_PATH}",
            f"-L{DEFAULT_CUSTOM_CALLS_LIB_PATH}",
        ]

        # Discover the LAPACK library provided by scipy & add link against it.
        # Doing this here ensures we will always have the correct library name.
        lib_name = "openblas"
        package_name = "scipy_openblas32"
        path_within_package = "lib"
        file_extension = ".so" if platform.system() == "Linux" else ".dylib"  # pragma: no branch

        if platform.system() == "Darwin" and platform.machine() == "arm64":  # pragma: nocover
            # use our own build of LAPACKe to interface with Accelerate
            lapack_lib_name = "lapacke.3"
        else:
            package_spec = importlib.util.find_spec(package_name)
            package_directory = path.dirname(package_spec.origin)
            lapack_lib_path = path.join(package_directory, path_within_package)

            search_pattern = path.join(lapack_lib_path, f"lib*{lib_name}*{file_extension}")
            search_result = glob.glob(search_pattern)
            if not search_result:  # pragma: nocover
                raise CompileError(
                    f'Unable to find OpenBLAS library at "{search_pattern}". '
                    "Please ensure that scipy is installed and available via pip."
                )

            lib_path_flags += [f"-Wl,-rpath,{lapack_lib_path}", f"-L{lapack_lib_path}"]
            lapack_lib_name = path.basename(search_result[0])[3 : -len(file_extension)]

        system_flags = []
        if platform.system() == "Linux":
            # --disable-new-dtags makes the linker use RPATH instead of RUNPATH.
            # RPATH influences search paths globally while RUNPATH only works for
            # a single file, but not its dependencies.
            system_flags += ["-Wl,-no-as-needed", "-Wl,--disable-new-dtags"]
        else:  # pragma: nocover
            assert platform.system() == "Darwin", f"Unsupported OS {platform.system()}"
            system_flags += ["-Wl,-arch_errors_fatal"]

        # The exception handling mechanism requires linking against
        # __gxx_personality_v0 which is either on -lstdc++ in
        # or -lc++. We choose based on the operating system.
        if options.async_qnodes and platform.system() == "Linux":  # pragma: nocover
            system_flags += ["-lstdc++"]
        elif options.async_qnodes and platform.system() == "Darwin":  # pragma: nocover
            system_flags += ["-lc++"]

        default_flags = [
            "-shared",
            "-rdynamic",
            *system_flags,
            *lib_path_flags,
            "-lrt_capi",
            "-lpthread",
            "-lmlir_c_runner_utils",  # required for memref.copy
            f"-l{lapack_lib_name}",  # required for custom_calls lib
            "-lcustom_calls",
            "-lmlir_async_runtime",
            "-lrt_rsdecomp",
            "-lrt_decoder",
        ]

        rt_transport_so = "librt_transport" + file_extension
        if os.path.isfile(os.path.join(rt_lib_path, rt_transport_so)):
            default_flags.append("-lrt_transport")

        rt_executor_so = "librt_executor" + file_extension
        if os.path.isfile(os.path.join(rt_lib_path, rt_executor_so)):
            default_flags.append("-lrt_executor")

        # Link shared libraries from local `runtime_call`s and from device's
        # `get_runtime_artifacts()` method, which have been recorded on the module
        # via `catalyst.runtime_artifacts` and collected into the options.
        for artifact_path in options.runtime_artifacts:
            artifact_path = os.path.abspath(artifact_path)
            if not os.path.isfile(artifact_path):
                raise CompileError(f"could not locate runtime library {artifact_path}")
            dir_name = os.path.dirname(artifact_path)
            default_flags += [
                f"-Wl,-rpath,{dir_name}",
                f"-L{dir_name}",
                artifact_path,
            ]

        return default_flags

    @staticmethod
    def _get_compiler_fallback_order(fallback_compilers):
        """Compiler fallback order"""
        preferred_compiler = os.environ.get("CATALYST_CC", None)
        preferred_compiler_exists = LinkerDriver._exists(preferred_compiler)
        compilers = fallback_compilers
        emit_warning = preferred_compiler and not preferred_compiler_exists
        if emit_warning:
            msg = f"User defined compiler {preferred_compiler} is not in PATH. Using fallback ..."
            warnings.warn(msg, UserWarning)
        else:
            compilers = [preferred_compiler] + fallback_compilers
        return compilers

    @staticmethod
    def _exists(compiler):
        if compiler is None:
            return None
        return shutil.which(compiler)

    @staticmethod
    def _available_compilers(fallback_compilers):
        for compiler in LinkerDriver._get_compiler_fallback_order(fallback_compilers):
            if LinkerDriver._exists(compiler):
                yield compiler

    @staticmethod
    def _attempt_link(compiler, flags, infile, outfile, options):
        try:
            command = [compiler] + flags + [infile, "-o", outfile]
            run_writing_command(command, options)
            return True
        except subprocess.CalledProcessError as e:
            # Only warn in verbose mode, as users might see it otherwise in regular use.
            if options.verbose:
                msg = f"Compiler {compiler} failed to link executable and returned with exit code "
                msg += f"{e.returncode}. Output was: {e.output}.\nCommand: {command}"
                warnings.warn(msg, UserWarning)
            return False

    @staticmethod
    @debug_logger
    def get_output_filename(infile):
        """Rename object file to shared object

        Args:
            infile (str): input file name
            outfile (str): output file name
        """
        infile_path = pathlib.Path(infile)
        if not infile_path.exists():
            raise FileNotFoundError(f"Cannot find {infile}.")
        return str(infile_path.with_suffix(".so"))

    @staticmethod
    @debug_logger
    def run(infile, outfile=None, flags=None, fallback_compilers=None, options=None):
        """
        Link the infile against the necessary libraries and produce the outfile.

        Args:
            infile (str): input file
            outfile (Optional[str]): output file
            flags (Optional[List[str]]): flags to be passed down to the compiler
            fallback_compilers (Optional[List[str]]): name of executables to be looked for in PATH
            compile_options (Optional[CompileOptions]): generic compilation options.
        Raises:
            EnvironmentError: The exception is raised when no compiler succeeded.
        """
        if outfile is None:
            outfile = LinkerDriver.get_output_filename(infile)
        if options is None:
            options = CompileOptions()
        if flags is None:
            flags = LinkerDriver.get_default_flags(options)
        if fallback_compilers is None:
            fallback_compilers = LinkerDriver._default_fallback_compilers
        for compiler in LinkerDriver._available_compilers(fallback_compilers):
            success = LinkerDriver._attempt_link(compiler, flags, infile, outfile, options)
            if options.verbose:
                print("Shared object linking successful", file=options.logfile)
            if success:
                return outfile

        msg = f"Unable to link {infile}. Please check the output for any error messages. If no "
        msg += "compiler was found by Catalyst, please specify a compatible one via $CATALYST_CC."
        raise CompileError(msg)


def _get_catalyst_cli_cmd(*args, stdin=None):
    """Just get the command, do not run it"""
    cli_path = get_cli_path()
    if not path.isfile(cli_path):  # pragma: nocover
        raise FileNotFoundError(
            f"Could not locate the `catalyst` executable at {cli_path}. "
            "Please verify your installation or report the issue on GitHub."
        )

    cmd = [cli_path]
    for arg in args:
        if not isinstance(arg, str):
            cmd += [str(x) for x in arg]
        else:
            cmd += [str(arg)]

    if stdin:
        cmd += ["-"]

    return cmd


def _catalyst(*args, stdin=None, text=True, stderr_return=False):
    """Raw interface to catalyst

    echo ${stdin} | catalyst *args -
    catalyst *args
    """
    cmd = _get_catalyst_cli_cmd(*args, stdin=stdin)

    if sys.stderr.isatty():
        cmd.insert(1, "--color")

    try:
        result = subprocess.run(cmd, input=stdin, check=True, capture_output=True, text=text)

        # Capture the diagnostic output from the compiler
        if stderr_return and result.stderr:
            stderr = result.stderr.decode() if isinstance(result.stderr, bytes) else result.stderr
            print(stderr, end="", file=sys.stderr)

        return result.stdout
    except subprocess.CalledProcessError as e:
        raise CompileError(f"catalyst failed with error code {e.returncode}: {e.stderr}") from e


def _quantum_opt(*args, stdin=None, text=True, stderr_return=False):
    """Raw interface to quantum-opt

    echo ${stdin} | catalyst --tool=opt *args -
    catalyst --tool=opt *args
    """
    return _catalyst(("--tool", "opt"), *args, stdin=stdin, text=text, stderr_return=stderr_return)


def canonicalize(*args, stdin=None, options: Optional[CompileOptions] = None):
    """Run opt with canonicalization

    echo ${stdin} | catalyst --tool=opt \
            --catalyst-pipeline='builtin.module(canonicalize)' *args -
    catalyst --tool=opt \
            --catalyst-pipeline='builtin.module(canonicalize)' *args

    Returns stdout string
    """
    opts = ["--pass-pipeline", "builtin.module(canonicalize)"]
    if options and options.use_nameloc:
        opts.append("--use-nameloc-as-prefix")

    return _quantum_opt(*opts, *args, stdin=stdin)


def _options_to_cli_flags(options):
    """CompileOptions -> list[str|Tuple[str, str]]"""

    extra_args = []
    pipelines = options.get_pipelines()
    pipeline_str = ""

    for pipeline in pipelines:
        pipeline_name, passes = pipeline
        passes_str = ";".join(passes)
        pipeline_str += f"{pipeline_name}({passes_str}),"
    extra_args += ["--catalyst-pipeline", pipeline_str]

    for plugin in options.pass_plugins:
        extra_args += [("--load-pass-plugin", plugin)]
    for plugin in options.dialect_plugins:
        extra_args += [("--load-dialect-plugin", plugin)]
    if options.checkpoint_stage:
        extra_args += [("--checkpoint-stage", options.checkpoint_stage)]

    if options.keep_intermediate:
        extra_args += ["--keep-intermediate"]

    match options.keep_intermediate:
        case KeepIntermediateLevel.CHANGED:
            extra_args += ["--save-ir-after-each=changed", "--dump-module-scope"]
        case KeepIntermediateLevel.PASS:
            extra_args += ["--save-ir-after-each=pass", "--dump-module-scope"]
        case _:
            pass

    if options.use_nameloc:
        extra_args += ["--use-nameloc-as-prefix"]

    if options.verbose:
        extra_args += ["--verbose"]

    if options.async_qnodes:  # pragma: nocover
        extra_args += ["--async-qnodes"]

    return extra_args


def to_llvm(*args, stdin=None, options: Optional[CompileOptions] = None):
    """Return LLVM IR after MLIR lowering and translation, before LLVM transformations.

    Runs one CLI invocation with ``--tool=opt-translate``. Final IR is returned
    independently of ``keep_intermediate``; no object file is generated.
    """
    opts = _options_to_cli_flags(options) if options is not None else []
    return _catalyst(("--tool", "opt-translate"), *opts, *args, stdin=stdin)


def to_llvm_opt(*args, stdin=None, options: Optional[CompileOptions] = None):
    """Return LLVM IR after lowering, translation, and Catalyst's LLVM transformations.

    Runs one CLI invocation with ``--tool=opt-translate-llvm``, including the
    applicable coroutine, O2, and Enzyme passes. No object file is generated.
    Final IR is returned independently of ``keep_intermediate``.
    """
    opts = _options_to_cli_flags(options) if options is not None else []
    return _catalyst(("--tool", "opt-translate-llvm"), *opts, *args, stdin=stdin)


def to_mlir_opt(
    *args,
    stdin=None,
    options: Optional[CompileOptions] = None,
    using_python_compiler=False,
    workspace=None,
    stderr_return=True,
):
    """echo ${input} | catalyst --tool=opt *args *opts -"""
    # Check if we need to use the Python interface for xDSL passes
    if using_python_compiler:
        # Use the Python interface path for xDSL passes
        # pylint: disable-next=import-outside-toplevel
        from catalyst.python_interface import Compiler as UnifiedCompiler

        compiler = UnifiedCompiler()
        stdin = compiler.run(stdin, callback=None)

    # These are the options that may affect compilation
    if not options:
        return _quantum_opt(*args, stdin=stdin, stderr_return=stderr_return)

    opts = _options_to_cli_flags(options)
    if workspace is not None:
        opts += [("--workspace", str(workspace))]
    return _quantum_opt(*opts, *args, stdin=stdin, stderr_return=stderr_return)


class Compiler:
    """Compiles MLIR modules to shared objects by executing the Catalyst compiler driver library."""

    @debug_logger_init
    def __init__(self, options: Optional[CompileOptions] = None):
        self.options = options if options is not None else CompileOptions()

    @debug_logger
    def get_cli_command(self, tmp_infile_name, output_filename, module_name, workspace):
        """Prepare the command to run the Catalyst CLI to compile the file.

        Args:
            module_name (str): Module name to use for naming
            workspace (Directory): directory that holds output files and/or debug dumps.
        Returns:
            cmd (str): The command to be executed.
        """
        opts = _options_to_cli_flags(self.options)
        opts += [("--tool", self.options.compiler_tool)]
        cmd = _get_catalyst_cli_cmd(
            ("-o", output_filename),
            ("--module-name", module_name),
            ("--workspace", str(workspace)),
            "-verify-each=false",
            *opts,
            tmp_infile_name,
        )
        return cmd

    # pylint: disable=too-many-branches
    @debug_logger
    def run_from_ir(self, ir: Module | str, module_name: str, workspace: Directory):
        """Compile an MLIR module or textual IR to an IR or object file. Linking is done separately.

        Args:
            ir (Module | str): In-memory MLIR module or textual MLIR or LLVM IR.
            module_name (str): Module name to use for naming
            workspace (Directory): directory that holds output files and/or debug dumps.

        Returns:
            str: Absolute path to the output IR / object file depending on compile options).
        """
        assert isinstance(
            workspace, Directory
        ), f"Compiler expects a Directory type, got {type(workspace)}."
        assert workspace.is_dir(), f"Compiler expects an existing directory, got {workspace}."

        if self.options.verbose:
            print(f"[LIB] Running compiler driver in {workspace}", file=self.options.logfile)

        match self.options.compiler_tool:
            case "opt":
                suffix = ".mlir"
            case "translate" | "opt-translate" | "llvm-opt" | "opt-translate-llvm":
                suffix = ".ll"
            case "llc" | "all":
                suffix = ".o"
            case _:  # pragma: no cover
                assert False, "unknown compiler tool"
        output_filename = os.path.join(str(workspace), f"{module_name}{suffix}")

        input_suffix = ".mlir" if isinstance(ir, str) else ".mlirbc"
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=input_suffix, dir=str(workspace)
        ) as tmp_infile:
            if isinstance(ir, str):
                tmp_infile.write(ir.encode("utf-8"))
            else:
                ir.operation.write_bytecode(tmp_infile)
            tmp_infile.flush()

            cmd = self.get_cli_command(tmp_infile.name, output_filename, module_name, workspace)
            try:
                if self.options.verbose:
                    print(f"[SYSTEM] {' '.join(cmd)}", file=self.options.logfile)
                result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                if self.options.verbose or os.getenv("ENABLE_DIAGNOSTICS"):
                    if result.stdout:
                        print(result.stdout.strip(), file=self.options.logfile)
                    if result.stderr:
                        print(result.stderr.strip(), file=self.options.logfile)
            except subprocess.CalledProcessError as e:  # pragma: nocover
                raise CompileError(
                    f"catalyst failed with error code {e.returncode}: {e.stderr}"
                ) from e

        return str(pathlib.Path(output_filename).absolute())

    @debug_logger
    def link(self, file_path: str):
        """Link an IR/object file into a shared library.

        Args:
            file_path (str): path to the IR/object file to link

        Returns:
            str: Absolute path to the shared library.
        """

        output_filename = LinkerDriver.run(file_path, options=self.options)
        return str(pathlib.Path(output_filename).absolute())

    def has_xdsl_passes_in_transform_modules(self, mlir_module):
        """Check if the MLIR module contains xDSL passes in transform dialect.

        This checks for the 'catalyst.uses_xdsl_passes' attribute that is set during
        lowering on transform modules when xDSL passes are added to the transform pipeline.

        Args:
            mlir_module: MLIR module to check for xDSL passes

        Returns:
            bool: True if xDSL passes detected in any transform module
        """

        def has_both_attributes(attrs):
            """Check if attributes dict has both required keys."""
            try:
                has_transform = (
                    "transform.with_named_sequence" in attrs
                    or "transform.with_named_sequence" in getattr(attrs, "keys", lambda: [])()
                )
                has_xdsl = (
                    "catalyst.uses_xdsl_passes" in attrs
                    or "catalyst.uses_xdsl_passes" in getattr(attrs, "keys", lambda: [])()
                )
                return has_transform and has_xdsl
            except (AttributeError, KeyError, TypeError):
                return False

        def check_nested_operations(op):
            """Check if any nested operation has the required attributes."""
            regions = getattr(op, "regions", [])
            if not regions:
                return False

            try:
                for nested_op in regions[0].blocks[0].operations:
                    attrs = getattr(nested_op, "attributes", None)
                    if attrs and has_both_attributes(attrs):
                        return True
            except (AttributeError, IndexError):
                pass
            return False

        try:
            return any(
                check_nested_operations(op)
                for op in mlir_module.operation.regions[0].blocks[0].operations
            )
        except Exception:  # pylint: disable=broad-except
            # If we can't check the attribute, assume no xDSL passes
            return False

    @debug_logger
    def is_using_python_compiler(self, mlir_module=None):
        """Returns true if we need the Python interface path.

        This happens when:
        1. xDSL plugin is explicitly loaded (legacy), OR
        2. Module has xDSL passes in transform modules (detected via attribute)

        Will also modify self.options.pass_plugins and self.options.dialect_plugins to remove
        the xdsl plugin.

        Args:
            mlir_module: Optional MLIR module to check for xDSL passes attribute
        """
        xdsl_path = pathlib.Path("xdsl-does-not-use-a-real-path")

        has_plugin = (
            xdsl_path in self.options.pass_plugins or xdsl_path in self.options.dialect_plugins
        )

        if not has_plugin and mlir_module is None:
            return False

        has_xdsl_passes = mlir_module is not None and self.has_xdsl_passes_in_transform_modules(
            mlir_module
        )

        if not has_plugin and not has_xdsl_passes:
            return False

        # Remove the fake plugin path from options before returning
        if xdsl_path in self.options.pass_plugins:
            plugins = self.options.pass_plugins
            self.options.pass_plugins = tuple(elem for elem in plugins if elem != xdsl_path)

        if xdsl_path in self.options.dialect_plugins:
            plugins = self.options.dialect_plugins
            self.options.dialect_plugins = tuple(elem for elem in plugins if elem != xdsl_path)

        return True

    def _create_xdsl_pass_save_callback(self, workspace):
        """Create a callback function to save IR after each xdsl pass.

        Args:
            workspace: The workspace directory path

        Returns:
            Callable or None: The callback function if intermediate saving is enabled, None
            otherwise
        """
        if not (workspace and self.options.keep_intermediate >= KeepIntermediateLevel.CHANGED):
            return None

        # pylint: disable-next=import-outside-toplevel
        from xdsl.printer import Printer

        user_transform_dir = os.path.join(str(workspace), "0_QuantumCompilationStage")
        os.makedirs(user_transform_dir, exist_ok=True)

        class SavePassIRCallback:
            """Callback to save IR after each pass in python_interface."""

            def __init__(self, transform_dir):
                self.transform_dir = transform_dir
                self.counter = 1

            def __call__(self, previous_pass, module, _next_pass=None, **_kwargs):
                """Save IR after each pass."""
                # Only save after a pass has run (when previous_pass is not None)
                if previous_pass is None:
                    return

                pass_name = (
                    previous_pass.name if hasattr(previous_pass, "name") else str(previous_pass)
                )
                buffer = io.StringIO()
                Printer(stream=buffer, print_generic_format=False).print_op(module)
                ir_file = os.path.join(
                    self.transform_dir,
                    f"{self.counter}_{pass_name}.mlir",
                )
                with open(ir_file, "w", encoding="utf-8") as f:
                    f.write(buffer.getvalue())
                self.counter += 1

        return SavePassIRCallback(user_transform_dir)

    @debug_logger
    def run(self, mlir_module, *args, **kwargs):
        """Compile an MLIR module to an IR or object file. Linking is done seperately.

        .. note::

            For compilation of hybrid quantum-classical PennyLane programs,
            please see the :func:`~.qjit` decorator.

        Args:
            mlir_module: The MLIR module to be compiled

        Returns:
            str: Absolute path to output IR / object file depending on compile options.
        """
        using_python_compiler = self.is_using_python_compiler(mlir_module)
        workspace = args[0] if args else kwargs.get("workspace")
        module_name = str(mlir_module.operation.attributes["sym_name"]).replace('"', "")
        # Only xDSL and the initial IR snapshot need textual assembly.
        if not using_python_compiler and not self.options.keep_intermediate:
            return self.run_from_ir(mlir_module, module_name, *args, **kwargs)

        ir = mlir_module.operation.get_asm(
            binary=False, print_generic_op_form=using_python_compiler, assume_verified=True
        )

        # Save intermediate IR before any compiler transformation is applied
        if workspace and self.options.keep_intermediate:
            initial_ir_file = os.path.join(str(workspace), f"0_{module_name}.mlir")
            with open(initial_ir_file, "w", encoding="utf-8") as f:
                # We need to canonicalize the IR to get the pretty format
                f.write(canonicalize(stdin=ir, options=self.options))

        if using_python_compiler:
            # We keep this module here to keep xDSL requirement optional
            # Only move this is it has been decided that xDSL is no longer optional.
            # pylint: disable-next=import-outside-toplevel
            from catalyst.python_interface import Compiler as UnifiedCompiler

            callback = self._create_xdsl_pass_save_callback(workspace)
            compiler = UnifiedCompiler()
            ir = compiler.run(ir, callback=callback)

        return self.run_from_ir(
            ir,
            module_name,
            *args,
            **kwargs,
        )

    @debug_logger
    def get_output_of(self, pipeline, workspace) -> Optional[str]:
        """Get the output IR of a pipeline.
        Args:
            pipeline (str): name of pass class

        Returns
            (Optional[str]): output IR
        """
        file_content = None
        for dirpath, _, filenames in os.walk(str(workspace)):
            filenames = [f for f in filenames if f.endswith(".mlir") or f.endswith(".ll")]
            if not filenames:
                break
            filenames_no_ext = [os.path.splitext(f)[0] for f in filenames]
            if pipeline == "mlir":
                # Sort files and pick the first one
                selected_file = [
                    sorted(filenames)[0],
                ]
            elif pipeline == "last":
                # Sort files and pick the last one
                selected_file = [
                    sorted(filenames)[-1],
                ]
            else:
                selected_file = [
                    f
                    for f, name_no_ext in zip(filenames, filenames_no_ext)
                    if pipeline in name_no_ext
                ]
            if len(selected_file) != 1:
                msg = f"Attempting to get output for pipeline: {pipeline},"
                msg += " but no or more than one file was found.\n"
                raise CompileError(msg)
            filename = selected_file[0]

            full_path = os.path.join(dirpath, filename)
            with open(full_path, "r", encoding="utf-8") as file:
                file_content = file.read()

        if file_content is None:
            msg = f"Attempting to get output for pipeline: {pipeline},"
            msg += " but no file was found.\n"
            msg += "Are you sure the file exists?"
            raise CompileError(msg)
        return file_content
