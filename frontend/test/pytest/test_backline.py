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
"""Unit tests for the backline frontend: serialize_backline and the pipeline helpers."""

import ctypes.util
import dataclasses
import os
import platform
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jax.numpy as jnp
import numpy as np
import pennylane2 as qp
import pytest
from pennylane2.backline import Transport

from catalyst import Executor, compiled_functions, qjit
from catalyst.backline import (
    _EXECUTOR_RUNTIME_PLUGINS,
    _REGISTRY,
    _TRANSPORT_PASSES,
    COPROCESSOR_LAUNCHER_ABI_VERSION,
    _builtin_fn_lib_dirs,
    _check_builtin_fn_lib,
    _config_text,
    _coprocessor_fn_libs,
    _find_builtin_fn_lib,
    _insert_passes,
    _installed_builtin_fn_lib_dirs,
    _message_size,
    _parse_config,
    _qec_pass_specs,
    _realize_executor,
    _remote_fn_lib_name,
    _resolve_backend,
    _resolve_backend_lib,
    _runs_per_message_on_gpu,
    _select_backend,
    backend_transports,
    device_pass_pipeline,
    launch_executors,
    node_executor,
    placement_pipeline,
    register_backend,
    remote_device_lib,
    serialize_backline,
)
from catalyst.device.qjit_device import BackendInfo, extract_backend_info
from catalyst.from_plxpr.from_plxpr import _get_device_kwargs
from catalyst.utils.exceptions import CompileError
from catalyst.utils.runtime_environment import get_lib_path

if hasattr(qp, "backline"):
    from pennylane2.backline import Transport


@pytest.fixture(autouse=True)
def _net_transport():
    """Register a test-only ``"net"`` transport per test; unregister on teardown."""
    from pennylane2 import backline as _bl
    from pennylane2.backline import register_transport

    register_transport("net")(lambda: Transport("net"))
    try:
        yield
    finally:
        getattr(_bl, "_transports", {}).pop("net", None)


@pytest.fixture
def isolated_registry(monkeypatch):
    """Let a test register backends and load plugins without leaking them into other tests."""
    monkeypatch.setattr("catalyst.backline._REGISTRY", list(_REGISTRY))
    monkeypatch.setattr("catalyst.backline._plugins_loaded", False)


class _Attached:
    """An executor already launched elsewhere: it says where it serves and can be launched."""

    address = None
    triple = None

    def launch(self):
        return self


@dataclasses.dataclass(frozen=True)
class _FnStandIn:
    """A coprocessor function with every field Catalyst's frontend reads, whichever fields the
    installed PennyLane's ``CoprocessorFunction`` has."""

    name: str
    lib_path: str | None = None
    config: str = ""
    per_message: bool = False
    message_bytes: tuple[int, int] | None = None

    @property
    def symbol_name(self) -> str:
        """The library symbol the function is called through."""
        return self.name


_PL_DECLARES_MESSAGE_BYTES = "message_bytes" in {
    f.name for f in dataclasses.fields(qp.CoprocessorFunction)
}

# The coprocessor function the tests build: PennyLane's own when it has every field the frontend
# reads, and the stand-in otherwise.
_Fn = qp.CoprocessorFunction if _PL_DECLARES_MESSAGE_BYTES else _FnStandIn


def _controller(**kw):
    init = {
        "backend_lib": "backend.so",
        "config": "cfg",
    }
    kw.setdefault("init_args", init)
    return qp.Controller(device=qp.device("null.qubit", wires=2), name="ctrl", **kw)


def _coproc(name, oob_port=18590, fn="coproc_fn", **kw):
    kw.setdefault("init_args", {"backend_lib": "backend.so", "config": "cfg"})
    return qp.Coprocessor(
        name=name, endpoint=qp.Endpoint("127.0.0.1", oob_port), coprocessor_fn=fn, **kw
    )


def test_controller_node_mapping():
    """The node name and init arguments are forwarded; controllers carry no endpoint."""
    d = serialize_backline(qp.Backline(controller=_controller(), transport="rdma").placement)
    assert d["transport"] == "rdma"
    ctrl = d["controller"]
    assert ctrl["name"] == "ctrl"
    assert ctrl["backend_lib"] == "backend.so" and ctrl["config"] == "cfg"
    assert "peer" not in ctrl and "oob_port" not in ctrl
    assert "coprocessors" not in d  # omitted, not an empty list


def test_default_message_sizes_are_serialized():
    """PennyLane's message-size defaults are explicit in the transport configuration."""
    controller = qp.Controller(init_args={"backend_lib": "backend.so"})
    node = serialize_backline(qp.Backline(controller=controller, transport="rdma").placement)[
        "controller"
    ]

    assert node["in_bytes"] == 8
    assert node["out_bytes"] == 8


def test_coprocessor_endpoint_mapping():
    """comm_host/oob_port -> peer/oob_port, and oob_port stays an int."""
    dev = qp.Backline(controller=_controller(), coprocessors=[_coproc("cop0")], transport="rdma")
    cop = serialize_backline(dev.placement)["coprocessors"][0]
    assert cop["peer"] == "127.0.0.1"
    assert cop["oob_port"] == 18590 and isinstance(cop["oob_port"], int)


def test_controller_only_has_no_coprocessors():
    d = serialize_backline(qp.Backline(controller=_controller(), transport="rdma").placement)
    assert "coprocessors" not in d


def test_single_coprocessor():
    dev = qp.Backline(controller=_controller(), coprocessors=[_coproc("cop0")], transport="rdma")
    d = serialize_backline(dev.placement)
    assert len(d["coprocessors"]) == 1
    assert d["coprocessors"][0]["name"] == "cop0"
    assert d["coprocessors"][0]["symbol"] == "coproc_fn"


def test_config_text_round_trips_as_the_runtime_reads_it():
    """A repeated key keeps its last value and an entry without ``=`` is dropped, as in the runtime."""
    assert _parse_config("dev=rxe0;junk;gid=1;dev=mlx5_1;fn.k=a=b") == {
        "dev": "mlx5_1",
        "gid": "1",
        "fn.k": "a=b",
    }
    assert _config_text({"dev": "rxe0", "gid": "1"}) == "dev=rxe0;gid=1"


def test_coprocessor_fn_config_is_appended_with_the_fn_prefix():
    """A coprocessor function's config joins the node config, each key prefixed ``fn.``."""
    fn = _Fn("coproc_fn", config="model=/m.onnx;provider=auto")
    dev = qp.Backline(
        controller=_controller(), coprocessors=[_coproc("cop0", fn=fn)], transport="memcpy"
    )
    node = serialize_backline(dev.placement)["coprocessors"][0]
    assert node["config"] == "cfg;fn.model=/m.onnx;fn.provider=auto;fn.in_bytes=8;fn.out_bytes=8"


def test_coprocessor_fn_config_without_a_node_config():
    """A coprocessor with no config of its own carries the function's alone."""
    fn = _Fn("coproc_fn", config="model=/m.onnx")
    coproc = _coproc("cop0", fn=fn, init_args={"backend_lib": "backend.so"})
    dev = qp.Backline(controller=_controller(), coprocessors=[coproc], transport="rdma")
    node = serialize_backline(dev.placement)
    assert node["coprocessors"][0]["config"] == "fn.model=/m.onnx;fn.in_bytes=8;fn.out_bytes=8"


@pytest.mark.skipif(
    not _PL_DECLARES_MESSAGE_BYTES,
    reason="the installed PennyLane's CoprocessorFunction declares no message sizes",
)
def test_coprocessor_fn_config_carries_the_placement_message_sizes():
    """A function's init receives the sizes the placement commits, after its own keys. Messages
    above 8 B also give the session BLV frames, written ahead of the function's keys."""
    fn = qp.CoprocessorFunction("coproc_fn", config="model=/m.onnx", message_bytes=(120, 121))
    coproc = _coproc("cop0", fn=fn, init_args={"backend_lib": "backend.so"})
    dev = qp.Backline(controller=_controller(), coprocessors=[coproc], transport="memcpy")
    d = serialize_backline(dev.placement)
    assert d["coprocessors"][0]["config"] == (
        "frame=blv;frame_payload=121;fn.model=/m.onnx;fn.in_bytes=120;fn.out_bytes=121"
    )
    assert (d["controller"]["in_bytes"], d["controller"]["out_bytes"]) == (120, 121)


@pytest.mark.parametrize("key", ["in_bytes", "out_bytes"])
def test_coprocessor_fn_config_must_not_set_a_message_size(key):
    """The message-size keys are reserved for the compiler."""
    fn = _Fn("coproc_fn", config=f"{key}=4")
    dev = qp.Backline(
        controller=_controller(), coprocessors=[_coproc("cop0", fn=fn)], transport="rdma"
    )
    with pytest.raises(CompileError, match=f"config key '{key}' is reserved"):
        serialize_backline(dev.placement)


@pytest.mark.parametrize(
    "placement, size",
    [
        (SimpleNamespace(in_bytes=120, controller=SimpleNamespace(in_bytes=16)), 120),
        (SimpleNamespace(controller=SimpleNamespace(in_bytes=16)), 16),
        (SimpleNamespace(controller=SimpleNamespace(in_bytes=None)), 8),
    ],
)
def test_message_size_is_read_from_the_placement_then_the_controller(placement, size):
    """The placement's size wins, then the controller's, then the 8 B default."""
    assert _message_size(placement, "in_bytes") == size


def test_coprocessor_fn_config_entry_without_a_value_is_rejected():
    """An entry that is not key=value is rejected at compile time."""
    fn = _Fn("coproc_fn", config="model")
    dev = qp.Backline(
        controller=_controller(), coprocessors=[_coproc("cop0", fn=fn)], transport="rdma"
    )
    with pytest.raises(CompileError, match="not of the form key=value"):
        serialize_backline(dev.placement)


def _gpu_coproc(fn, config=None):
    init = {"backend_lib": "backend.so"}
    if config is not None:
        init["config"] = config
    return qp.Coprocessor(name="gpu0", hardware="gpu", coprocessor_fn=fn, init_args=init)


def test_a_per_message_function_selects_the_per_message_gpu_mode():
    """A GPU coprocessor running a per-message function is configured for it automatically."""
    fn = _Fn("coproc_fn", per_message=True)
    dev = qp.Backline(
        controller=_controller(), coprocessors=[_gpu_coproc(fn, "gpu=1")], transport="memcpy"
    )
    assert serialize_backline(dev.placement)["coprocessors"][0]["config"] == (
        "gpu=1;coproc_fn=per_message;fn.in_bytes=8;fn.out_bytes=8"
    )


def test_catalysts_own_onnx_function_runs_per_message():
    """Catalyst's ONNX function selects the per-message GPU mode, even when it is not marked."""
    fn = _Fn("catalyst_onnx_coprocessor", config="model=/m.onnx")
    assert _runs_per_message_on_gpu(_gpu_coproc(fn, "gpu=1"), "memcpy")
    with pytest.raises(CompileError, match="only over the memcpy transport"):
        _runs_per_message_on_gpu(_gpu_coproc(fn), "rdma")


def test_an_explicit_per_message_mode_is_kept():
    """A config that already selects the per-message mode is not changed."""
    fn = _Fn("coproc_fn", per_message=True)
    coproc = _gpu_coproc(fn, "coproc_fn=per_message")
    dev = qp.Backline(controller=_controller(), coprocessors=[coproc], transport="memcpy")
    assert serialize_backline(dev.placement)["coprocessors"][0]["config"] == (
        "coproc_fn=per_message;fn.in_bytes=8;fn.out_bytes=8"
    )


def test_a_per_message_function_with_an_explicit_launch_once_mode_is_rejected():
    """A per-message function cannot be bound as a persistent-kernel launcher."""
    fn = _Fn("coproc_fn", per_message=True)
    coproc = _gpu_coproc(fn, "coproc_fn=launch_once")
    dev = qp.Backline(controller=_controller(), coprocessors=[coproc], transport="memcpy")
    with pytest.raises(CompileError, match="selects coproc_fn=launch_once"):
        serialize_backline(dev.placement)


def test_the_onnx_coprocessor_function_is_rejected_on_a_dispatched_coprocessor():
    """The ONNX function's model and onnxruntime paths are local, so it runs only in-process."""
    fn = _Fn("catalyst_onnx_coprocessor", config="model=/m.onnx")
    coproc = qp.Coprocessor(
        name="gpu0",
        hardware="cpu",
        coprocessor_fn=fn,
        executor_options={"host": "192.0.2.11", "port": 7813},
    )
    dev = qp.Backline(controller=_controller(), coprocessors=[coproc], transport="memcpy")
    with pytest.raises(
        CompileError, match="does not yet support a coprocessor dispatched to an executor"
    ):
        serialize_backline(dev.placement)


def test_a_launcher_on_a_gpu_keeps_the_default_mode():
    """A function not marked per_message leaves a GPU coprocessor in its default mode."""
    dev = qp.Backline(
        controller=_controller(), coprocessors=[_gpu_coproc("coproc_fn")], transport="memcpy"
    )
    config = serialize_backline(dev.placement)["coprocessors"][0]["config"]
    assert "coproc_fn=" not in config


def test_a_per_message_function_on_an_rdma_gpu_is_rejected():
    """Only the memcpy GPU backend runs per-message functions."""
    fn = _Fn("coproc_fn", per_message=True)
    coproc = qp.Coprocessor(
        name="gpu0",
        hardware="gpu",
        coprocessor_fn=fn,
        endpoint=qp.Endpoint("127.0.0.1", 18590),
        init_args={"backend_lib": "backend.so"},
    )
    dev = qp.Backline(controller=_controller(), coprocessors=[coproc], transport="rdma")
    with pytest.raises(CompileError, match="only over the memcpy transport"):
        serialize_backline(dev.placement)


def test_in_process_coprocessor_fn_lib_is_loaded(monkeypatch):
    """An in-process coprocessor's CoprocessorFn library is loaded, so its symbol can resolve.

    Nothing else loads it: there is no executor to have taken it as a ``--plugin``, and for
    ``cpu_verbs`` the decoder is a library of its own rather than part of the backend.
    """
    loaded = []
    monkeypatch.setattr(
        "ctypes.CDLL", lambda path, mode=None: loaded.append((path, mode)) or object()
    )
    import ctypes  # pylint: disable=import-outside-toplevel

    fn = qp.CoprocessorFunction("decode_fn", lib_path="/opt/libdecode.so")
    dev = qp.Backline(
        controller=_controller(), coprocessors=[_coproc("cop0", fn=fn)], transport="rdma"
    )
    launch_executors(dev.placement)
    assert loaded == [("/opt/libdecode.so", ctypes.RTLD_GLOBAL)]


def test_out_of_process_coprocessor_fn_lib_is_not_loaded_here(monkeypatch):
    """A dispatched coprocessor's executor loads the library itself, in the process that needs it."""
    loaded = []
    monkeypatch.setattr("ctypes.CDLL", lambda path, mode=None: loaded.append(path) or object())
    fn = qp.CoprocessorFunction("decode_fn", lib_path="/opt/libdecode.so")
    cop = _coproc("cop0", fn=fn, remote=True, executor_options={"host": "192.0.2.11", "port": 7813})
    dev = qp.Backline(controller=_controller(), coprocessors=[cop], transport="rdma")
    with mock.patch.object(Executor, "launch", autospec=True):
        launch_executors(dev.placement)
    assert loaded == []


def test_coprocessor_fn_without_lib_path_loads_nothing(monkeypatch):
    """No ``lib_path`` means resolve from what is already loaded, so nothing is opened."""
    loaded = []
    monkeypatch.setattr("ctypes.CDLL", lambda path, mode=None: loaded.append(path) or object())
    dev = qp.Backline(controller=_controller(), coprocessors=[_coproc("cop0")], transport="rdma")
    launch_executors(dev.placement)
    assert loaded == []


_ONNX_LIB = "libcatalyst_onnx_coprocessor"


def test_a_builtin_coprocessor_fn_loads_catalysts_own_library():
    """A coprocessor function Catalyst ships needs no lib_path: its runtime library is loaded."""
    fn = qp.CoprocessorFunction("catalyst_onnx_coprocessor")
    dev = qp.Backline(
        controller=_controller(), coprocessors=[_coproc("cop0", fn=fn)], transport="memcpy"
    )
    runtime = Path("/nonexistent/runtime/lib")
    assert _coprocessor_fn_libs(dev.placement, [runtime]) == [runtime / f"{_ONNX_LIB}.so"]


def test_a_builtin_coprocessor_fn_library_is_found_as_a_dylib(tmp_path):
    """On macOS the runtime library is a .dylib, and it is the one found."""
    (tmp_path / f"{_ONNX_LIB}.dylib").write_bytes(b"")
    assert _find_builtin_fn_lib(_ONNX_LIB, [tmp_path]) == tmp_path / f"{_ONNX_LIB}.dylib"


def test_a_builtin_coprocessor_fn_library_is_found_on_the_transport_path(tmp_path):
    """A directory in CATALYST_TRANSPORT_PATH is searched before the runtime library directory."""
    extra, runtime = tmp_path / "extra", tmp_path / "runtime"
    for d in (extra, runtime):
        d.mkdir()
        (d / f"{_ONNX_LIB}.so").write_bytes(b"")
    dirs = _builtin_fn_lib_dirs(str(extra), runtime)
    assert dirs == [extra, runtime]
    assert _find_builtin_fn_lib(_ONNX_LIB, dirs) == extra / f"{_ONNX_LIB}.so"


def test_the_transport_path_may_list_several_directories():
    """CATALYST_TRANSPORT_PATH lists directories separated by the platform's path separator."""
    override = os.pathsep.join(["/a", "", "/b"])
    assert _builtin_fn_lib_dirs(override, Path("/rt")) == [Path("/a"), Path("/b"), Path("/rt")]


def test_the_installed_search_ends_with_catalysts_runtime_library_directory():
    """This process searches its CATALYST_TRANSPORT_PATH, then Catalyst's runtime library
    directory."""
    runtime = Path(get_lib_path("runtime", "RUNTIME_LIB_DIR"))
    assert _installed_builtin_fn_lib_dirs()[-1] == runtime


def test_an_in_process_coprocessor_fn_library_is_loaded():
    """launch_executors loads the library an in-process coprocessor's function names."""
    libc = ctypes.util.find_library("c")
    fn = qp.CoprocessorFunction("decode", lib_path=libc)
    dev = qp.Backline(
        controller=_controller(), coprocessors=[_coproc("cop0", fn=fn)], transport="memcpy"
    )
    assert _coprocessor_fn_libs(dev.placement, _installed_builtin_fn_lib_dirs()) == [Path(libc)]
    launch_executors(dev.placement)


def test_a_missing_builtin_coprocessor_fn_library_fails_to_compile(tmp_path):
    """Compiling fails, naming the library and the directories searched, when it is not built."""
    fn = qp.CoprocessorFunction("catalyst_onnx_coprocessor")
    coproc = _coproc("cop0", fn=fn)
    with pytest.raises(CompileError, match=rf"needs {_ONNX_LIB}\.so.*not found in: {tmp_path}"):
        _check_builtin_fn_lib(coproc, [tmp_path])


def test_a_remote_node_names_a_builtin_coprocessor_fn_library_as_a_so():
    """A node on another machine is Linux, so it is given the .so even when this one has a
    .dylib, while a library the function names keeps its own filename."""
    builtin = qp.CoprocessorFunction("catalyst_onnx_coprocessor")
    assert _remote_fn_lib_name(builtin, Path(f"/rt/{_ONNX_LIB}.dylib")) == f"{_ONNX_LIB}.so"
    own = qp.CoprocessorFunction("decode", lib_path="/opt/libdecode.dylib")
    assert _remote_fn_lib_name(own, Path("/opt/libdecode.dylib")) == "libdecode.dylib"


def test_unlaunched_executor_names_the_node_it_came_from():
    """An executor with no address fails with the node named."""
    from catalyst import Executor  # pylint: disable=import-outside-toplevel

    ctrl = _controller(executor=Executor(host="10.0.0.9", user="me"))
    dev = qp.Backline(controller=ctrl, transport="rdma")
    with pytest.raises(CompileError, match="cannot say where it serves.*not launched"):
        serialize_backline(dev.placement)


def test_unrecognized_init_args_are_rejected():
    """An init_args key the attribute has no parameter for fails here, naming the ones it does."""
    ctrl = _controller(init_args={"config": "cfg", "in_byte": 8})
    dev = qp.Backline(controller=ctrl, transport="rdma")
    with pytest.raises(CompileError, match=r"unrecognized init_args \['in_byte'\]"):
        serialize_backline(dev.placement)


def test_multiple_coprocessors_all_serialized():
    """All coprocessors are serialized as a list, in order."""
    dev = qp.Backline(
        controller=_controller(),
        coprocessors=[_coproc("cop0", 18590), _coproc("cop1", 18591)],
        transport="rdma",
    )
    d = serialize_backline(dev.placement)
    assert [c["name"] for c in d["coprocessors"]] == ["cop0", "cop1"]
    assert [c["oob_port"] for c in d["coprocessors"]] == [18590, 18591]


def test_transport_object_serializes_to_name():
    transport = Transport("rdma")
    d = serialize_backline(qp.Backline(controller=_controller(), transport=transport).placement)
    assert d["transport"] == "rdma"


def test_transport_memcpy_object_serializes_to_name():
    """The in-process ``memcpy`` transport carries through the Transport enum verbatim."""
    transport = Transport("memcpy")
    d = serialize_backline(qp.Backline(controller=_controller(), transport=transport).placement)
    assert d["transport"] == "memcpy"


def test_transport_passes_are_placed_in_each_stage():
    """Each transport pass lands in its own stage, and transport lowers before catalyst."""
    stages = _insert_passes(
        [
            ("QuantumCompilationStage", []),
            ("BufferizationStage", []),
            ("MLIRToLLVMDialectConversion", ["convert-catalyst-to-llvm"]),
        ],
        _TRANSPORT_PASSES,
    )
    d = dict(stages)
    assert d["QuantumCompilationStage"] == ["inject-transport-session"]
    assert d["BufferizationStage"] == ["lower-decode-to-transport"]
    assert d["MLIRToLLVMDialectConversion"] == [
        "convert-transport-to-llvm",
        "convert-catalyst-to-llvm",
    ]


def test_device_pass_pipeline_is_empty_for_a_device_that_needs_nothing():
    """A device that declares no encoding contributes no passes."""
    assert device_pass_pipeline(qp.device("null.qubit", wires=2)) == ()
    assert device_pass_pipeline(qp.Backline(controller=_controller(), transport="rdma")) == ()


def test_device_pass_pipeline_requests_the_encoding_chain():
    """A placement naming a code asks for the whole chain, in application order."""
    dev = qp.Backline(controller=_controller(), transport="rdma", qec_code="steane")
    assert [t.pass_name for t in device_pass_pipeline(dev)] == [
        name for name, _ in _qec_pass_specs("steane")
    ]


@pytest.mark.parametrize(
    "qec_code, wants_qec", [(None, False), ("steane", True)], ids=["unencoded", "steane"]
)
def test_placement_pipeline_returns_the_stages(qec_code, wants_qec):
    """``configure`` adds the transport passes always and the QEC lowering only when asked."""
    dev = qp.Backline(controller=_controller(), transport="rdma", qec_code=qec_code)
    # Both reference passes are present, since each insertion anchors to one of them.
    stages = placement_pipeline(
        dev.placement,
        [
            ("QuantumCompilationStage", []),
            ("BufferizationStage", []),
            (
                "MLIRToLLVMDialectConversion",
                ["convert-quantum-to-llvm", "convert-catalyst-to-llvm"],
            ),
        ],
    )
    assert stages is not None
    d = dict(stages)
    assert "inject-transport-session" in d["QuantumCompilationStage"]
    assert ("convert-qecp-to-llvm" in d["MLIRToLLVMDialectConversion"]) is wants_qec


def test_backline_qnode_capture_path(use_capture):
    """A backline qnode compiles to MLIR carrying the catalyst.backline attribute."""
    dev = qp.Backline(controller=_controller(), coprocessors=[_coproc("cop0")], transport="rdma")

    @qjit(target="mlir", capture=True)
    @qp.qnode(dev)
    def circuit():
        qp.Hadamard(0)
        qp.CNOT([0, 1])
        return qp.probs()

    ir = circuit.mlir
    assert "catalyst.backline" in ir
    assert 'transport = "rdma"' in ir


def test_backline_qnode_capture_path_memcpy(use_capture):
    """A backline qnode with the in-process ``memcpy`` transport compiles to MLIR carrying
    ``transport = "memcpy"``.
    """
    dev = qp.Backline(controller=_controller(), coprocessors=[_coproc("cop0")], transport="memcpy")

    @qjit(target="mlir", capture=True)
    @qp.qnode(dev)
    def circuit():
        qp.Hadamard(0)
        qp.CNOT([0, 1])
        return qp.probs()

    ir = circuit.mlir
    assert "catalyst.backline" in ir
    assert 'transport = "memcpy"' in ir


def _detect_gpu_triton_platform():
    """Return a Triton ``platform`` string matching this runner's GPU, or ``None``.

    Auto-detects NVIDIA (via ``nvidia-smi``) and AMD (via ``rocminfo``) so the same test
    body runs against whichever hardware is attached. Preferring NVIDIA when both are
    somehow present is arbitrary but consistent across runners.
    """
    # NVIDIA: nvidia-smi reports compute cap as e.g. "8.0". Warp size is always 32.
    try:
        cc = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .splitlines()[0]
            .strip()
        )
        major, minor = cc.split(".")
        return f"cuda:{major}{minor}:32"
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError, IndexError):
        pass

    # AMD: rocminfo lists ``Name: gfxNNN`` for each agent. Wave size is 64 on gfx9/10,
    # some gfx11 SKUs use 32; default to 64 which matches the demo examples.
    try:
        rocm = subprocess.check_output(["rocminfo"], text=True, stderr=subprocess.DEVNULL)
        for line in rocm.splitlines():
            stripped = line.strip()
            if stripped.startswith("Name:") and "gfx" in stripped:
                arch = stripped.split(":", 1)[1].strip()
                return f"hip:{arch}:64"
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    return None


def _triton_driver_active():
    """Whether Triton can actually initialize a backend driver on this runner.

    ``nvidia-smi`` / ``rocminfo`` detect the GPU as hardware, but Triton has its own
    activation path (``triton.runtime.driver.active`` -> ``is_active()`` on the CUDA or
    HIP driver), which needs ``libcuda.so`` / ``libamdhip64.so`` and their python bindings.
    A runner with an NVIDIA GPU visible via nvidia-smi but no CUDA runtime installed lands
    at ``0 active drivers`` when Triton probes.
    """
    try:
        import triton  # noqa: F401  -- pylint: disable=import-outside-toplevel
        from triton.runtime.driver import (
            driver as _driver,  # pylint: disable=import-outside-toplevel
        )
    except (ImportError, RuntimeError):
        return False
    try:
        _driver.active  # forces driver selection; raises RuntimeError on 0 or >1 active
    except RuntimeError:
        return False
    return True


@pytest.fixture(scope="module")
def gpu_triton_platform():
    """Skip cleanly if no usable Triton backend is attached to this runner.

    Two gates: hardware detected via ``nvidia-smi`` / ``rocminfo``, and Triton's own
    driver activation. The second catches the "GPU present, CUDA runtime missing"
    case that surfaces as ``RuntimeError: 0 active drivers`` deep in ``triton.jit``.
    """
    platform = _detect_gpu_triton_platform()
    if platform is None:
        pytest.skip("No NVIDIA or AMD GPU detected on this runner")
    if not _triton_driver_active():
        pytest.skip(
            "GPU detected but Triton has no active driver "
            "(missing CUDA / HIP runtime for the installed triton wheel)"
        )
    return platform


@pytest.fixture(scope="module")
def gpu_transport_backend():
    """Skip unless the GPU coprocessor transport backend was actually built.

    The library sits behind ``if(TRANSPORT_HAS_HIP)``, so a runtime built without a HIP
    toolchain has none, and ``backline._resolve_backend_lib`` then raises ``ValueError``
    rather than skipping. A runner can pass :func:`gpu_triton_platform` and still fail this
    one: a working Triton driver does not imply HIP.
    """
    lib_dir = Path(get_lib_path("runtime", "RUNTIME_LIB_DIR"))
    names = [f"libcatalyst_transport_memcpy_gpu_coprocessor.{ext}" for ext in ("so", "dylib")]
    if not any((lib_dir / name).exists() for name in names):
        pytest.skip(
            f"GPU coprocessor transport backend not built: none of {names} found in {lib_dir}. "
            "CMake sets TRANSPORT_HAS_HIP once it has HIP headers and a compiler for them. On an "
            "NVIDIA host it fetches the headers itself, so the usual cause is a missing nvcc: "
            "check that a CUDA toolkit, not just the driver, is installed."
        )


@pytest.fixture(scope="function")
def stop_node_executors():
    """Stop the executors the compiler launched for the backline nodes registered here.

    ``_SessionRegistry`` only cleans up at process exit, too late inside a pytest session: the
    ``catalyst-executor`` subprocess keeps the coprocessor's out-of-band TCP port, so a rerun,
    ``pytest-xdist``, or a second out-of-process case would meet ``EADDRINUSE``. Register each
    node that asked for an executor; ``stop()`` is idempotent and runs on teardown either way.
    """
    nodes = []
    try:
        yield nodes.append
    finally:
        for node in nodes:
            executor = node_executor(node)
            if executor is not None:
                executor.stop()


def _transport_backends_built():
    """Whether the runtime was built with ENABLE_TRANSPORT=ON, which builds the memcpy backend."""
    lib_dir = Path(get_lib_path("runtime", "RUNTIME_LIB_DIR"))
    names = [f"libcatalyst_transport_memcpy_controller.{ext}" for ext in ("so", "dylib")]
    return any((lib_dir / name).exists() for name in names)


def _executor_built():
    """Whether the runtime was built with ENABLE_EXECUTOR=ON, which builds rt_executor -- the
    library a program that launches a ``catalyst-executor`` subprocess links against."""
    lib_dir = Path(get_lib_path("runtime", "RUNTIME_LIB_DIR"))
    return any((lib_dir / f"librt_executor.{ext}").exists() for ext in ("so", "dylib"))


needs_executor = pytest.mark.skipif(
    not _executor_built(),
    reason="launches a catalyst-executor subprocess, which needs the runtime built with "
    "ENABLE_EXECUTOR=ON",
)


@pytest.mark.skipif(
    not (_transport_backends_built() or "CATALYST_TRANSPORT_PATH" in os.environ),
    reason=(
        "Backline demo integration tests need the transport backend libraries built with "
        "-DENABLE_TRANSPORT=ON, which the wheel does not ship. Build the runtime with it, or add "
        "a directory holding them to CATALYST_TRANSPORT_PATH."
    ),
)
class TestBacklineDemoIntegration:
    """Mirrors ``backline/demos`` end-to-end, adapted to run in the unit-test environment.

    Each test mirrors a ``backline/demos`` script and JIT-compiles the whole placement. The ones
    that call the QNode also execute it, so they need the transport backend libraries and the
    decoder library reachable to the dynamic loader.
    """

    @pytest.mark.parametrize("transport", ["memcpy", pytest.param("rdma", marks=needs_executor)])
    def test_messages_larger_than_8_bytes_round_trip(
        self, use_capture, stop_node_executors, transport
    ):
        """BLV frames carry 64 B each way through a compiled program: over memcpy, and over RDMA on
        the ``rxe0`` soft-RoCE device to a coprocessor in an executor subprocess, as the roles
        deploy."""
        echo_lib = str(
            Path(get_lib_path("runtime", "RUNTIME_LIB_DIR")) / "libecho_coprocessor_cpu.so"
        )
        rdma = transport == "rdma"
        init_args = {"config": "dev=rxe0;gid=1"} if rdma else {}
        ctrl = qp.Controller(
            name="cpu-controller",
            device=qp.device("lightning.qubit", wires=1),
            in_bytes=64,
            out_bytes=64,
            init_args=init_args,
        )
        coproc = qp.Coprocessor(
            name="cpu-coproc",
            coprocessor_fn=qp.CoprocessorFunction("echo_coprocessor", lib_path=echo_lib),
            endpoint=qp.Endpoint("127.0.0.1", 18733) if rdma else None,
            executor_options={} if rdma else None,
            init_args=init_args,
        )
        stop_node_executors(coproc)
        try:
            dev = qp.Backline(controller=ctrl, coprocessors=[coproc], transport=transport)
        except ValueError as e:
            if "carries at most" in str(e):
                pytest.skip("this PennyLane limits RDMA messages to 8 B")
            raise

        # A QNode returns measurements, so the reply is checked inside it: the qubit is flipped
        # only if all 64 bytes came back.
        @qjit(capture=True)
        @qp.qnode(dev)
        def echo():
            payload = jnp.arange(64, dtype=jnp.uint8)
            reply = qp.backline.decode(payload)
            qp.cond(jnp.all(reply == payload), qp.X)(wires=0)
            return qp.expval(qp.Z(0))

        assert "frame=blv;frame_payload=64" in echo.mlir
        assert echo() == pytest.approx(-1.0)

    def test_the_steane_decoder_reads_one_byte_per_check(self, use_capture):
        """``decode`` sends the Steane decoder the syndrome's bytes as they are, one per check.

        The decoder reads check 0 as the most significant bit, so ``[1, 0, 1]`` is syndrome 5, an
        error on qubit 3. Bit-packed, the same syndrome arrives as ``[5, 0, 0]``, which reads as
        syndrome 4 and points at qubit 0. A zero syndrome decodes the same either way.
        """
        steane_lib = str(
            Path(get_lib_path("runtime", "RUNTIME_LIB_DIR")) / "libsteane_coprocessor_cpu.so"
        )
        ctrl = qp.Controller(name="cpu-controller", device=qp.device("lightning.qubit", wires=1))
        coproc = qp.Coprocessor(
            name="cpu-coproc",
            coprocessor_fn=qp.CoprocessorFunction("steane_coprocessor", lib_path=steane_lib),
        )
        dev = qp.Backline(controller=ctrl, coprocessors=[coproc], transport="memcpy")
        # The decoder replies with the qubit's index as an int64.
        qubit_3 = np.array([3], dtype=np.int64).view(np.uint8)

        @qjit(capture=True)
        @qp.qnode(dev)
        def decode_steane():
            reply = qp.backline.decode(jnp.array([1, 0, 1], dtype=jnp.uint8))
            qp.cond(jnp.all(reply == qubit_3), qp.X)(wires=0)
            return qp.expval(qp.Z(0))

        assert decode_steane() == pytest.approx(-1.0)

    def test_an_out_of_tree_backend_from_a_manifest_runs_demo_1(
        self, use_capture, isolated_registry, tmp_path, monkeypatch
    ):
        """An out-of-tree backend, dropped beside a manifest, runs with no Catalyst change.

        The "toy" backend is the memcpy backend under another name, declared only by
        ``catalyst_transport_backends.json`` on CATALYST_TRANSPORT_PATH and picked by name.
        """
        lib_dir = Path(get_lib_path("runtime", "RUNTIME_LIB_DIR"))
        for role in ("controller", "coprocessor"):
            shutil.copy(
                lib_dir / f"libcatalyst_transport_memcpy_{role}.so",
                tmp_path / f"libcatalyst_transport_toy_{role}.so",
            )
        (tmp_path / "catalyst_transport_backends.json").write_text(
            '[{"name": "toy", "transport": "memcpy", "hardware": "cpu",'
            ' "roles": ["controller", "coprocessor"], "frame_modes": ["bl16", "blv"],'
            ' "max_payload_bytes": null, "max_reply_bytes": null, "default": false}]'
        )
        monkeypatch.setenv("CATALYST_TRANSPORT_PATH", str(tmp_path))
        ctrl = qp.Controller(
            name="cpu-controller",
            device=qp.device("null.qubit", wires=3),
            backend="toy",
        )
        coproc = qp.Coprocessor(
            name="cpu-coproc",
            coprocessor_fn=qp.CoprocessorFunction(
                "steane_coprocessor", lib_path=str(lib_dir / "libsteane_coprocessor_cpu.so")
            ),
            backend="toy",
        )
        dev = qp.Backline(
            controller=ctrl, coprocessors=[coproc], transport="memcpy", qec_code="steane"
        )

        @qjit(capture=True)
        @qp.set_shots(1)
        @qp.qnode(dev, mcm_method="one-shot")
        def ghz():
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            qp.CNOT([1, 2])
            return qp.sample([qp.measure(0), qp.measure(1), qp.measure(2)])

        ir = ghz.mlir
        for role in ("controller", "coprocessor"):
            assert str(tmp_path / f"libcatalyst_transport_toy_{role}.so") in ir
        assert np.asarray(ghz()).shape == (1, 3)

    def test_local_cpu_to_local_cpu_memcpy(self, use_capture):
        """Demo 1: local CPU ↔ local CPU over ``memcpy``, JIT-compiled and executed.

        Mirrors ``demos/demo_1_local_cpu_to_local_cpu_memcpy.py``: both roles in this process,
        exchanging the decode round through a shared buffer. Executes the QNode end-to-end.

        As in the RDMA case, ``backend_lib`` is left off ``init_args`` so the compiler resolves
        each role's backend to an absolute path under ``RUNTIME_LIB_DIR``, rather than handing
        the runtime a bare filename to ``dlopen`` off the loader's search path.
        """
        steane_lib = str(
            Path(get_lib_path("runtime", "RUNTIME_LIB_DIR")) / "libsteane_coprocessor_cpu.so"
        )
        ctrl = qp.Controller(
            name="cpu-controller",
            device=qp.device("null.qubit", wires=3),
        )
        coproc = qp.Coprocessor(
            name="cpu-coproc",
            coprocessor_fn=qp.CoprocessorFunction("steane_coprocessor", lib_path=steane_lib),
        )
        dev = qp.Backline(
            controller=ctrl, coprocessors=[coproc], transport="memcpy", qec_code="steane"
        )

        @qjit(capture=True)
        @qp.set_shots(1)
        @qp.qnode(dev, mcm_method="one-shot")
        def ghz():
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            qp.CNOT([1, 2])
            return qp.sample([qp.measure(0), qp.measure(1), qp.measure(2)])

        ir = ghz.mlir
        assert "catalyst.backline" in ir
        assert 'transport = "memcpy"' in ir
        assert 'symbol = "steane_coprocessor"' in ir
        # Asserted rather than left to the loader: a bare filename would also execute here, on
        # whatever the search path happens to hold.
        for role in ("controller", "coprocessor"):
            resolved = _resolve_backend_lib("memcpy", "cpu", role, False)
            assert os.path.isabs(resolved), f"{role} backend was not resolved to a path: {resolved}"
            assert resolved in ir, f"{resolved} missing from the IR"
        for pass_name, _ in _qec_pass_specs("steane"):
            assert pass_name in ir, f"{pass_name} missing from the scheduled pipeline"

        samples = np.asarray(ghz())
        # qp.sample keeps the shots axis explicit: shots=1 with 3 measurements -> (1, 3).
        assert samples.shape == (1, 3), f"expected shape (1, 3), got {samples.shape}"

    @pytest.mark.parametrize(
        "executor_options, oob_port",
        [
            pytest.param(None, 18590, id="in_process"),
            pytest.param({}, 18591, id="out_of_process", marks=needs_executor),
        ],
    )
    def test_local_cpu_to_local_cpu_rdma_loopback(
        self, use_capture, stop_node_executors, executor_options, oob_port
    ):
        """Demo 1a: local CPU to local CPU over RDMA loopback, in-process and out-of-process.

        Both roles reach each other through the ``rxe0`` soft-RoCE device installed by the
        ``setup-soft-roce`` action, so the ibverbs path is real while the fabric is software.
        The cases differ only in where the coprocessor runs:

        * ``in_process`` -- ``executor_options=None``: no executor is built, both roles stay in
          this process. Mirrors ``demos/demo_1a_local_cpu_to_local_cpu_rdma.py``.
        * ``out_of_process`` -- ``executor_options={}``: a ``catalyst-executor`` subprocess on
          this machine. This is how the roles actually deploy, one queue pair per process; an
          in-process version SIGSEGV'd inside ``ghz()`` on GH-hosted ubuntu's ``rdma_rxe`` with
          two queue pairs in one process. Needs a runtime built with ``ENABLE_EXECUTOR=ON``.

        A port per case, so both run in one session without colliding on the coprocessor's
        out-of-band port. Config strings follow ``dev=<rxe device>;gid=<idx>``, which
        ``BackendConfig.hpp`` requires. ``backend_lib`` is left off ``init_args`` so the compiler
        resolves the backend to an absolute path under ``RUNTIME_LIB_DIR``, avoiding a ``dlopen``
        of a bare filename searched on ``LD_LIBRARY_PATH``.
        """
        steane_lib = str(
            Path(get_lib_path("runtime", "RUNTIME_LIB_DIR")) / "libsteane_coprocessor_cpu.so"
        )
        ctrl = qp.Controller(
            name="cpu-controller",
            device=qp.device("null.qubit", wires=3),
            init_args={"config": "dev=rxe0;gid=1"},
        )
        coproc = qp.Coprocessor(
            name="cpu-coproc",
            coprocessor_fn=qp.CoprocessorFunction("steane_coprocessor", lib_path=steane_lib),
            endpoint=qp.Endpoint("127.0.0.1", oob_port),
            executor_options=executor_options,
            init_args={"config": "dev=rxe0;gid=1"},
        )
        # Registered before compiling: the executor is launched when ``ghz()`` runs, and a failure
        # after that still has to release the port.
        stop_node_executors(coproc)
        dev = qp.Backline(
            controller=ctrl, coprocessors=[coproc], transport="rdma", qec_code="steane"
        )

        @qjit(capture=True)
        @qp.set_shots(1)
        @qp.qnode(dev, mcm_method="one-shot")
        def ghz():
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            qp.CNOT([1, 2])
            return qp.sample([qp.measure(0), qp.measure(1), qp.measure(2)])

        ir = ghz.mlir
        assert "catalyst.backline" in ir
        assert 'transport = "rdma"' in ir
        assert 'symbol = "steane_coprocessor"' in ir
        assert 'peer = "127.0.0.1"' in ir
        assert "libcatalyst_transport_cpu_verbs_controller.so" in ir
        assert "libcatalyst_transport_cpu_verbs_coprocessor.so" in ir
        for pass_name, _ in _qec_pass_specs("steane"):
            assert pass_name in ir, f"{pass_name} missing from the scheduled pipeline"

        # Where the coprocessor ended up, asserted rather than inferred from a passing execution.
        executor = node_executor(coproc)
        if executor_options is None:
            assert executor is None, "the default asks for no executor, so the node stays here"
        else:
            assert executor is not None, "executor_options={} did not produce an executor"
            # ``address`` raises unless the executor has committed to one, and only a local one
            # serves on loopback, so this pins the mode.
            assert executor.address.startswith(
                "127.0.0.1:"
            ), f"a local executor serves on loopback, got {executor.address}"
            plugins = executor._cfg.plugins  # pylint: disable=protected-access
            plugin_names = [Path(plugin).name for plugin in plugins]
            for required in (*_EXECUTOR_RUNTIME_PLUGINS, "libsteane_coprocessor_cpu.so"):
                assert required in plugin_names, f"{required} missing from the executor's plugins"
            assert all(plugin.startswith("/") for plugin in plugins), (
                "a node on this machine needs absolute plugin paths: "
                "the runtime is not on the loader's search path"
            )

        samples = np.asarray(ghz())
        # qp.sample keeps the shots axis explicit: shots=1 with 3 measurements -> (1, 3).
        assert samples.shape == (1, 3), f"expected shape (1, 3), got {samples.shape}"

    def test_cpu_controller_to_gpu_coproc_memcpy_manual_qec(
        self, use_capture, gpu_triton_platform, gpu_transport_backend
    ):
        """CPU controller ↔ GPU coprocessor over ``memcpy`` with a manually-scheduled QEC cycle.

        Ports demo 2's CSS BP decoder + manual QEC pattern to local memcpy transport, executed
        on whichever GPU is attached (NVIDIA via ``cuda:*`` or AMD via ``hip:*`` — the platform
        is picked by ``gpu_triton_platform``). The QNode extracts syndromes, calls the
        coprocessor's Triton-built ``hgp_bp_osd_decoder`` via ``qp.backline.decode`` for each of
        the 13 data qubits, and applies corrections in the same shot. The elaborate encoded /
        logical-op / iterated-error-injection structure follows demo 2 and is what distinguishes
        this test from the shorter ``*_triton_css_bp`` variant below.
        """
        del gpu_transport_backend  # gate only: the HIP-built backend library must exist

        n_data = 13
        aux = n_data
        checks = np.array([[1] * 7 + [0] * 6, [0] * 6 + [1] * 7])
        logical_support = list(range(n_data))
        swap_pairs = [(0, 1), (2, 3)]

        decoder = qp.backline.css_bp_decoder(
            checks, checks, postprocess="osd", num_iters=1, prob=0.1, platform=gpu_triton_platform
        )

        ctrl = qp.Controller(
            name="cpu-controller",
            device=qp.device("null.qubit", wires=n_data + 1),
        )
        coproc = qp.Coprocessor(
            name="gpu-coproc",
            coprocessor_fn=decoder,
            hardware="gpu",
        )
        dev = qp.Backline(controller=ctrl, coprocessors=[coproc], transport="memcpy")

        def encode_logical_zero():
            encoder = {
                0: [6, 9, 11],
                1: [7, 9, 10, 11, 12],
                2: [8, 10, 12],
                3: [6, 11],
                4: [7, 11, 12],
                5: [8, 12],
            }
            for pivot, targets in encoder.items():
                qp.Hadamard(wires=pivot)
                for t in targets:
                    qp.CNOT(wires=[pivot, t])

        def logical_circuit():
            for w in logical_support:
                qp.X(wires=w)
            for w in range(n_data):
                qp.Hadamard(wires=w)
            for a, b in swap_pairs:
                qp.SWAP(wires=[a, b])
            for w in logical_support:
                qp.Z(wires=w)
            for w in range(n_data):
                qp.Hadamard(wires=w)
            for a, b in swap_pairs:
                qp.SWAP(wires=[a, b])

        def add_error(error_qubit, error_kind):
            for q in range(n_data):
                is_target = error_qubit == q
                qp.cond(is_target & (error_kind == 1), qp.X)(wires=q)
                qp.cond(is_target & (error_kind == 2), qp.Y)(wires=q)
                qp.cond(is_target & (error_kind == 3), qp.Z)(wires=q)

        def extract_syndromes():
            z_syndrome = []
            for row in checks:
                for q in np.flatnonzero(row):
                    qp.CNOT(wires=[int(q), aux])
                z_syndrome.append(qp.measure(aux, reset=True))
            x_syndrome = []
            for row in checks:
                qp.Hadamard(wires=aux)
                for q in np.flatnonzero(row):
                    qp.CNOT(wires=[aux, int(q)])
                qp.Hadamard(wires=aux)
                x_syndrome.append(qp.measure(aux, reset=True))
            return z_syndrome, x_syndrome

        def apply_correction(correction, pauli):
            for q in range(n_data):
                qp.cond(correction[q], pauli)(wires=q)

        def mean_stabilizer(rows, pauli):
            return qp.dot(
                [1 / len(rows)] * len(rows),
                [qp.prod(*(pauli(wires=int(q)) for q in np.flatnonzero(row))) for row in rows],
            )

        @qjit(capture=True)
        @qp.set_shots(1)
        @qp.qnode(dev, mcm_method="one-shot")
        def encoded_decoded_circuit(error_kind: int):
            encode_logical_zero()
            logical_circuit()
            for error_qubit in range(n_data):
                add_error(error_qubit, error_kind)
                z_syndrome, x_syndrome = extract_syndromes()
                correction_z = qp.backline.decode(x_syndrome, decoder_id=0)
                correction_x = qp.backline.decode(z_syndrome, decoder_id=1)
                apply_correction(correction_x, qp.X)
                apply_correction(correction_z, qp.Z)
            return (
                qp.expval(mean_stabilizer(checks, qp.Z)),
                qp.expval(mean_stabilizer(checks, qp.X)),
            )

        ir = encoded_decoded_circuit.mlir
        assert "catalyst.backline" in ir
        assert 'transport = "memcpy"' in ir
        assert decoder.symbol_name in ir
        # Only the symbol reaches the IR: backline dlopens an in-process coprocessor's library
        # itself and backend_lib names the transport plugin instead.
        assert decoder.lib_path is not None and Path(decoder.lib_path).exists()
        assert "libcatalyst_transport_memcpy_controller.so" in ir
        assert "libcatalyst_transport_memcpy_gpu_coprocessor.so" in ir

        result = encoded_decoded_circuit(0)  # error_kind=0: identity, no injected error
        assert len(result) == 2

    def test_cpu_controller_to_gpu_coproc_memcpy_precompiled(
        self, use_capture, gpu_triton_platform, gpu_transport_backend
    ):
        """Precompiled GPU decoder (``gpu_steane_launcher``) reached over local memcpy, executed.

        Adapts demo 4's steane-on-GPU pattern to local memcpy transport - remote SSH
        executors from the demo are stripped so both roles run in this process on the GPU
        runner. The ``gpu_steane_launcher`` symbol lives inside
        ``libcatalyst_transport_memcpy_gpu_coprocessor.so`` (via the static
        ``catalyst_transport_coproc_gpu`` lib), so ``CoprocessorFunction`` carries no
        ``lib_path``; the runtime resolves the symbol after dlopen of the backend .so.

        Skipped by ``gpu_triton_platform`` on runners without a GPU; executes end-to-end on
        the check-transport workflow.
        """
        # Both are gates only: one for GPU + Triton driver presence, one for the HIP-built
        # backend library. Neither value is consumed here.
        del gpu_triton_platform, gpu_transport_backend
        ctrl = qp.Controller(
            name="cpu-controller",
            device=qp.device("null.qubit", wires=3),
        )
        coproc = qp.Coprocessor(
            name="gpu-coproc",
            coprocessor_fn=qp.CoprocessorFunction("gpu_steane_launcher"),
            hardware="gpu",
        )
        dev = qp.Backline(
            controller=ctrl, coprocessors=[coproc], transport="memcpy", qec_code="steane"
        )

        @qjit(capture=True)
        @qp.set_shots(1)
        @qp.qnode(dev, mcm_method="one-shot")
        def ghz():
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            qp.CNOT([1, 2])
            return qp.sample([qp.measure(0), qp.measure(1), qp.measure(2)])

        ir = ghz.mlir
        assert "catalyst.backline" in ir
        assert 'transport = "memcpy"' in ir
        assert 'symbol = "gpu_steane_launcher"' in ir
        assert "libcatalyst_transport_memcpy_gpu_coprocessor.so" in ir
        for pass_name, _ in _qec_pass_specs("steane"):
            assert pass_name in ir, f"{pass_name} missing from the scheduled pipeline"

        samples = np.asarray(ghz())
        # qp.sample keeps the shots axis explicit: shots=1 with 3 measurements -> (1, 3).
        assert samples.shape == (1, 3), f"expected shape (1, 3), got {samples.shape}"

    def test_cpu_controller_to_gpu_coproc_triton_css_bp(
        self, use_capture, gpu_triton_platform, gpu_transport_backend
    ):
        """CSS BP decoder built via Triton, adapted from demo 2 to a local memcpy placement.

        Mirrors ``demos/demo_2_remote_cpu_to_remote_gpu_triton.py``: X- and Z-type parity checks
        of the [[13,1,3]] hypergraph-product code fed to ``qp.backline.css_bp_decoder`` to
        produce a Triton-compiled coprocessor library, wired into the QNode. Remote SSH
        executors from the demo are replaced with a local memcpy backend so both roles run in
        this process on the GPU runner, and the QNode is executed.

        The decoder is Triton-generated rather than built into the runtime, which is what this
        case covers that its siblings do not: codegen for the detected ``cuda:<cc>:<warp>``
        platform, the [[13,1,3]] hypergraph-product lowering, and the GPU transport backend
        loading the generated ``.so`` to run the decode round.
        """
        platform = gpu_triton_platform
        del gpu_transport_backend  # gate only: the built backend library must exist to execute

        n_data = 13
        aux = n_data
        Hx = np.array(
            [
                [1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0],
                [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1],
                [0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1],
            ]
        )
        Hz = np.array(
            [
                [1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0],
                [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1],
                [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
            ]
        )

        try:
            decoder = qp.backline.css_bp_decoder(
                Hx, Hz, postprocess="osd", num_iters=1, prob=0.1, platform=platform
            )
        except ImportError as exc:
            pytest.skip(f"Triton css_bp_decoder build unavailable: {exc}")

        ctrl = qp.Controller(
            name="cpu-controller",
            device=qp.device("null.qubit", wires=n_data + 1),
        )
        coproc = qp.Coprocessor(
            name="gpu-coproc",
            coprocessor_fn=decoder,
            hardware="gpu",
        )
        dev = qp.Backline(controller=ctrl, coprocessors=[coproc], transport="memcpy")

        @qjit(capture=True)
        @qp.set_shots(1)
        @qp.qnode(dev, mcm_method="one-shot")
        def circuit():
            qp.Hadamard(0)
            z_syndrome = []
            for row in Hz:
                for q in np.flatnonzero(row):
                    qp.CNOT(wires=[int(q), aux])
                z_syndrome.append(qp.measure(aux, reset=True))
            x_syndrome = []
            for row in Hx:
                qp.Hadamard(wires=aux)
                for q in np.flatnonzero(row):
                    qp.CNOT(wires=[aux, int(q)])
                qp.Hadamard(wires=aux)
                x_syndrome.append(qp.measure(aux, reset=True))
            correction_z = qp.backline.decode(x_syndrome, decoder_id=0)
            correction_x = qp.backline.decode(z_syndrome, decoder_id=1)
            for q in range(n_data):
                qp.cond(correction_x[q], qp.X)(wires=q)
                qp.cond(correction_z[q], qp.Z)(wires=q)
            return qp.sample([qp.measure(q) for q in range(n_data)])

        ir = circuit.mlir
        assert "catalyst.backline" in ir
        assert 'transport = "memcpy"' in ir
        assert "libcatalyst_transport_memcpy_controller.so" in ir
        assert "libcatalyst_transport_memcpy_gpu_coprocessor.so" in ir
        assert decoder.symbol_name in ir
        # Only the symbol, as above: writing the path into backend_lib would displace the
        # transport plugin.
        assert decoder.lib_path is not None and Path(decoder.lib_path).exists()

        samples = np.asarray(circuit())
        # qp.sample keeps the shots axis explicit: shots=1 with 13 measurements -> (1, 13).
        assert samples.shape == (1, n_data), f"expected shape (1, {n_data}), got {samples.shape}"


def test_placement_behind_a_wrapper_is_found(use_capture):
    """A placement reaches the module even when qjit was applied to a wrapper, not the QNode.
    The transport passes locate it by role rather than by matching a triple or address, which now
    come only from the node's executor."""
    ctrl = qp.Controller(
        device=qp.device("null.qubit", wires=2),
        name="ctrl",
        executor=_Attached(),
        init_args={"backend_lib": "backend.so", "config": "cfg"},
    )
    dev = qp.Backline(controller=ctrl, coprocessors=[_coproc("cop0")], transport="rdma")

    @qp.qnode(dev)
    def circuit():
        qp.Hadamard(0)
        return qp.probs()

    @qjit(target="mlir", capture=True)
    def workflow():
        return 2.0 * circuit()

    ir = workflow.mlir
    assert "module @workflow" in ir  # the wrapper is the root module
    assert "catalyst.backline" in ir
    assert 'transport = "rdma"' in ir
    assert 'symbol = "coproc_fn"' in ir  # the whole placement, coprocessor included


def test_qec_pass_names_match_the_transforms_that_provide_them():
    """The scheduled names must match the passes' own, since they are written out literally."""
    from catalyst.python_interface.transforms.qecl import (
        convert_quantum_to_qecl_pass,
        inject_noise_to_qecl_pass,
    )
    from catalyst.python_interface.transforms.qecp import (
        convert_qecl_to_qecp_pass,
        convert_qecp_to_quantum_pass,
    )

    scheduled = [name for name, _ in _qec_pass_specs("steane")]
    assert scheduled == [
        "symbol-dce",  # a built-in MLIR pass, with no transform of its own
        convert_quantum_to_qecl_pass.pass_name,
        "symbol-dce",
        inject_noise_to_qecl_pass.pass_name,
        convert_qecl_to_qecp_pass.pass_name,
        convert_qecp_to_quantum_pass.pass_name,
    ]


def test_qec_encoding_reaches_a_qnode_behind_a_wrapper(use_capture):
    """A placement's qec_code encodes the QNode even when qjit was applied to a wrapper."""
    dev = qp.Backline(
        controller=_controller(),
        coprocessors=[_coproc("cop0")],
        transport="rdma",
        qec_code="steane",
    )

    @qp.qnode(dev)
    def circuit():
        qp.Hadamard(0)
        return qp.probs()

    @qjit(target="mlir", capture=True)
    def workflow():
        return 2.0 * circuit()

    ir = workflow.mlir
    for name, _ in _qec_pass_specs("steane"):
        assert name in ir, f"{name} missing from the scheduled pipeline"


def test_remote_controller_behind_a_wrapper_is_still_tagged(use_capture):
    """A remote controller called through a wrapper still gets its module tagged by role."""
    ctrl = qp.Controller(
        device=qp.device("null.qubit", wires=2),
        name="ctrl",
        remote=True,
        executor_options={"address": "ctrl:1"},
        init_args={"backend_lib": "backend.so", "config": "cfg"},
    )
    dev = qp.Backline(controller=ctrl, transport="rdma")

    @qp.qnode(dev)
    def circuit():
        qp.Hadamard(0)
        return qp.probs()

    @qjit(target="mlir", capture=True)
    def workflow():
        return 2.0 * circuit()

    assert 'catalyst.backline_role = "controller"' in workflow.mlir


def test_two_qnodes_over_one_placement_are_accepted(use_capture):
    """Two QNodes sharing a device carry one placement between them, not one each."""
    dev = qp.Backline(controller=_controller(), coprocessors=[_coproc("cop0")], transport="rdma")

    @qp.qnode(dev)
    def circuit_a():
        qp.Hadamard(0)
        return qp.probs()

    @qp.qnode(dev)
    def circuit_b():
        qp.CNOT([0, 1])
        return qp.probs()

    @qjit(target="mlir", capture=True)
    def workflow():
        return circuit_a() + circuit_b()

    ir = workflow.mlir
    assert "module @workflow" in ir
    assert ir.count("catalyst.backline = #transport.backline") == 1


def test_two_placements_in_one_program_are_rejected(use_capture):
    """A compiled program carries one placement, so two distinct ones cannot be expressed."""
    dev_a = qp.Backline(controller=_controller(), transport="rdma")
    dev_b = qp.Backline(controller=_controller(), transport="rdma")

    @qp.qnode(dev_a)
    def circuit_a():
        qp.Hadamard(0)
        return qp.probs()

    @qp.qnode(dev_b)
    def circuit_b():
        qp.Hadamard(0)
        return qp.probs()

    @qjit(target="mlir", capture=True)
    def workflow():
        return circuit_a() + circuit_b()

    with pytest.raises(CompileError, match="2 different backline placements"):
        workflow.aot_compile()


@pytest.fixture
def fake_lib_dir(tmp_path, monkeypatch):
    """Stand in for the built runtime lib dir, laid out as a bare ``cmake`` build.

    That build mirrors the source tree under ``<RUNTIME_LIB_DIR>/transport/<transport>/``.
    Entries are paths relative to that ``transport`` directory. See :func:`flat_lib_dir` for the
    layout ``make -C runtime`` produces.
    """
    monkeypatch.setattr("catalyst.backline.get_lib_path", lambda *_: str(tmp_path))
    # Searched ahead of the in-tree lib dir, so an ambient value shadows this fixture; the tests
    # that want it set it themselves.
    monkeypatch.delenv("CATALYST_TRANSPORT_PATH", raising=False)

    def make(*entries):
        for e in entries:
            path = tmp_path / "transport" / e
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
        return tmp_path

    return make


@pytest.fixture
def flat_lib_dir(tmp_path, monkeypatch):
    """Stand in for the built runtime lib dir as ``make -C runtime`` lays it out.

    That build passes ``CMAKE_LIBRARY_OUTPUT_DIRECTORY``, which puts every library flat in
    ``<RUNTIME_LIB_DIR>``, so entries are bare library names.
    """
    monkeypatch.setattr("catalyst.backline.get_lib_path", lambda *_: str(tmp_path))
    # Would shadow this fixture if left set; see :func:`fake_lib_dir`.
    monkeypatch.delenv("CATALYST_TRANSPORT_PATH", raising=False)

    def make(*entries):
        for e in entries:
            (tmp_path / e).write_bytes(b"")
        return tmp_path

    return make


class TestBackendResolution:
    """Transport and node hardware select a Catalyst backend library."""

    @pytest.mark.parametrize(
        ("transport", "hardware", "expected"),
        [
            ("rdma", "cpu", "cpu_verbs"),
            ("rdma", "gpu", "gpu_verbs"),
            ("rdma", "fpga", "hwhs"),
            ("memcpy", "cpu", "memcpy"),
            ("memcpy", "gpu", "memcpy_gpu"),
        ],
    )
    def test_transport_and_hardware_select_backend(self, transport, hardware, expected):
        """Concrete backend names remain a Catalyst implementation detail."""
        assert _resolve_backend(transport, hardware) == expected

    def test_unsupported_transport_hardware_pair_is_rejected(self):
        """A transport must have an implementation for the requested hardware."""
        with pytest.raises(ValueError, match="transport='memcpy', hardware='fpga'"):
            _resolve_backend("memcpy", "fpga")

    def test_nested_cmake_backend_is_found(self, fake_lib_dir):
        """A bare CMake build nests RDMA backends below the transport directory."""
        fake_lib_dir(
            "rdma/cpu_verbs/libcatalyst_transport_cpu_verbs_controller.so",
            "rdma/cpu_verbs/libcatalyst_transport_cpu_verbs_coprocessor.so",
        )
        assert _resolve_backend_lib("rdma", "cpu", "controller", False).endswith(
            "transport/rdma/cpu_verbs/libcatalyst_transport_cpu_verbs_controller.so"
        )
        assert _resolve_backend_lib("rdma", "cpu", "coprocessor", False).endswith(
            "transport/rdma/cpu_verbs/libcatalyst_transport_cpu_verbs_coprocessor.so"
        )

    def test_memcpy_backends_share_transport_directory(self, fake_lib_dir):
        """CPU and GPU memcpy libraries are emitted from the same CMake directory."""
        fake_lib_dir(
            "memcpy/libcatalyst_transport_memcpy_controller.so",
            "memcpy/libcatalyst_transport_memcpy_gpu_coprocessor.so",
        )
        assert _resolve_backend_lib("memcpy", "cpu", "controller", False).endswith(
            "transport/memcpy/libcatalyst_transport_memcpy_controller.so"
        )
        assert _resolve_backend_lib("memcpy", "gpu", "coprocessor", False).endswith(
            "transport/memcpy/libcatalyst_transport_memcpy_gpu_coprocessor.so"
        )

    def test_flat_lib_dir_is_searched(self, flat_lib_dir):
        """``make -C runtime`` passes ``CMAKE_LIBRARY_OUTPUT_DIRECTORY``, flattening the lib dir.

        That is the layout a released or ``make``-built tree has, so it must resolve without the
        ``transport/<transport>/[<backend>/]`` nesting a bare ``cmake`` build produces.
        """
        root = flat_lib_dir("libcatalyst_transport_cpu_verbs_controller.so")
        assert _resolve_backend_lib("rdma", "cpu", "controller", False) == str(
            root / "libcatalyst_transport_cpu_verbs_controller.so"
        )

    def test_remote_node_gets_the_bare_filename(self, fake_lib_dir):
        """A remote node loads from its deployed bundle, so it is given a name, not a local path."""
        fake_lib_dir("rdma/cpu_verbs/libcatalyst_transport_cpu_verbs_coprocessor.so")
        assert (
            _resolve_backend_lib("rdma", "cpu", "coprocessor", True)
            == "libcatalyst_transport_cpu_verbs_coprocessor.so"
        )

    def test_remote_node_does_not_probe_this_machine(self, fake_lib_dir):
        """A remote backend need not exist here: the bundle it loads from is on the other machine.

        The FPGA's ``hwhs`` library is built for aarch64 and lives only on the board, so probing
        the host would test the wrong filesystem and reject a valid placement.
        """
        fake_lib_dir()  # nothing built locally
        assert (
            _resolve_backend_lib("rdma", "fpga", "controller", True)
            == "libcatalyst_transport_hwhs_controller.so"
        )

    def test_out_of_tree_backend_via_search_path(self, tmp_path, monkeypatch):
        """CATALYST_TRANSPORT_PATH lets a backend built outside the tree resolve.

        Entries are searched directly, so an out-of-tree build needs no particular directory layout.
        """
        outside = tmp_path / "rdma_dev-build"
        outside.mkdir()
        (outside / "libcatalyst_transport_hwhs_controller.so").write_bytes(b"")
        monkeypatch.setattr("catalyst.backline.get_lib_path", lambda *_: str(tmp_path / "empty"))
        monkeypatch.setenv("CATALYST_TRANSPORT_PATH", str(outside))
        assert _resolve_backend_lib("rdma", "fpga", "controller", False) == str(
            outside / "libcatalyst_transport_hwhs_controller.so"
        )

    def test_search_path_takes_precedence_over_in_tree(self, tmp_path, monkeypatch, fake_lib_dir):
        """An override entry wins, so a local build can shadow an installed backend."""
        fake_lib_dir("rdma/cpu_verbs/libcatalyst_transport_cpu_verbs_controller.so")
        outside = tmp_path / "override"
        outside.mkdir()
        pinned = outside / "libcatalyst_transport_cpu_verbs_controller.so"
        pinned.write_bytes(b"")
        monkeypatch.setenv("CATALYST_TRANSPORT_PATH", str(outside))
        assert _resolve_backend_lib("rdma", "cpu", "controller", False) == str(pinned)

    def test_missing_backend_names_every_directory_searched(self, fake_lib_dir, monkeypatch):
        """The error is actionable: what was looked for, where, and how to fix it."""
        fake_lib_dir("rdma/cpu_verbs/libcatalyst_transport_cpu_verbs_coprocessor.so")
        monkeypatch.setenv("CATALYST_TRANSPORT_PATH", "/opt/nowhere")
        with pytest.raises(ValueError, match="no transport backend library") as e:
            _resolve_backend_lib("rdma", "gpu", "coprocessor", False)
        msg = str(e.value)
        assert "libcatalyst_transport_gpu_verbs_coprocessor.so" in msg
        assert "/opt/nowhere" in msg
        assert "ENABLE_TRANSPORT=ON" in msg
        assert "CATALYST_TRANSPORT_PATH" in msg

    def test_role_mismatch_fails_before_dlopen(self, fake_lib_dir):
        """gpu_verbs ships no controller library, so a controller lookup fails here."""
        fake_lib_dir("rdma/gpu_verbs/libcatalyst_transport_gpu_verbs_coprocessor.so")
        with pytest.raises(ValueError, match="role='controller'"):
            _resolve_backend_lib("rdma", "gpu", "controller", False)

    def test_hardware_populates_backend_lib_per_role(self, fake_lib_dir):
        """Each node's hardware resolves with the placement transport and its own role.

        The shared fixtures pin an explicit ``backend_lib``, which would take precedence, so these
        nodes are built without one.
        """
        fake_lib_dir(
            "rdma/cpu_verbs/libcatalyst_transport_cpu_verbs_controller.so",
            "rdma/gpu_verbs/libcatalyst_transport_gpu_verbs_coprocessor.so",
        )
        ctrl = qp.Controller(device=qp.device("null.qubit", wires=2), name="ctrl", hardware="cpu")
        cop = qp.Coprocessor(
            name="cop0",
            endpoint=qp.Endpoint("127.0.0.1", 18590),
            coprocessor_fn="coproc_fn",
            hardware="gpu",
        )
        d = serialize_backline(
            qp.Backline(controller=ctrl, coprocessors=[cop], transport="rdma").placement
        )
        assert d["controller"]["backend_lib"].endswith("_cpu_verbs_controller.so")
        assert d["coprocessors"][0]["backend_lib"].endswith("_gpu_verbs_coprocessor.so")

    def test_memcpy_cpu_to_cpu_backend_libs(self, fake_lib_dir):
        """A CPU controller paired with a CPU coprocessor over ``memcpy``."""
        fake_lib_dir(
            "memcpy/libcatalyst_transport_memcpy_controller.so",
            "memcpy/libcatalyst_transport_memcpy_coprocessor.so",
        )
        ctrl = qp.Controller(device=qp.device("null.qubit", wires=2), name="ctrl", hardware="cpu")
        cop = qp.Coprocessor(
            name="cop0",
            endpoint=qp.Endpoint("127.0.0.1", 18590),
            coprocessor_fn="coproc_fn",
            hardware="cpu",
        )
        d = serialize_backline(
            qp.Backline(controller=ctrl, coprocessors=[cop], transport="memcpy").placement
        )
        assert d["transport"] == "memcpy"
        assert d["controller"]["backend_lib"].endswith("_memcpy_controller.so")
        assert d["coprocessors"][0]["backend_lib"].endswith("_memcpy_coprocessor.so")

    def test_memcpy_cpu_to_gpu_backend_libs(self, fake_lib_dir):
        """A CPU controller paired with a GPU coprocessor over ``memcpy``."""
        fake_lib_dir(
            "memcpy/libcatalyst_transport_memcpy_controller.so",
            "memcpy/libcatalyst_transport_memcpy_gpu_coprocessor.so",
        )
        ctrl = qp.Controller(device=qp.device("null.qubit", wires=2), name="ctrl", hardware="cpu")
        cop = qp.Coprocessor(
            name="cop0",
            endpoint=qp.Endpoint("127.0.0.1", 18590),
            coprocessor_fn="coproc_fn",
            hardware="gpu",
        )
        d = serialize_backline(
            qp.Backline(controller=ctrl, coprocessors=[cop], transport="memcpy").placement
        )
        assert d["transport"] == "memcpy"
        assert d["controller"]["backend_lib"].endswith("_memcpy_controller.so")
        assert d["coprocessors"][0]["backend_lib"].endswith("_memcpy_gpu_coprocessor.so")

    def test_explicit_backend_lib_bypasses_builtin_mapping(self):
        """An explicit backend library supports out-of-tree transport/hardware combinations."""
        ctrl = qp.Controller(
            device=qp.device("null.qubit", wires=2),
            name="ctrl",
            hardware="fpga",
            init_args={"backend_lib": "/opt/explicit.so"},
        )
        d = serialize_backline(
            qp.Backline(controller=ctrl, transport=Transport("custom")).placement
        )
        assert d["controller"]["backend_lib"] == "/opt/explicit.so"

    def test_default_cpu_hardware_selects_backend(self, fake_lib_dir):
        """Omitting hardware selects the CPU backend."""
        fake_lib_dir(
            "rdma/cpu_verbs/libcatalyst_transport_cpu_verbs_controller.so",
            "rdma/cpu_verbs/libcatalyst_transport_cpu_verbs_coprocessor.so",
        )
        ctrl = qp.Controller(device=qp.device("null.qubit", wires=2), name="ctrl")
        cop = qp.Coprocessor(
            name="cop0", endpoint=qp.Endpoint("127.0.0.1", 18590), coprocessor_fn="coproc_fn"
        )
        d = serialize_backline(
            qp.Backline(controller=ctrl, coprocessors=[cop], transport="rdma").placement
        )
        assert d["controller"]["backend_lib"].endswith("_cpu_verbs_controller.so")

    def test_a_placement_without_coprocessors(self, fake_lib_dir):
        """A lone controller opens no transport session, so it needs no transport backend."""
        fake_lib_dir()  # nothing built
        ctrl = qp.Controller(device=qp.device("null.qubit", wires=2), name="ctrl", hardware="cpu")
        d = serialize_backline(qp.Backline(controller=ctrl, transport="rdma").placement)
        assert "backend_lib" not in d["controller"]

    def test_an_explicit_backend_lib_without_coprocessors(self):
        """An explicit backend library survives even when nothing would load it."""
        ctrl = qp.Controller(
            device=qp.device("null.qubit", wires=2),
            name="ctrl",
            hardware="cpu",
            init_args={"backend_lib": "chosen.so"},
        )
        d = serialize_backline(qp.Backline(controller=ctrl, transport="rdma").placement)
        assert d["controller"]["backend_lib"] == "chosen.so"


@pytest.fixture
def no_launch():
    """Keep ``_realize_executor`` from deploying."""
    with mock.patch.object(Executor, "launch", autospec=True) as launch:
        yield launch


class TestExecutorRealization:
    """``executor_options`` on a node becomes a launched ``catalyst.Executor``.

    These use an attach-only executor (an ``address`` with neither ``local`` nor ``host``), whose
    ``launch()`` short-circuits without spawning a process — so the whole path is exercised without
    needing the ``catalyst-executor`` binary.
    """

    def test_no_options_launches_nothing(self):
        """``executor_options=None`` means no executor was requested."""
        node = _controller()
        assert node.executor_options is None
        assert _realize_executor(node) is None
        assert node.executor is None

    def test_options_produce_an_executor_with_an_address(self):
        """The executor is built and committed to its address; the frozen node is left alone."""
        node = _controller(
            executor_options={"address": "10.0.0.9:1373", "triple": "aarch64-unknown-linux-gnu"}
        )
        ex = _realize_executor(node)
        assert ex is not None
        assert ex.address == "10.0.0.9:1373"
        assert ex.triple == "aarch64-unknown-linux-gnu"
        assert node.executor is None

    @pytest.mark.parametrize("options", [{"address": "10.0.0.9:1373"}, {}])
    def test_realization_is_idempotent(self, options, no_launch):
        """A second call returns the same executor rather than building another. With ``{}`` a
        second build would pick a different free port, so the address must not move either."""
        node = _controller(executor_options=options)
        first = _realize_executor(node)
        assert _realize_executor(node) is first
        assert node_executor(node) is first
        assert first.address == _realize_executor(node).address
        no_launch.assert_not_called()

    def test_an_executor_with_no_predictable_address_is_rejected(self):
        """Should an executor fail to commit to an address, compiling fails rather than carrying
        none."""
        node = _controller(executor_options={"address": "10.0.0.9:1373"})
        with mock.patch.object(Executor, "resolve", autospec=True, return_value=None):
            with pytest.raises(CompileError, match="nowhere to dispatch"):
                _realize_executor(node)

    def test_node_name_seeds_the_executor_name(self):
        """The node's name names the executor."""

    @pytest.mark.parametrize("options", [{}, {"triple": "aarch64-unknown-linux-gnu"}])
    def test_options_naming_no_location_run_on_this_machine(self, options):
        """Options naming neither a host nor an address ask for a subprocess here."""
        node = _controller(executor_options=options)
        with mock.patch.object(Executor, "launch", autospec=True) as launch:
            ex = _realize_executor(node)
        assert node.remote is False
        assert ex.host is None
        assert ex.address.startswith("127.0.0.1:")  # a port is picked now
        launch.assert_not_called()  # and the launch waits until the program runs

    def test_a_remote_node_without_an_executor_is_rejected(self):
        """Another machine is reached by dispatching to an executor deployed there."""
        node = _controller(remote=True)
        with pytest.raises(CompileError, match="remote but was given no executor"):
            _realize_executor(node)

    def test_an_ssh_executor_on_a_node_that_is_not_remote_is_rejected(self):
        """``host`` deploys over ssh, so the node's libraries come from that machine, not this one."""
        node = _controller(executor_options={"host": "192.0.2.10", "port": 7810})
        with pytest.raises(CompileError, match="not remote but its executor is deployed to host"):
            _realize_executor(node)

    def test_a_remote_node_whose_executor_names_no_machine_is_rejected(self):
        """Options naming neither host nor address ask for a subprocess of this process."""
        node = _controller(remote=True, executor_options={"port": 7810})
        with pytest.raises(CompileError, match="neither a 'host' .* nor an 'address'"):
            _realize_executor(node)

    def test_a_controllers_device_runtime_is_implied(self):
        """A controller dispatches a QNode, so it needs its device's runtime, which the compiled
        program would otherwise name by the compiling host's own absolute path. A remote node names
        it by filename, the deployed bundle supplying the file."""
        node = _controller(remote=True, executor_options={"host": "192.0.2.10", "port": 7810})
        plugins = _realize_executor(node)._cfg.plugins  # pylint: disable=protected-access
        assert plugins[-1] == "librtd_null_qubit.so"

    def test_a_remote_nodes_device_runtime_drops_this_platforms_extension(self, no_launch):
        """A node on another machine is Linux and loads the runtime from its deployed bundle, so a
        macOS host's ``.dylib`` would not name the file there."""
        node = _controller(remote=True, executor_options={"host": "h", "port": 1})
        info = extract_backend_info(node.device)
        macos = BackendInfo(
            info.device_name, info.c_interface_name, "/opt/lib/librtd_null_qubit.dylib", info.kwargs
        )
        with mock.patch("catalyst.device.qjit_device.extract_backend_info", return_value=macos):
            plugins = _realize_executor(node)._cfg.plugins  # pylint: disable=protected-access
        assert plugins[-1] == "librtd_null_qubit.so"

    def test_a_dispatched_controller_names_its_runtime_by_filename(self):
        """A program carrying this installation's path opens it on the far machine and fails."""
        dev = qp.Backline(controller=_controller(remote=True), transport="rdma")
        info = extract_backend_info(dev)
        assert remote_device_lib(dev, info.lpath) == "librtd_null_qubit.so"
        assert _get_device_kwargs(dev)["rtd_lib"] == "librtd_null_qubit.so"

    def test_a_controller_in_this_process_keeps_its_full_path(self):
        """Nothing was deployed, so the path into this installation is what resolves."""
        dev = qp.Backline(controller=_controller(), transport="rdma")
        info = extract_backend_info(dev)
        assert remote_device_lib(dev, info.lpath) is None
        assert _get_device_kwargs(dev)["rtd_lib"] == info.lpath

    def test_a_device_with_no_placement_is_left_alone(self):
        """Only a backline placement implies a remote node, so every other device is untouched."""
        plain = qp.device("null.qubit", wires=1)
        assert remote_device_lib(plain, "/opt/lib/librtd_null_qubit.so") is None

    def test_a_dispatched_runtime_is_named_with_a_linux_extension(self):
        """A node on another machine is Linux, so a macOS host's .dylib is not what it asks for."""
        dev = qp.Backline(controller=_controller(remote=True), transport="rdma")
        assert remote_device_lib(dev, "/opt/lib/librtd_null_qubit.dylib") == "librtd_null_qubit.so"

    def test_a_remote_controllers_device_runtime_is_not_carried(self, no_launch):
        """A node of another architecture needs the copy cross-built for its own bundle.

        Sending this host's would land the wrong architecture in its workspace under that filename,
        displacing the right one.
        """
        node = _controller(remote=True, executor_options={"host": "192.0.2.10", "port": 7810})
        cfg = _realize_executor(node)._cfg  # pylint: disable=protected-access
        assert cfg.plugins[-1] == "librtd_null_qubit.so"
        assert not cfg.deploy

    def test_a_dispatched_coprocessor_carries_its_function_library(self, tmp_path):
        """A decoder built for this run is not in the target's bundle, so it travels and is opened."""
        lib = tmp_path / "libdecoder.so"
        lib.write_bytes(b"\x7fELF")
        fn = qp.CoprocessorFunction("_persistent_decoder_kernel_abc", lib_path=str(lib))
        node = _coproc(
            "cop0", fn=fn, remote=True, executor_options={"host": "192.0.2.11", "port": 7813}
        )
        cfg = _realize_executor(node)._cfg  # pylint: disable=protected-access
        assert cfg.plugins[-1] == "libdecoder.so"  # by filename: resolves against the workspace
        assert cfg.deploy == [str(lib)]  # and the file is carried there

    def test_a_coprocessor_on_this_machine_deploys_nothing(self, no_launch):
        """Its library is already reachable, so the full path is enough and nothing travels."""
        fn = qp.CoprocessorFunction("fn", lib_path="/opt/libdecode.so")
        node = _coproc("cop0", fn=fn, executor_options={})
        cfg = _realize_executor(node)._cfg  # pylint: disable=protected-access
        assert cfg.plugins[-1] == "/opt/libdecode.so"
        assert not cfg.deploy

    def test_a_coprocessor_gets_no_device_runtime(self, no_launch):
        """Only a controller dispatches a QNode, so only it needs a device runtime."""
        node = _coproc("cop0", remote=True, executor_options={"host": "h", "port": 7812})
        plugins = _realize_executor(node)._cfg.plugins  # pylint: disable=protected-access
        assert plugins == list(_EXECUTOR_RUNTIME_PLUGINS)

    def test_plugins_the_node_named_keep_their_place(self, no_launch):
        """A runtime library the node names itself keeps the position it gave it rather than being
        added a second time, and the device runtime still lands last."""
        node = _controller(
            remote=True,
            executor_options={"host": "h", "port": 1, "plugins": ["libsteane.so", "librt_capi.so"]},
        )
        plugins = _realize_executor(node)._cfg.plugins  # pylint: disable=protected-access
        assert plugins.index("libsteane.so") < plugins.index("librt_capi.so")  # order kept
        assert plugins.count("librt_capi.so") == 1
        assert plugins[-1] == "librtd_null_qubit.so"

    def test_a_node_on_this_machine_gets_full_library_paths(self, no_launch):
        """Its libraries come from this installation, so a filename alone would not resolve, and the
        device runtime keeps this platform's extension rather than a remote node's ``.so``."""
        ext = "dylib" if platform.system() == "Darwin" else "so"
        node = _controller(executor_options={})
        plugins = _realize_executor(node)._cfg.plugins  # pylint: disable=protected-access
        assert all(p.startswith("/") for p in plugins)
        assert [p.rsplit("/", 1)[-1] for p in plugins][-1] == f"librtd_null_qubit.{ext}"

    def test_an_attached_executor_is_taken_at_the_nodes_word(self):
        """An ``address`` may name either machine, so ``remote`` is not second-guessed for it."""
        for remote in (True, False):
            node = _controller(remote=remote, executor_options={"address": "10.0.0.9:1373"})
            assert _realize_executor(node).address == "10.0.0.9:1373"

    def test_a_host_without_a_port_is_rejected(self):
        """An ssh deployment must pin its port, so compiling never has to reach the host."""
        node = _controller(remote=True, executor_options={"host": "192.0.2.10", "user": "me"})
        with pytest.raises(CompileError, match=r"host='192\.0\.2\.10' without a port"):
            _realize_executor(node)

    def test_a_host_with_a_port_defers_its_deployment(self):
        """A pinned port makes the address predictable, so compiling costs no ssh."""
        node = _controller(
            remote=True, executor_options={"host": "192.0.2.10", "user": "me", "port": 7810}
        )
        with mock.patch.object(Executor, "launch", autospec=True) as launch:
            ex = _realize_executor(node)
        assert ex.address == "127.0.0.1:7810"  # the local end of the ssh tunnel
        launch.assert_not_called()

    def test_name_seeds_the_executor_name(self):
        """The node's name names the executor, which uses it for its logs."""
        node = _controller(executor_options={"address": "10.0.0.9:1373"})
        assert _realize_executor(node).name == "ctrl"

    def test_a_preset_executor_is_returned_untouched(self):
        """Setting ``executor`` directly attaches an already-launched one; options are ignored."""

        class _Ex:
            address = "attached:1"
            triple = "x86_64-unknown-linux-gnu"

            def launch(self):
                return self

        ex = _Ex()
        node = _controller(executor=ex, executor_options={"address": "ignored:2"})
        assert _realize_executor(node) is ex

    def test_an_executor_missing_the_shape_is_rejected(self):
        """An object that cannot say where it serves, or be launched, is refused while compiling."""

        class _NoLaunch:
            address = "attached:1"

        node = _controller(executor=_NoLaunch())
        with pytest.raises(CompileError, match=r"missing \['launch'\]"):
            _realize_executor(node)

    def test_launch_executors_walks_every_node(self):
        """``launch_executors`` covers the controller and each coprocessor."""
        ctrl = _controller(executor_options={"address": "ctrl:1"})
        cop = _coproc("cop0", executor_options={"address": "cop:2"})
        dev = qp.Backline(controller=ctrl, coprocessors=[cop], transport="rdma")
        launch_executors(dev.placement)
        assert node_executor(ctrl).address == "ctrl:1"
        assert node_executor(cop).address == "cop:2"

    def test_executor_address_and_triple_reach_the_serialized_node(self):
        """The launched executor supplies the node's dispatch address and target triple."""
        ctrl = _controller(
            executor_options={"address": "10.0.0.9:1373", "triple": "aarch64-unknown-linux-gnu"},
        )
        dev = qp.Backline(controller=ctrl, transport="rdma")
        launch_executors(dev.placement)
        node = serialize_backline(dev.placement)["controller"]
        assert node["address"] == "10.0.0.9:1373"
        assert node["triple"] == "aarch64-unknown-linux-gnu"

    def test_a_high_oob_port_survives_to_the_ir(self, use_capture):
        """A port above 32767 appears as itself, not as a negative number."""
        cop = _coproc("cop0", oob_port=40000)
        dev = qp.Backline(controller=_controller(), coprocessors=[cop], transport="rdma")

        @qjit(target="mlir", capture=True)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            return qp.probs()

        assert "oob_port = 40000" in circuit.mlir
        assert "-25536" not in circuit.mlir


def test_a_failed_setup_is_torn_down():
    """A setup that fails runs the teardown, which releases what the setup created, such as its
    transport sessions, and the setup's error is the one raised."""
    calls = []

    def failing_setup():
        calls.append("setup")
        raise RuntimeError("setup failed")

    def failing_teardown():
        calls.append("teardown")
        raise RuntimeError("teardown failed")

    with pytest.raises(RuntimeError, match="setup failed"):
        compiled_functions._run_setup(failing_setup, failing_teardown)
    assert calls == ["setup", "teardown"]


def test_a_setup_that_succeeds_is_not_torn_down():
    """The teardown runs only after a setup that fails."""
    calls = []
    compiled_functions._run_setup(lambda: calls.append("setup"), lambda: calls.append("teardown"))
    assert calls == ["setup"]


class TestBackendRegistry:
    """Backends come from a registry that out-of-tree packages extend without a Catalyst change."""

    def test_a_registered_backend_serves_a_new_transport(self, isolated_registry):
        """A transport Catalyst has never heard of resolves once a backend registers for it."""
        register_backend("example_backend", "example", "cpu", ["controller", "coprocessor"])
        assert _resolve_backend("example", "cpu") == "example_backend"
        assert (
            _resolve_backend_lib("example", "cpu", "controller", True)
            == "libcatalyst_transport_example_backend_controller.so"
        )

    def test_backend_transports_lists_every_registered_transport(self, isolated_registry):
        """PennyLane asks for these to accept a transport it has no entry for."""
        assert {"rdma", "memcpy"} <= backend_transports()
        register_backend("example_backend", "example", "cpu", ["controller"])
        assert "example" in backend_transports()

    def test_a_non_default_backend_is_used_only_when_named(self, isolated_registry):
        """fpga_verbs shares rdma/fpga with hwhs, which stays the default."""
        assert _select_backend("rdma", "fpga", "controller").name == "hwhs"
        assert _select_backend("rdma", "fpga", "controller", name="fpga_verbs").name == "fpga_verbs"

    def test_selection_respects_message_sizes(self, isolated_registry):
        """A backend that cannot carry the placement's messages is not picked."""
        with pytest.raises(ValueError, match="carrying 2048 B requests"):
            _select_backend("rdma", "fpga", "controller", in_bytes=2048, out_bytes=8)
        register_backend(
            "wide_verbs",
            "rdma",
            "fpga",
            ["controller"],
            frame_modes=("bl16", "blv"),
            max_payload_bytes=4096,
        )
        assert _select_backend("rdma", "fpga", "controller", 2048, 8).name == "wide_verbs"
        assert _select_backend("memcpy", "cpu", "controller", 4096, 4096).name == "memcpy"

    def test_manifest_on_the_search_path_registers_backends(
        self, isolated_registry, tmp_path, monkeypatch
    ):
        """A manifest beside out-of-tree libraries is read from CATALYST_TRANSPORT_PATH."""
        (tmp_path / "catalyst_transport_backends.json").write_text(
            '[{"name": "toy", "transport": "memcpy", "hardware": "cpu",'
            ' "roles": ["controller"], "default": false}]'
        )
        monkeypatch.setenv("CATALYST_TRANSPORT_PATH", str(tmp_path))
        assert _select_backend("memcpy", "cpu", "controller", name="toy").name == "toy"
        assert _select_backend("memcpy", "cpu", "controller").name == "memcpy"

    def test_entry_points_register_backends(self, isolated_registry, monkeypatch):
        """A pip-installed package declares its backends through an entry point."""
        ep = mock.Mock()
        ep.load.return_value = lambda: [
            {"name": "pkg_verbs", "transport": "pkg", "hardware": "gpu", "roles": ["coprocessor"]}
        ]
        monkeypatch.setattr(
            "catalyst.backline.importlib.metadata.entry_points",
            lambda group: [ep] if group == "catalyst.transport_backends" else [],
        )
        assert _resolve_backend("pkg", "gpu") == "pkg_verbs"

    def test_controller_and_coprocessor_must_share_a_frame_layout(self, isolated_registry):
        """A backend that does not speak the placement's frame layout cannot exchange messages."""
        register_backend("net_ctrl", "net", "cpu", ["controller"], frame_modes=("bl16",))
        register_backend("net_cop", "net", "gpu", ["coprocessor"], frame_modes=("other",))
        dev = qp.Backline(
            controller=_controller(init_args={}),
            coprocessors=[_coproc("cop0", hardware="gpu", init_args={})],
            transport="net",
        )
        with pytest.raises(CompileError, match="'net_cop' carries \\['other'\\] frames"):
            serialize_backline(dev.placement)

    def test_a_backend_name_is_read_but_not_forwarded(self, isolated_registry, flat_lib_dir):
        """``backend=`` picks the backend; the attribute carries only its library."""
        flat_lib_dir("libcatalyst_transport_fpga_verbs_controller.so")
        ctrl = _controller(hardware="fpga", backend="fpga_verbs", init_args={})
        dev = qp.Backline(controller=ctrl, coprocessors=[_coproc("cop0")], transport="rdma")
        node = serialize_backline(dev.placement)["controller"]
        assert node["backend_lib"].endswith("libcatalyst_transport_fpga_verbs_controller.so")
        assert "backend" not in node

    def test_messages_of_up_to_8_bytes_keep_the_16_byte_frame(self, flat_lib_dir):
        """Such placements get no frame entries, so they compile exactly as before."""
        flat_lib_dir(
            "libcatalyst_transport_memcpy_controller.so",
            "libcatalyst_transport_memcpy_coprocessor.so",
        )
        dev = qp.Backline(
            controller=_controller(init_args={}),
            coprocessors=[_coproc("cop0", init_args={})],
            transport="memcpy",
        )
        d = serialize_backline(dev.placement)
        assert "frame" not in d["controller"].get("config", "")
        assert "frame=" not in d["coprocessors"][0]["config"]

    @pytest.mark.parametrize("in_bytes, out_bytes", [(64, 16), (4, 9)])
    def test_larger_messages_select_blv_frames_on_both_ends(
        self, in_bytes, out_bytes, flat_lib_dir
    ):
        """Both ends of a session get the same layout, sized for the larger message."""
        flat_lib_dir(
            "libcatalyst_transport_memcpy_controller.so",
            "libcatalyst_transport_memcpy_coprocessor.so",
        )
        dev = qp.Backline(
            controller=_controller(init_args={}, in_bytes=in_bytes, out_bytes=out_bytes),
            coprocessors=[_coproc("cop0", init_args={})],
            transport="memcpy",
        )
        d = serialize_backline(dev.placement)
        largest = max(in_bytes, out_bytes)
        assert d["controller"]["config"] == f"frame=blv;frame_payload={largest}"
        assert d["coprocessors"][0]["config"].startswith(f"frame=blv;frame_payload={largest};fn.")

    def test_a_backend_carrying_more_than_8_bytes_must_speak_blv(self, isolated_registry):
        """Messages above 8 B travel in BLV frames, so such a backend is refused when registered."""
        with pytest.raises(ValueError, match="'bl16_only' carries messages over 8 B"):
            register_backend("bl16_only", "net", "cpu", ["controller"], max_payload_bytes=None)

    @pytest.mark.parametrize("transport", ["memcpy", "rdma"])
    def test_persistent_gpu_kernels_get_blv_frames(self, transport, flat_lib_dir):
        """A launcher is handed the session's frame layout and refuses one it cannot read at
        launch, so the compiler holds no launcher to 8 B, over memcpy or gpu_verbs."""
        ctrl, cop = (
            ("memcpy", "memcpy_gpu") if transport == "memcpy" else ("cpu_verbs", "gpu_verbs")
        )
        flat_lib_dir(
            f"libcatalyst_transport_{ctrl}_controller.so",
            f"libcatalyst_transport_{cop}_coprocessor.so",
        )
        dev = qp.Backline(
            controller=_controller(init_args={}, in_bytes=64),
            coprocessors=[_coproc("gpu0", fn="gpu_steane_launcher", hardware="gpu")],
            transport=transport,
        )
        d = serialize_backline(dev.placement)
        assert "frame=blv;frame_payload=64" in d["coprocessors"][0]["config"]

    @staticmethod
    def _with_frame(transport, frame, in_bytes=8, controller_frame=None):
        """A placement whose coprocessor's config asks for ``frame``."""
        controller_config = {"config": f"frame={controller_frame}"} if controller_frame else {}
        return qp.Backline(
            controller=_controller(init_args=controller_config, in_bytes=in_bytes),
            coprocessors=[_coproc("cop0", init_args={"config": f"frame={frame}"})],
            transport=transport,
        ).placement

    @pytest.mark.parametrize(
        "transport, lib, frame", [("rdma", "cpu_verbs", "cuqr"), ("memcpy", "memcpy", "blv")]
    )
    def test_a_node_config_can_ask_for_a_frame_layout(self, transport, lib, frame, flat_lib_dir):
        """``frame=`` in one node's config overrides the size-based choice, and every node gets
        it."""
        flat_lib_dir(
            f"libcatalyst_transport_{lib}_controller.so",
            f"libcatalyst_transport_{lib}_coprocessor.so",
        )
        d = serialize_backline(self._with_frame(transport, frame))
        assert d["controller"]["config"] == f"frame={frame};frame_payload=8"
        # The coprocessor asked for the layout itself, so it is not passed to it a second time.
        assert d["coprocessors"][0]["config"].startswith(f"frame={frame};frame_payload=8;")
        assert d["coprocessors"][0]["config"].count("frame=") == 1

    def test_nodes_must_ask_for_the_same_frame_layout(self, flat_lib_dir):
        """Both ends of a session read the same layout, so the nodes cannot disagree."""
        flat_lib_dir(
            "libcatalyst_transport_cpu_verbs_controller.so",
            "libcatalyst_transport_cpu_verbs_coprocessor.so",
        )
        with pytest.raises(CompileError, match="ask for different frames: \\['blv', 'cuqr'\\]"):
            serialize_backline(self._with_frame("rdma", "cuqr", controller_frame="blv"))
        with pytest.raises(CompileError, match="frame must be one of"):
            serialize_backline(self._with_frame("rdma", "cuqrr"))

    def test_cuqr_frames_need_backends_that_carry_them(self, flat_lib_dir):
        """memcpy speaks only Backline's own frames."""
        flat_lib_dir(
            "libcatalyst_transport_memcpy_controller.so",
            "libcatalyst_transport_memcpy_coprocessor.so",
        )
        with pytest.raises(CompileError, match="'memcpy' carries \\['bl16', 'blv'\\] frames"):
            serialize_backline(self._with_frame("memcpy", "cuqr"))

    def test_bl16_frames_cannot_carry_larger_messages(self, flat_lib_dir):
        """A placement asking for the 16 B frame keeps its messages to 8 B."""
        flat_lib_dir(
            "libcatalyst_transport_memcpy_controller.so",
            "libcatalyst_transport_memcpy_coprocessor.so",
        )
        with pytest.raises(CompileError, match="64 B messages do not fit 'bl16' frames"):
            serialize_backline(self._with_frame("memcpy", "bl16", in_bytes=64))

    def test_an_hsb_controller_carries_cuqr_frames_of_up_to_40_bytes(self, flat_lib_dir):
        """hsb_hwhs sends each CUQR request as one 64 B beat, so 40 B of payload each way."""
        flat_lib_dir(
            "libcatalyst_transport_hsb_hwhs_controller.so",
            "libcatalyst_transport_cpu_verbs_coprocessor.so",
        )

        def placement(in_bytes, config="frame=cuqr"):
            return qp.Backline(
                controller=_controller(
                    hardware="fpga",
                    backend="hsb_hwhs",
                    init_args={"config": config},
                    in_bytes=in_bytes,
                ),
                coprocessors=[_coproc("cop0", init_args={"config": "dev=mlx5_0;gid=3;peer=hsb"})],
                transport="rdma",
            ).placement

        d = serialize_backline(placement(40))
        assert d["controller"]["config"].endswith("frame=cuqr;frame_payload=40")
        assert "peer=hsb;frame=cuqr;frame_payload=40" in d["coprocessors"][0]["config"]
        with pytest.raises(ValueError, match="no transport backend"):
            serialize_backline(placement(41))
        with pytest.raises(
            CompileError,
            match="'hsb_hwhs' carries \\['bl16', 'cuqr'\\] frames.*set frame=cuqr .* 16 B messages",
        ):
            serialize_backline(placement(16, config=""))

    def test_the_launcher_abi_version_matches_the_runtime(self):
        """PennyLane reads the Python constant; the runtime enforces the C one."""
        header = Path(__file__).parents[3] / "runtime" / "include" / "TransportABI.h"
        define = "#define CATALYST_COPROCESSOR_LAUNCHER_MIN_ABI_VERSION "
        line = next(l for l in header.read_text().splitlines() if l.startswith(define))
        assert int(line[len(define) :]) == COPROCESSOR_LAUNCHER_ABI_VERSION

    def test_frame_slots_set_on_one_node_reaches_every_node(self, flat_lib_dir):
        """Both ends of a session need the same ring, so the compiler passes the count on."""
        flat_lib_dir(
            "libcatalyst_transport_memcpy_controller.so",
            "libcatalyst_transport_memcpy_coprocessor.so",
        )
        dev = qp.Backline(
            controller=_controller(init_args={}),
            coprocessors=[_coproc("cop0", init_args={"config": "frame_slots=8"})],
            transport="memcpy",
        )
        d = serialize_backline(dev.placement)
        assert d["controller"]["config"] == "frame_slots=8"
        assert "frame_slots=8" in d["coprocessors"][0]["config"]

    @pytest.mark.parametrize(
        "ctrl_config, cop_config, match",
        [
            ("frame_slots=8", "frame_slots=16", "different frame_slots: \\[8, 16\\]"),
            ("frame_slots=12", "", "power of two, not '12'"),
            ("frame_slots=0", "", "power of two, not '0'"),
        ],
    )
    def test_frame_slots_must_be_one_power_of_two(self, ctrl_config, cop_config, match):
        """Every node reads the same ring, whose slot index is the round masked by the count."""
        dev = qp.Backline(
            controller=_controller(init_args={"config": ctrl_config}),
            coprocessors=[_coproc("cop0", init_args={"config": cop_config})],
            transport="memcpy",
        )
        with pytest.raises(CompileError, match=match):
            serialize_backline(dev.placement)

    @pytest.mark.parametrize("slots, ok", [(256, True), (8, False)])
    def test_an_fpga_controller_keeps_256_frame_slots(self, slots, ok, flat_lib_dir):
        """The FPGA controllers are only tested with a ring of 256 slots."""
        flat_lib_dir(
            "libcatalyst_transport_hwhs_controller.so",
            "libcatalyst_transport_cpu_verbs_coprocessor.so",
        )
        dev = qp.Backline(
            controller=_controller(hardware="fpga", init_args={}),
            coprocessors=[_coproc("cop0", init_args={"config": f"frame_slots={slots}"})],
            transport="rdma",
        )
        if ok:
            serialize_backline(dev.placement)
        else:
            with pytest.raises(CompileError, match="'fpga' hardware is only tested with a ring"):
                serialize_backline(dev.placement)

    def test_a_node_config_cannot_size_the_frames(self):
        """The frame size is the compiler's to choose, from the placement's message sizes."""
        dev = qp.Backline(
            controller=_controller(init_args={"config": "frame_payload=64"}),
            coprocessors=[_coproc("cop0", init_args={})],
            transport="memcpy",
        )
        with pytest.raises(CompileError, match="'frame_payload' is reserved"):
            serialize_backline(dev.placement)

    def test_built_in_rows_match_what_the_built_libraries_report(self):
        """The registry and CatalystTransportQueryCaps describe each in-tree backend alike."""

        class Caps(ctypes.Structure):  # CatalystTransportCaps, TransportBackend.h
            _fields_ = [
                ("abi_version", ctypes.c_uint32),
                ("roles", ctypes.c_uint32),
                ("mem_kinds", ctypes.c_uint32),
                ("frame_modes", ctypes.c_uint32),
                ("max_payload_bytes", ctypes.c_uint32),
                ("ordering", ctypes.c_uint32),
                ("name", ctypes.c_char_p),
                ("max_reply_bytes", ctypes.c_uint32),
            ]

        lib_dir = Path(get_lib_path("runtime", "RUNTIME_LIB_DIR"))
        checked = 0
        for backend in _REGISTRY:
            for bit, role in enumerate(("controller", "coprocessor")):
                path = lib_dir / f"libcatalyst_transport_{backend.name}_{role}.so"
                if not path.exists():
                    continue
                query = ctypes.CDLL(str(path)).CatalystTransportQueryCaps
                query.restype = ctypes.POINTER(Caps)
                caps = query().contents
                assert caps.name.decode() == backend.name
                assert (role in backend.roles) == bool(caps.roles & (1 << bit))
                limit = backend.max_payload_bytes
                assert caps.max_payload_bytes == (0xFFFFFFFF if limit is None else limit)
                checked += 1
        if not checked:
            pytest.skip("no transport backend libraries built")
