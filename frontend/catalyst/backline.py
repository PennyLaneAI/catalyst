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

"""Serialize a PennyLane ``Placement`` into the ``catalyst.backline`` module attribute and
build the pipelines that lower it. A node's hardware and the placement transport select the
compiled transport backend.

A placement adds three passes to the compiler's stages: ``inject-transport-session`` emits the
session's bring-up and teardown, ``lower-decode-to-transport`` turns a decode into a transport round
over that session, and ``convert-transport-to-llvm`` lowers the result to runtime calls. A placement
naming a ``qec_code`` also encodes the circuit, which registers the encoding passes and adds
``convert-qecp-to-llvm``. See ``_TRANSPORT_PASSES`` and ``_QEC_LOWERING_PASSES`` for where each is
inserted.

Note: "node" here is a backline participant (a controller or coprocessor), distinct from
:class:`catalyst.Executor`, which deploys the ``catalyst-executor`` process a node may run on.
"""

import ctypes
import dataclasses
import importlib.metadata
import json
import os
import socket
from pathlib import Path
from typing import NamedTuple

import jax
import pennylane2 as qp
from jax.interpreters.mlir import ir
from pennylane2.backline import Node, Placement
from pennylane2.devices import Device

from catalyst.executor import Executor
from catalyst.pipelines import insert_pass_before
from catalyst.utils.exceptions import CompileError
from catalyst.utils.runtime_environment import get_lib_path

# Backend hints forwarded verbatim from a node's ``init_args`` to the attribute node.
_INIT_KEYS = ("backend_lib", "config")


# The largest message the 16 B frame (BL16) carries; anything larger travels in BLV frames.
_BL16_PAYLOAD_BYTES = 8


@dataclasses.dataclass(frozen=True)
class TransportBackend:
    """A transport backend Catalyst can place a node on, and what it supports.

    Its libraries are named ``libcatalyst_transport_<name>_<role>.so``. The runtime checks the same
    capabilities again when it loads one (``CatalystTransportQueryCaps``).

    Args:
        name: The backend name, e.g. ``"cpu_verbs"``.
        transport: The placement transport it implements, e.g. ``"rdma"``.
        hardware: The node hardware it runs on: ``"cpu"``, ``"gpu"`` or ``"fpga"``.
        roles: The roles it provides, ``"controller"`` and/or ``"coprocessor"``.
        frame_modes: The frame layouts it speaks: ``"bl16"``, the 16 B frame, carries messages of up
            to 8 B, and ``"blv"`` larger ones; ``"cuqr"`` is cudaq-realtime's RPC format, which a
            node's config asks for with ``frame=cuqr``. A backend with a larger limit must list
            ``"blv"`` or ``"cuqr"``.
        max_payload_bytes: The largest request it carries per message, ``None`` for no limit.
        max_reply_bytes: The largest reply it carries per message, ``None`` for no limit.
        default: Whether it is picked for its transport and hardware without being named. A node
            names any backend with ``backend=name``.
    """

    name: str
    transport: str
    hardware: str
    roles: tuple[str, ...]
    frame_modes: tuple[str, ...] = ("bl16",)
    max_payload_bytes: int | None = 8
    max_reply_bytes: int | None = 8
    default: bool = True

    def __post_init__(self):
        limits = (self.max_payload_bytes, self.max_reply_bytes)
        if not {"blv", "cuqr"} & set(self.frame_modes) and any(
            limit is None or limit > _BL16_PAYLOAD_BYTES for limit in limits
        ):
            raise ValueError(
                f"transport backend {self.name!r} carries messages over {_BL16_PAYLOAD_BYTES} B, "
                f"which travel in 'blv' or 'cuqr' frames, but its frame_modes are "
                f"{list(self.frame_modes)}"
            )


_REGISTRY: list[TransportBackend] = [
    TransportBackend(
        "cpu_verbs",
        "rdma",
        "cpu",
        ("controller", "coprocessor"),
        frame_modes=("bl16", "blv", "cuqr"),
        max_payload_bytes=None,
        max_reply_bytes=None,
    ),
    TransportBackend(
        "gpu_verbs",
        "rdma",
        "gpu",
        ("coprocessor",),
        frame_modes=("bl16", "blv", "cuqr"),
        max_payload_bytes=None,
        max_reply_bytes=None,
    ),
    TransportBackend("hwhs", "rdma", "fpga", ("controller",)),
    TransportBackend("fpga_verbs", "rdma", "fpga", ("controller",), default=False),
    TransportBackend(
        "hsb_hwhs",
        "rdma",
        "fpga",
        ("controller",),
        frame_modes=("bl16", "cuqr"),
        max_payload_bytes=40,
        max_reply_bytes=40,
        default=False,
    ),
    TransportBackend("balboa_hwhs", "rdma", "fpga", ("controller",), default=False),
    TransportBackend(
        "memcpy",
        "memcpy",
        "cpu",
        ("controller", "coprocessor"),
        frame_modes=("bl16", "blv"),
        max_payload_bytes=None,
        max_reply_bytes=None,
    ),
    TransportBackend(
        "memcpy_gpu",
        "memcpy",
        "gpu",
        ("coprocessor",),
        frame_modes=("bl16", "blv"),
        max_payload_bytes=None,
        max_reply_bytes=None,
    ),
]

# Out-of-tree backends register through this entry-point group, or a manifest of this name in a
# CATALYST_TRANSPORT_PATH directory. Either gives a list of ``register_backend`` keyword dicts.
_BACKEND_ENTRY_POINTS = "catalyst.transport_backends"
_BACKEND_MANIFEST = "catalyst_transport_backends.json"
_plugins_loaded = False


def register_backend(name: str, transport: str, hardware: str, roles, **capabilities):
    """Make a transport backend available to backline placements.

    Takes the fields of :class:`TransportBackend`. A backend registered under an existing name
    replaces it. Out-of-tree packages usually register through the ``catalyst.transport_backends``
    entry point instead, or a ``catalyst_transport_backends.json`` manifest beside their libraries
    on ``CATALYST_TRANSPORT_PATH``.
    """
    backend = TransportBackend(name, transport, hardware, tuple(roles), **capabilities)
    _REGISTRY[:] = [b for b in _REGISTRY if b.name != name] + [backend]
    return backend


def backend_transports() -> set[str]:
    """The transport names the registered backends implement.

    PennyLane accepts these as placement transports, so a backend package adds a transport without
    a PennyLane change.
    """
    _load_backend_plugins()
    return {b.transport for b in _REGISTRY}


def _load_backend_plugins() -> None:
    """Register the backends that entry points and manifests declare, once per process."""
    global _plugins_loaded  # pylint: disable=global-statement
    if _plugins_loaded:
        return
    _plugins_loaded = True
    for ep in importlib.metadata.entry_points(group=_BACKEND_ENTRY_POINTS):
        declared = ep.load()
        for fields in declared() if callable(declared) else declared:
            register_backend(**fields)
    for directory in os.environ.get(_BACKEND_PATH_ENV, "").split(os.pathsep):
        manifest = Path(directory) / _BACKEND_MANIFEST if directory else None
        if manifest is not None and manifest.is_file():
            for fields in json.loads(manifest.read_text()):
                register_backend(**fields)


# A transport backend library is named for its backend and role:
#     libcatalyst_transport_<backend>_<role>.<ext>
# A ``make -C runtime`` build passes ``CMAKE_LIBRARY_OUTPUT_DIRECTORY``, so in-tree backends land
# flat in ``<RUNTIME_LIB_DIR>``. A bare ``cmake`` build instead mirrors the source tree under
# ``transport/<transport>/[<backend>/]``. Both are searched. Out-of-tree backends build elsewhere,
# so ``CATALYST_TRANSPORT_PATH`` (``:``-separated, like ``PATH``) lists extra directories to search
# first; each is searched directly, assuming no layout within it.
_BACKEND_PATH_ENV = "CATALYST_TRANSPORT_PATH"
_BACKEND_SUBDIR = "transport"
_BACKEND_LIB_EXTS = ("so", "dylib")

# Every dispatched node needs these in its executor: the compiled program calls
# ``__catalyst__transport__*`` and ``__catalyst__rt__*`` directly.
_EXECUTOR_RUNTIME_PLUGINS = ("librt_transport.so", "librt_capi.so")

# Coprocessor functions Catalyst ships, by symbol, and the stem of the runtime library exporting
# each (``.so`` on Linux, ``.dylib`` on macOS). A coprocessor function naming one of these needs no
# ``lib_path``.
_BUILTIN_COPROCESSOR_FN_LIBS = {
    "catalyst_onnx_coprocessor": "libcatalyst_onnx_coprocessor",
}

# The message size in bytes, each way, of a placement that sets none.
_DEFAULT_MESSAGE_BYTES = 8

# The keys a coprocessor function's ``init`` receives the placement's message sizes under.
_FN_MESSAGE_SIZE_KEYS = ("in_bytes", "out_bytes")

# The launch contract this Catalyst's GPU coprocessors follow, the lowest launcher ABI version the
# runtime accepts (CATALYST_COPROCESSOR_LAUNCHER_MIN_ABI_VERSION in TransportABI.h): frames in both
# rings, replies carrying the request's fn_id. PennyLane checks it before building a Triton decoder,
# whose kernel must write replies in the same layout.
COPROCESSOR_LAUNCHER_ABI_VERSION = 2

# Coprocessor functions whose configuration names files on the compiling machine (a model, a
# runtime library), so they do not yet run on a coprocessor dispatched to an executor.
_IN_PROCESS_COPROCESSOR_FNS = frozenset({"catalyst_onnx_coprocessor"})


def _fits(limit: int | None, size: int) -> bool:
    return limit is None or size <= limit


def _select_backend(
    transport: str,
    hardware: str,
    role: str | None = None,
    in_bytes: int = 0,
    out_bytes: int = 0,
    name: str | None = None,
) -> TransportBackend:
    """The registered backend for a node: one for its transport and hardware that provides
    ``role`` and carries ``in_bytes`` and ``out_bytes``. ``name`` picks one explicitly; otherwise
    a default backend is preferred, then the earliest registered.

    Raises:
        ValueError: If no registered backend fits, naming what was asked for.
    """
    _load_backend_plugins()
    candidates = [
        b
        for b in _REGISTRY
        if b.transport == transport and b.hardware == hardware and (name is None or b.name == name)
    ]
    asked = f"transport={transport!r}, hardware={hardware!r}" + (
        f", backend={name!r}" if name else ""
    )
    if not candidates:
        raise ValueError(f"unsupported backline transport/hardware combination: {asked}")
    fitting = [
        b
        for b in candidates
        if (role is None or role in b.roles)
        and _fits(b.max_payload_bytes, in_bytes)
        and _fits(b.max_reply_bytes, out_bytes)
    ]
    if not fitting:
        raise ValueError(
            f"no transport backend for {asked}, role={role!r} carrying {in_bytes} B requests and "
            f"{out_bytes} B replies; registered: "
            + ", ".join(
                f"{b.name} (roles {list(b.roles)}, up to {b.max_payload_bytes}/{b.max_reply_bytes} B)"
                for b in candidates
            )
        )
    if name is None and (defaults := [b for b in fitting if b.default]):
        return defaults[0]
    return fitting[0]


def _resolve_backend(transport: str, hardware: str) -> str:
    """Return Catalyst's concrete backend for a transport and hardware pair."""
    return _select_backend(transport, hardware).name


def _backend_search_dirs(transport: str, backend: str) -> list[Path]:
    """Directories to search for a transport backend's libraries, most specific first."""
    override = os.environ.get(_BACKEND_PATH_ENV, "")
    dirs = [Path(p) for p in override.split(os.pathsep) if p]
    lib_dir = Path(get_lib_path("runtime", "RUNTIME_LIB_DIR"))
    dirs.append(lib_dir)
    transport_dir = lib_dir / _BACKEND_SUBDIR / transport
    dirs.append(transport_dir)
    dirs.append(transport_dir / backend)
    return dirs


def _resolve_backend_lib(
    transport: str,
    hardware: str,
    role: str,
    remote: bool,
    in_bytes: int = 0,
    out_bytes: int = 0,
    name: str | None = None,
) -> str:
    """Resolve transport, hardware, and node role to the backend library the node should load.

    Args:
        transport: Placement transport name, such as ``"rdma"`` or ``"memcpy"``.
        hardware: Node hardware name: ``"cpu"``, ``"gpu"``, or ``"fpga"``.
        role: ``"controller"`` or ``"coprocessor"``. Each backend ships one library per role.
        remote: Whether the node runs on another machine. A remote node loads the library from the
            bundle deployed alongside it, so it is named by filename only, and always with a ``.so``
            extension: a node on another machine has to be Linux. A local node is given the full
            path into this installation, which may be either ``.so`` or ``.dylib``.
        in_bytes: The request size the node's session commits.
        out_bytes: The reply size the node's session commits.
        name: A backend to use rather than the default for the transport and hardware.

    Returns:
        str: The library path for a local node, or its bare filename for a remote one.

    Raises:
        ValueError: If the transport/hardware pair is unsupported or no library matches on a local
            node, naming every directory searched.
    """
    backend = _select_backend(transport, hardware, role, in_bytes, out_bytes, name).name
    names = [f"libcatalyst_transport_{backend}_{role}.{ext}" for ext in _BACKEND_LIB_EXTS]
    if remote:
        return names[0]
    search = _backend_search_dirs(transport, backend)
    for directory in search:
        for name in names:
            candidate = directory / name
            if candidate.exists():
                return str(candidate)
    searched = ", ".join(str(d) for d in search)
    raise ValueError(
        f"no transport backend library for transport={transport!r} hardware={hardware!r} "
        f"backend={backend!r} role={role!r}: looked for {names[0]} in {searched}. "
        "Transport backends are built with -DENABLE_TRANSPORT=ON and are not shipped in the "
        f"wheel; set {_BACKEND_PATH_ENV} to point at an out-of-tree build."
    )


def _out_of_process(node: Node) -> bool:
    """Whether the node's code is dispatched to an executor rather than run in this process."""
    return node.executor_options is not None or node.executor is not None


def _node_dict(
    node: Node, role: str, transport: str | None, in_bytes: int = 0, out_bytes: int = 0
) -> dict:
    """Map a backline node to a ``catalyst.backline`` node dict. Its executor, if any, is read
    through :func:`node_executor`.

    Coprocessor connection information is carried by ``endpoint`` in current PennyLane Backline;
    a controller carries no connection endpoint of its own.

    Args:
        node: A backline node.
        role: The node's role, used when resolving the backend library.
        transport: The transport the node opens a session on. Together with ``node.hardware``, this
            selects the concrete backend. ``None`` if the node opens no session, as for a controller
            without coprocessors. An explicit ``init_args["backend_lib"]`` path takes precedence,
            and ``node.backend`` names a registered backend.
        in_bytes: The request size the backend has to carry.
        out_bytes: The reply size the backend has to carry.
    """
    d: dict = {"out_of_process": bool(_out_of_process(node))}
    if node.name is not None:
        d["name"] = node.name

    endpoint = getattr(node, "endpoint", None)
    if endpoint is not None:
        d["peer"] = endpoint.host
        if endpoint.port is not None:
            d["oob_port"] = endpoint.port

    init = node.init_args or {}
    if unknown := sorted(set(init) - set(_INIT_KEYS)):
        raise CompileError(
            f"backline node has unrecognized init_args {unknown}; recognized: {list(_INIT_KEYS)}."
        )
    hardware = getattr(node, "hardware", None)
    if transport is not None and hardware is not None and not init.get("backend_lib"):
        d["backend_lib"] = _resolve_backend_lib(
            transport,
            hardware,
            role,
            bool(node.remote),
            in_bytes,
            out_bytes,
            getattr(node, "backend", None),
        )
    # A node may be handed any object as its executor, so its fields are read rather than assumed.
    executor = node_executor(node)
    if executor is not None:
        triple = getattr(executor, "triple", None)
        if triple is not None:
            d["triple"] = triple
        try:
            address = executor.address
        except (AttributeError, RuntimeError) as e:
            # Either it has no ``address`` at all, or it has neither launched nor settled on one.
            # The cause says which; both leave the compiled program with nowhere to dispatch.
            who = f"{role} {node.name!r}" if node.name is not None else f"unnamed {role}"
            raise CompileError(
                f"backline {who} has an executor ({type(executor).__name__}) that cannot say "
                f"where it serves, so the compiled program would have nowhere to dispatch it: "
                f"{e}. Pass executor_options= and let the compiler settle the address, or launch "
                f"the executor before compiling."
            ) from e
        if address:  # also rejects "", which would serialize as an empty, unusable address
            d["address"] = address
    d.update({k: init[k] for k in _INIT_KEYS if k in init})
    return d


def _coprocessor_fn_libs(placement: Placement, dirs: list[Path]) -> list[Path]:
    """The libraries providing the in-process coprocessors' CoprocessorFns, in coprocessor order.

    Keyed on the coprocessor being in this process rather than on ``remote``: one dispatched to an
    executor loads the library itself, and its own installation is where the path resolves -- even
    when that executor is a subprocess of this one on the same machine.

    Args:
        placement (Placement): the placement whose coprocessors' libraries are listed
        dirs (list[Path]): the directories searched, in order, for a coprocessor function
            Catalyst ships

    Returns:
        list[Path]: one library for each in-process coprocessor whose function names one
    """
    libs = []
    for coproc in placement.coprocessors:
        if _out_of_process(coproc):
            continue
        lib = _coprocessor_fn_lib(coproc, dirs)
        if lib is not None:
            libs.append(lib)
    return libs


def launch_executors(placement: Placement | None) -> None:
    """Deploy the placement's executors and load the CoprocessorFn libraries its in-process
    coprocessors need.
    """
    if placement is None:
        return
    for node in (placement.controller, *placement.coprocessors):
        executor = _realize_executor(node)
        if executor is not None:
            executor.launch()
    for lib in _coprocessor_fn_libs(placement, _installed_builtin_fn_lib_dirs()):
        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)


def _parse_config(text: str) -> dict[str, str]:
    """A backend's ``key=value;...`` config as a dict, read as the transport runtime reads it:
    entries without ``=`` are ignored, and a repeated key keeps its last value."""
    return dict(entry.split("=", 1) for entry in text.split(";") if "=" in entry)


def _config_text(config: dict[str, str]) -> str:
    """The ``key=value;...`` form of ``config``."""
    return ";".join(f"{key}={value}" for key, value in config.items())


def _extend_config(text: str, added: dict[str, str]) -> str:
    """A node's ``text`` config, as given, followed by the ``added`` entries it does not already
    give."""
    given = _parse_config(text)
    added = {key: value for key, value in added.items() if given.get(key) != value}
    return ";".join(filter(None, [text, _config_text(added)]))


def _fn_runs_per_message(fn) -> bool:
    """Whether a coprocessor function is a host function called once per message: one marked
    ``per_message``, or one Catalyst ships. Otherwise a GPU coprocessor runs it as a persistent
    kernel."""
    return getattr(fn, "per_message", False) or (
        getattr(fn, "symbol_name", None) in _BUILTIN_COPROCESSOR_FN_LIBS
    )


def _runs_per_message_on_gpu(coproc, transport: str) -> bool:
    """Whether a GPU coprocessor's config must select the per-message mode for its function.

    A function marked ``per_message``, or one Catalyst ships, is a host function called once per
    message. A GPU coprocessor otherwise takes a launcher for a persistent kernel, and only the
    memcpy GPU backend also runs per-message functions. A config that already selects
    ``coproc_fn=per_message`` is left as it is, and one that selects another mode is rejected.

    Args:
        coproc (Coprocessor): the coprocessor whose function and config are checked
        transport (str): the placement's transport name

    Returns:
        bool: whether ``coproc_fn=per_message`` must be added to the coprocessor's config

    Raises:
        CompileError: If the function runs per message on a GPU coprocessor over a transport other
            than ``"memcpy"``, or the config selects another mode.
    """
    fn = coproc.coprocessor_fn
    if not _fn_runs_per_message(fn) or getattr(coproc, "hardware", None) != "gpu":
        return False
    if transport != "memcpy":
        raise CompileError(
            f"coprocessor function {fn.symbol_name!r} runs once per message, which a GPU "
            f"coprocessor supports only over the memcpy transport, not {transport!r}"
        )
    mode = _parse_config((coproc.init_args or {}).get("config", "")).get("coproc_fn")
    if mode is None:
        return True
    if mode != "per_message":
        raise CompileError(
            f"coprocessor function {fn.symbol_name!r} runs once per message, but its GPU "
            f"coprocessor's config selects coproc_fn={mode}"
        )
    return False


def _message_size(placement: Placement, name: str) -> int:
    """The placement's ``in_bytes`` or ``out_bytes``: the size every controller session commits.

    With a PennyLane version whose ``Placement`` has no such attribute, the size is read from the
    controller instead, where ``None`` means unset, and an unset size is the 8 B default.

    Args:
        placement (Placement): the placement whose message size is read
        name (str): ``"in_bytes"`` or ``"out_bytes"``

    Returns:
        int: the message size in bytes
    """
    size = getattr(placement, name, None)
    if size is None:
        size = getattr(placement.controller, name, None)
    return _DEFAULT_MESSAGE_BYTES if size is None else size


def _coprocessor_fn_config(fn, placement: Placement) -> dict[str, str]:
    """A coprocessor function's own ``key=value;...`` config, then ``in_bytes`` and ``out_bytes``
    set to the placement's message sizes, with each key prefixed ``fn.``.

    The prefix keeps the function's keys apart from the backend's in the node's config string. The
    transport runtime removes it again and hands the keys to the function's ``init`` hook, which its
    library exports as ``<symbol>_info`` (see ``CatalystCoprocessorFnInfo`` in
    ``TransportABI.h``). ``in_bytes`` and ``out_bytes`` are reserved for the message sizes, so a
    function's own config must not set them.

    Args:
        fn (CoprocessorFunction): the coprocessor function whose config is built
        placement (Placement): the placement whose message sizes are added

    Returns:
        dict[str, str]: the ``fn.``-prefixed entries

    Raises:
        CompileError: If an entry of the function's own config is not of the form ``key=value``,
            or sets ``in_bytes`` or ``out_bytes``.
    """
    config = getattr(fn, "config", "") or ""
    entries = {}
    for entry in filter(None, config.split(";")):
        key, sep, value = entry.partition("=")
        if not sep or not key:
            raise CompileError(
                f"coprocessor function config entry {entry!r} is not of the form key=value"
            )
        if key in _FN_MESSAGE_SIZE_KEYS:
            raise CompileError(
                f"coprocessor function config key {key!r} is reserved: the compiler sets it to the "
                f"placement's message size"
            )
        entries[f"fn.{key}"] = value
    entries.update(
        {f"fn.{key}": str(_message_size(placement, key)) for key in _FN_MESSAGE_SIZE_KEYS}
    )
    return entries


# The layouts a node's config can ask for with ``frame=``. The compiler passes the layout to both
# ends of every session with ``frame_payload`` (read by geometry_from_config in Frame.hpp).
_FRAME_MODES = ("bl16", "blv", "cuqr")
# The ring's slot count unless a node's config sets ``frame_slots``. The FPGA controllers are only
# tested with this count.
_DEFAULT_FRAME_SLOTS = 256


def _frame_config(placement: Placement, transport: str, in_bytes: int, out_bytes: int) -> dict:
    """The frame layout every session of the placement uses, as config entries for both ends.

    Messages of up to 8 B travel in the 16 B frame (BL16), which needs no entries, so such programs
    compile as before. Larger ones travel in BLV frames sized for the larger message, written as
    ``frame=blv;frame_payload=<bytes>``. A node's config can ask for a layout instead with
    ``frame=bl16``, ``frame=blv`` or ``frame=cuqr``, cudaq-realtime's RPC format, which the HSB
    board speaks; the compiler never picks CUQR itself. Like ``frame_slots=<n>``, which sets the
    ring's slot count (256 otherwise, a power of two), the layout one node asks for is passed to
    every node. Nodes given an explicit ``backend_lib`` are taken at their word; the runtime checks
    them.

    Raises:
        CompileError: If a node's config sets ``frame_payload`` or an unknown ``frame``, nodes ask
            for different layouts or slot counts, a selected backend cannot carry the layout, the
            messages do not fit the 16 B frame a node asks for, or an FPGA node would need a slot
            count other than 256. A persistent GPU kernel that cannot read the layout refuses it at
            launch.
    """
    slots, frames = set(), set()
    for node in (placement.controller, *placement.coprocessors):
        given = _parse_config((node.init_args or {}).get("config", ""))
        if "frame_payload" in given:
            raise CompileError(
                "backline node config key 'frame_payload' is reserved: the compiler sizes the "
                "frames from the placement's message sizes"
            )
        if "frame" in given:
            if given["frame"] not in _FRAME_MODES:
                raise CompileError(
                    f"frame must be one of {list(_FRAME_MODES)}, not {given['frame']!r}"
                )
            frames.add(given["frame"])
        if "frame_slots" in given:
            value = given["frame_slots"]
            count = int(value) if value.isdigit() else 0
            if count == 0 or count & (count - 1):
                raise CompileError(f"frame_slots must be a power of two, not {value!r}")
            slots.add(count)
    if len(slots) > 1:
        raise CompileError(f"backline nodes ask for different frame_slots: {sorted(slots)}")
    if len(frames) > 1:
        raise CompileError(f"backline nodes ask for different frames: {sorted(frames)}")
    if not placement.coprocessors:
        return {}  # a controller alone exchanges no frames
    # One layout serves both rings, so its slots hold the larger of the request and the reply.
    largest = max(in_bytes, out_bytes)
    requested = frames.pop() if frames else "auto"
    if requested == "auto":
        mode = "bl16" if largest <= _BL16_PAYLOAD_BYTES else "blv"
    elif requested == "bl16" and largest > _BL16_PAYLOAD_BYTES:
        raise CompileError(
            f"{largest} B messages do not fit 'bl16' frames, which carry {_BL16_PAYLOAD_BYTES} B"
        )
    else:
        mode = requested
    # Nodes whose backend the compiler picks; one with its own backend_lib is checked at runtime.
    nodes = [
        (node, role)
        for node, role in [(placement.controller, "controller")]
        + [(coproc, "coprocessor") for coproc in placement.coprocessors]
        if not (node.init_args or {}).get("backend_lib")
        and getattr(node, "hardware", None) is not None
    ]
    for node, role in nodes:
        backend = _select_backend(
            transport, node.hardware, role, in_bytes, out_bytes, getattr(node, "backend", None)
        )
        if mode not in backend.frame_modes:
            hint = ""
            if requested == "auto" and "cuqr" in backend.frame_modes:
                hint = f"; set frame=cuqr in a node's config to send {largest} B messages as CUQR"
            raise CompileError(
                f"backline {role} backend {backend.name!r} carries {list(backend.frame_modes)} "
                f"frames, but this placement needs {mode!r} frames{hint}"
            )
    config = {}
    if slots and (count := slots.pop()) != _DEFAULT_FRAME_SLOTS:
        for node, role in nodes:
            if node.hardware == "fpga":
                raise CompileError(
                    f"backline {role} on 'fpga' hardware is only tested with a ring of "
                    f"{_DEFAULT_FRAME_SLOTS} slots, so the placement cannot set frame_slots={count}"
                )
        config["frame_slots"] = str(count)
    if mode == "bl16":
        return config
    return {"frame": mode, "frame_payload": str(largest), **config}


def serialize_backline(placement: Placement) -> dict:
    """Serialize a ``Placement`` into the ``catalyst.backline`` attribute dict."""
    transport = placement.transport.name
    # The controller opens a transport session only for its coprocessors.
    controller_transport = transport if placement.coprocessors else None
    in_bytes = _message_size(placement, "in_bytes")
    out_bytes = _message_size(placement, "out_bytes")
    frame = _frame_config(placement, transport, in_bytes, out_bytes)
    controller = _node_dict(
        placement.controller, "controller", controller_transport, in_bytes, out_bytes
    )
    if frame:
        controller["config"] = _extend_config(controller.get("config", ""), frame)
    result = {
        "transport": transport,
        "controller": {**controller, "in_bytes": in_bytes, "out_bytes": out_bytes},
    }
    nodes = []
    for coproc in placement.coprocessors:
        symbol = coproc.coprocessor_fn.symbol_name
        if symbol in _IN_PROCESS_COPROCESSOR_FNS and _out_of_process(coproc):
            raise CompileError(
                f"coprocessor function {symbol!r} does not yet support a coprocessor "
                f"dispatched to an executor, as {coproc.name!r} is: its model and onnxruntime "
                f"paths are resolved on this machine"
            )
        node = _node_dict(coproc, "coprocessor", transport, in_bytes, out_bytes)
        # ``symbol`` names the decode function; the library providing it is loaded as an executor
        # plugin, so it must not be written into ``backend_lib``, which is the transport backend.
        node["symbol"] = symbol
        if not _out_of_process(coproc):
            _check_builtin_fn_lib(coproc, _installed_builtin_fn_lib_dirs())
        # The node's own config is passed on as given, since a backend may read it whole; the
        # compiler's entries follow it.
        added = {**frame, **_coprocessor_fn_config(coproc.coprocessor_fn, placement)}
        if _runs_per_message_on_gpu(coproc, transport):
            added = {"coproc_fn": "per_message", **added}
        node["config"] = _extend_config(node.get("config", ""), added)
        nodes.append(node)
    if nodes:
        result["coprocessors"] = nodes
    return result


def _literal(value) -> str:
    """One node field as MLIR attribute syntax."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return f"{value} : i64"
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _node_text(node: dict) -> str:
    """One node dict as ``#transport.node<...>``."""
    fields = ", ".join(f"{k} = {_literal(v)}" for k, v in node.items())
    return f"#transport.node<{fields}>"


def backline_attr_text(placement: Placement) -> str:
    """Render a ``Placement`` as ``#transport.backline<...>`` attribute syntax."""
    d = serialize_backline(placement)
    parts = [
        f"transport = {_literal(d['transport'])}",
        f"controller = {_node_text(d['controller'])}",
    ]
    if coprocs := d.get("coprocessors"):
        parts.append("coprocessors = [" + ", ".join(_node_text(c) for c in coprocs) + "]")
    return "#transport.backline<" + ", ".join(parts) + ">"


def _check_machine_agrees(node: Node, host, address=None, preset: bool = False) -> None:
    """Reject an executor whose location contradicts the node's ``remote``.

    An ``address`` alone is not checked, since it may name either machine.

    Args:
        node: The backline node the executor belongs to.
        host: The host the executor ssh's to, if any.
        address: The address an attached executor serves on, if any.
        preset: Whether the executor was attached directly rather than built from options.

    Raises:
        CompileError: If ``remote`` and the executor's location disagree.
    """
    fix = "drop its executor" if preset else "drop 'host' from its executor_options"
    if host and not node.remote:
        raise CompileError(
            f"backline node is not remote but its executor is deployed to host={host!r} over ssh, "
            f"which puts it on another machine -- so the node's libraries would be looked for in "
            f"this installation and loaded from that one. Set remote=True on the node, or {fix} to "
            f"run it here as a subprocess."
        )
    if node.remote and not (host or address or preset):
        raise CompileError(
            "backline node is remote but its executor_options name neither a 'host' to deploy it "
            "to nor an 'address' to attach to, which asks for a subprocess of this process on this "
            "machine. Pass a 'host', or leave remote unset to run the node here."
        )


def _builtin_fn_lib_dirs(override: str, runtime_lib_dir: Path) -> list[Path]:
    """Directories searched for a coprocessor function library Catalyst ships, in order: each
    directory in ``override``, a ``CATALYST_TRANSPORT_PATH`` value, then ``runtime_lib_dir``."""
    return [Path(p) for p in override.split(os.pathsep) if p] + [runtime_lib_dir]


def _installed_builtin_fn_lib_dirs() -> list[Path]:
    """The :func:`_builtin_fn_lib_dirs` of this process: its ``CATALYST_TRANSPORT_PATH``, then
    Catalyst's ``<RUNTIME_LIB_DIR>``."""
    return _builtin_fn_lib_dirs(
        os.environ.get(_BACKEND_PATH_ENV, ""), Path(get_lib_path("runtime", "RUNTIME_LIB_DIR"))
    )


def _find_builtin_fn_lib(stem: str, dirs: list[Path]) -> Path:
    """The library named ``stem`` in the first of ``dirs`` that holds it as a ``.so`` or a
    ``.dylib``, or the ``.so`` in the last of ``dirs`` when none does, which then need not exist."""
    candidates = [d / f"{stem}.{ext}" for d in dirs for ext in _BACKEND_LIB_EXTS]
    return next((c for c in candidates if c.exists()), dirs[-1] / f"{stem}.{_BACKEND_LIB_EXTS[0]}")


def _coprocessor_fn_lib(node: Node, dirs: list[Path]) -> Path | None:
    """The library providing a coprocessor's CoprocessorFn, or ``None`` if it names none.

    That is its ``lib_path``, or for one of Catalyst's own coprocessor functions, the library
    :func:`_find_builtin_fn_lib` finds in ``dirs``.

    Args:
        node (Node): the coprocessor whose function's library is found
        dirs (list[Path]): the directories searched, in order, for a coprocessor function
            Catalyst ships

    Returns:
        Path or None: the library, or ``None`` when the node's function names none
    """
    fn = getattr(node, "coprocessor_fn", None)
    lib_path = getattr(fn, "lib_path", None)
    if lib_path:
        return Path(lib_path)
    stem = _BUILTIN_COPROCESSOR_FN_LIBS.get(getattr(fn, "symbol_name", None))
    if stem is None:
        return None
    return _find_builtin_fn_lib(stem, dirs)


def _check_builtin_fn_lib(coproc: Node, dirs: list[Path]) -> None:
    """Raise a ``CompileError`` if an in-process coprocessor uses one of Catalyst's own coprocessor
    functions and no library exporting it is found in ``dirs``.

    Args:
        coproc (Coprocessor): the coprocessor whose function's library is checked
        dirs (list[Path]): the directories searched, in order

    Raises:
        CompileError: If no library exporting the function is found.
    """
    fn = coproc.coprocessor_fn
    stem = _BUILTIN_COPROCESSOR_FN_LIBS.get(fn.symbol_name)
    if fn.lib_path or stem is None or _find_builtin_fn_lib(stem, dirs).exists():
        return
    searched = ", ".join(str(d) for d in dirs)
    raise CompileError(
        f"coprocessor function {fn.symbol_name!r} of {coproc.name!r} needs {stem}.so (or .dylib), "
        f"which was not found in: {searched}. Build the runtime with transport enabled "
        f"(ENABLE_TRANSPORT=ON), or add the directory holding it to {_BACKEND_PATH_ENV}."
    )


def _remote_fn_lib_name(fn, lib: Path) -> str:
    """The filename a node on another machine loads ``lib``, the library of coprocessor function
    ``fn``, by: the ``.so`` for one of Catalyst's own functions, since that machine is Linux, and
    otherwise ``lib``'s own name."""
    stem = _BUILTIN_COPROCESSOR_FN_LIBS.get(getattr(fn, "symbol_name", None))
    if stem is not None and not getattr(fn, "lib_path", None):
        return f"{stem}.{_BACKEND_LIB_EXTS[0]}"
    return lib.name


def _executor_plugins(node: Node, given) -> list[str]:
    """The plugins an executor needs: the runtime libraries, those ``given``, then a coprocessor's
    decode function and a controller's device runtime, each appended only if not already listed."""
    # Deferred: qjit_device imports the device stack, which imports this module.
    from catalyst.device.qjit_device import (  # pylint: disable=import-outside-toplevel
        extract_backend_info,
    )

    remote = bool(node.remote)
    # The executor resolves a bare plugin filename against its workspace and takes an absolute path
    # as given, so a node running here must name these by path: this installation's runtime is not
    # in the loader's search path, and a failed dlopen is only reported by the executor's log.
    rt_lib = None if remote else Path(get_lib_path("runtime", "RUNTIME_LIB_DIR"))
    plugins = [
        lib if remote else str(rt_lib / lib)
        for lib in _EXECUTOR_RUNTIME_PLUGINS
        if not any(Path(p).name == lib for p in given)
    ]
    plugins += list(given)
    implied = []
    fn_lib = _coprocessor_fn_lib(node, _installed_builtin_fn_lib_dirs())
    if fn_lib is not None:
        implied.append((fn_lib, _remote_fn_lib_name(getattr(node, "coprocessor_fn", None), fn_lib)))
    device = getattr(node, "device", None)
    if device is not None:
        # Last: plugins open RTLD_GLOBAL and the first definition of a symbol wins, and the device
        # runtime carries its own copy of the runtime's exception types.
        lib = Path(extract_backend_info(device).lpath)
        implied.append((lib, lib.with_suffix(f".{_BACKEND_LIB_EXTS[0]}").name))
    for lib, remote_name in implied:
        # A node on another machine resolves a library by filename, the deployed bundle supplying
        # the file; one running here resolves it by path into this installation.
        name = remote_name if remote else lib.name
        if not any(Path(p).name == name for p in plugins):
            plugins.append(name if remote else str(lib))
    return plugins


# The executor built for each node, keyed by ``id(node)``. Nodes are frozen, so it can't live on
# them; the node is kept alongside so its id is never reused while the entry exists.
_EXECUTORS: dict[int, tuple[Node, Executor]] = {}


def node_executor(node: Node):
    """The executor a backline node's code is dispatched to, or ``None`` if it runs in this process.

    This is the executor the compiler built from the node's ``executor_options``, else the one
    attached as ``node.executor``. The compiler keeps the executors it builds here rather than on the
    frozen node, so this is how to reach one, for example to ``stop()`` it before the process exits.
    """
    entry = _EXECUTORS.get(id(node))
    return entry[1] if entry is not None else node.executor


def _realize_executor(node: Node) -> Executor | None:
    """The node's executor, built from its ``executor_options`` on first use and reused after.

    ``None`` when the node requested none, which leaves it running in this process. Nothing is
    launched: every executor returned has committed to its address, which the compiled program
    carries, and is deployed by :func:`launch_executors` when the program runs.

    Raises:
        CompileError: If ``remote`` and the executor disagree about which machine the node is on, if
            a remote node has no executor to reach it by, or if a ``host`` is named without a
            ``port``.
    """
    executor = node.executor
    options = node.executor_options
    if node.remote and executor is None and options is None:
        raise CompileError(
            "backline node is remote but was given no executor to reach it by. A node on another "
            "machine is reached by dispatching its code to an executor deployed there, so pass "
            "executor_options with a 'host'. To run the node on this machine, leave remote unset."
        )
    if executor is not None:
        missing = [m for m in ("address", "launch") if not hasattr(type(executor), m)]
        if missing:
            raise CompileError(
                f"backline node was given {type(executor).__name__} as its executor, which is "
                f"missing {missing}. A node's executor has to say where it serves and be "
                f"launchable, since the compiled program carries that address and deploys it "
                f"before dispatching. Pass executor_options= and let the compiler build one."
            )
        _check_machine_agrees(node, getattr(executor, "host", None), preset=True)
        return executor
    if options is None:
        return None
    if id(node) in _EXECUTORS:
        return _EXECUTORS[id(node)][1]
    options = dict(options)
    if not options.get("host") and not options.get("address") and options.get("port") is None:
        # A local executor would otherwise search for a free port at launch, so its address would
        # be knowable only by launching it now. Pick the port here instead.
        options["port"] = _free_local_port()

    options.setdefault("name", node.name or "executor")
    options["plugins"] = _executor_plugins(node, options.get("plugins") or ())
    fn_lib = _coprocessor_fn_lib(node, _installed_builtin_fn_lib_dirs())
    if fn_lib is not None and node.remote:
        # Named by filename among the plugins above, which resolves against the workspace -- so on
        # another machine the file has to travel there alongside whatever else is deployed.
        options["deploy"] = [*options.get("deploy", []), str(fn_lib)]
    _check_machine_agrees(node, options.get("host"), address=options.get("address"))
    if options.get("host") and options.get("port") is None:
        raise CompileError(
            f"backline node's executor_options name host={options['host']!r} without a port. Its "
            f"address would then settle only on deployment, so compiling would have to ssh to that "
            f"host to learn it. Pin 'port' to keep the address predictable and let the deployment "
            f"wait until execution."
        )
    executor = Executor(**options)
    if executor.resolve() is None:  # every path above pins a port or an address, so never taken
        raise CompileError(
            f"backline node {node.name!r} has an executor whose address is only known once it is "
            f"launched, so the compiled program would have nowhere to dispatch it."
        )
    _EXECUTORS[id(node)] = (node, executor)
    return executor


def _free_local_port() -> int:
    """A loopback port nothing is bound to right now, for a local executor to serve on."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def attach_backline_attr(mlir_module, placement: Placement) -> None:
    """Serialize ``placement`` onto ``mlir_module`` as the ``catalyst.backline`` attribute."""
    with mlir_module.context:
        mlir_module.operation.attributes["catalyst.backline"] = ir.Attribute.parse(
            backline_attr_text(placement)
        )


def remote_device_lib(device: Device, lpath: str) -> str | None:
    """The filename a dispatched controller's device runtime is named by, ``None`` if it is local.

    A remote node resolves it against its workspace, from what was deployed there, so the absolute
    ``lpath`` into this installation would name a directory that exists only here. Always ``.so``,
    as :func:`_resolve_backend_lib` does for a remote node's transport backend: the far machine is
    Linux whatever this one is.
    """
    controller = getattr(getattr(device, "placement", None), "controller", None)
    if controller is None or not controller.remote:
        return None
    return Path(lpath).with_suffix(".so").name


def module_attributes(device: Device) -> dict[str, str]:
    """The MLIR attributes ``device`` puts on the module of a QNode that runs on it.

    Values are plain Python, ready for ``get_mlir_attribute_from_pyval``.

    Args:
        device: A PennyLane device that may carry a backline placement.

    Returns:
        dict: Attribute name to value, empty for a device that implies no attributes.
    """
    # Only a controller is tagged here, because a QNode is always the controller. The coprocessor
    # runs a precompiled function, so it is not traced from Python and nothing on this side captures
    # its code. ``inject-transport-session`` creates the coprocessor's module itself and sets its
    # role there.
    # A controller running in this process needs no module of its own either,
    # so only a dispatched one is tagged.
    controller = getattr(getattr(device, "placement", None), "controller", None)
    if controller is not None and _out_of_process(controller):
        return {"catalyst.backline_role": "controller"}
    return {}


# ========================================= the pipelines =========================================


def _insert_passes(stages, specs):
    """Insert each ``(stage, pass, ref_pass)`` of ``specs`` into ``stages`` in place, returning it.

    A pass already in its stage, or a spec whose stage is absent, is skipped.
    """
    for stage, new_pass, ref_pass in specs:
        for name, passes in stages:
            if name != stage or new_pass in passes:
                continue
            if ref_pass is None:
                passes.append(new_pass)
            else:
                insert_pass_before(passes, ref_pass=ref_pass, new_pass=new_pass)
    return stages


# --- per QNode, at trace: the QEC encoding that rewrites a circuit into the code ---


class _QecLowering(NamedTuple):
    """How a QEC code is lowered: the logical-qubit count and the encoder's own parameters."""

    k: int
    qec_code: str
    number_errors: int


# Lowering parameters per QEC code, keyed by the name a placement declares.
_QEC_CODES = {
    "steane": _QecLowering(k=1, qec_code="Steane", number_errors=1),
}


def _validated_qec_code(code):
    """``code`` if it has a known lowering, or ``None`` if there is none to apply.

    Raises:
        ValueError: If a code is named but has no lowering here.
    """
    if code is not None and code not in _QEC_CODES:
        raise ValueError(f"no lowering for QEC code {code!r}; known codes: {sorted(_QEC_CODES)}.")
    return code


def _qec_pass_specs(code):
    """The encoding chain for ``code`` as ``(pass_name, kwargs)`` pairs, in application order.

    Names are literal rather than read off the transforms, which cannot be imported mid-trace; a
    unit test pins them against the transforms themselves.
    """
    params = _QEC_CODES[code]
    return (
        # Drops the unused decomposition rules captured with the circuit
        ("symbol-dce", {}),
        ("convert-quantum-to-qecl", {"k": params.k}),
        ("symbol-dce", {}),
        ("inject-noise-to-qecl", {}),
        (
            "convert-qecl-to-qecp",
            {"qec_code": params.qec_code, "number_errors": params.number_errors},
        ),
        ("convert-qecp-to-quantum", {}),
    )


def device_pass_pipeline(device: Device) -> tuple:
    """The passes ``device`` requires of any QNode that runs on it, in application order.

    A device naming a ``qec_code`` asks for its circuits to run encoded in that code; this turns
    that into the pass chain. A device requiring nothing answers the same question with ``()``.

    Returns:
        tuple: ``BoundTransform``s to append to the QNode's own pass pipeline.
    """
    code = _validated_qec_code(getattr(device, "qec_code", None))
    if code is None:
        return ()
    return tuple(
        qp.transforms.core.BoundTransform(qp.transform(pass_name=name), kwargs=kwargs)
        for name, kwargs in _qec_pass_specs(code)
    )


# --- per program, at compile: passes inserted into the compiler's own stages ---


# Each entry is ``(stage, pass, pass to insert before)``; a ``None`` reference appends to the stage.
_TRANSPORT_PASSES = (
    ("QuantumCompilationStage", "inject-transport-session", None),
    ("BufferizationStage", "lower-decode-to-transport", None),
    ("MLIRToLLVMDialectConversion", "convert-transport-to-llvm", "convert-catalyst-to-llvm"),
)

# Added on top of the above only for a placement naming a ``qec_code``.
_QEC_LOWERING_PASSES = (
    ("MLIRToLLVMDialectConversion", "convert-qecp-to-llvm", "convert-quantum-to-llvm"),
)


def placement_pipeline(placement: Placement, stages: list) -> list:
    """``stages`` with the passes ``placement`` needs to be lowered, ready to compile with.

    Args:
        placement: The :class:`~pennylane2.backline.Placement` to compile for.
        stages: The base pipeline, as ``(stage_name, passes)`` pairs.

    Returns:
        list: ``stages``, edited in place and returned.
    """
    stages = _insert_passes(stages, _TRANSPORT_PASSES)
    if _validated_qec_code(placement.qec_code) is not None:
        # Importing these registers the encoding passes.
        # pylint: disable=import-outside-toplevel,unused-import
        from catalyst.python_interface.transforms import qecl, qecp  # noqa: F401

        stages = _insert_passes(stages, _QEC_LOWERING_PASSES)
    return stages


# ------------------------------------ finding the placement -------------------------------------


def _placement_of(obj, is_device=False):
    """The backline placement ``obj`` runs over, or ``None``.

    ``obj`` carries a device, unless ``is_device``, in which case it is one.
    """
    device = obj if is_device else getattr(obj, "device", None)
    return getattr(device, "placement", None)


def _traced_placements(jaxpr):
    """Yield the placement each QNode in ``jaxpr`` runs over, in encounter order and with repeats.

    Recurses through nested jaxprs, so a QNode inside a control-flow region counts.
    """
    for eqn in jaxpr.eqns:
        # A qnode equation carries its device on the qnode; a device equation is the device.
        placement = _placement_of(eqn.params.get("qnode")) or _placement_of(
            eqn.params.get("device"), is_device=True
        )
        if placement is not None:
            yield placement
        for inner in jax.core.jaxprs_in_params(eqn.params):
            yield from _traced_placements(inner)


def find_placement(callable_, jaxpr=None, name: str = "this program") -> Placement | None:
    """The placement a compiled program runs over, or ``None`` if it declares none.

    Args:
        callable_: The callable being compiled.
        jaxpr: Its traced form, searched when the callable carries no device itself. ``None`` skips
            that search, for a caller that has not traced yet.
        name: Program name, used in the error below.

    Returns:
        The placement, or ``None``.

    Raises:
        CompileError: If the program's QNodes run over more than one placement. It is serialized
            onto the root module, of which there is one, so a program can only carry one.
    """
    placement = _placement_of(callable_)
    if placement is not None:
        return placement
    found = (
        list({id(p): p for p in _traced_placements(jaxpr)}.values()) if jaxpr is not None else []
    )
    if len(found) > 1:
        names = ", ".join(p.controller.name or "<unnamed>" for p in found)
        raise CompileError(
            f"{name!r} runs QNodes over {len(found)} different backline placements (controllers: "
            f"{names}), but a compiled program carries one. Split them across separate "
            f"qjit-compiled functions."
        )
    return found[0] if found else None


def settle_executors(placement: Placement) -> None:
    """Give every node in ``placement`` an executor with a known address.

    A compiled program carries those addresses, so they are settled before it is built. Deployment
    waits until :func:`launch_executors`, so this costs no ssh.
    """
    for node in (placement.controller, *placement.coprocessors):
        _realize_executor(node)
