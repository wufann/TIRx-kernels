# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors
"""Kernel entry frame exposed as ``txl.kernel`` and its trace-time session.

The decorator owns an ``IRBuilder`` and traces the decorated function once,
at decoration time. Plain Python control flow in the body is macro expansion;
nothing goes through the TVMScript parser.
"""

from __future__ import annotations

import inspect
import sys
import threading
from pathlib import Path

import tvm_tirx
from tvm_tirx.script.ir_builder import IRBuilder
from tvm_tirx.tirx.script import ir_builder as I

# Registers the hardware hands the entry when ptxas pins the allocation with
# __launch_bounds__(nthreads, min_blocks_per_sm). setmaxnreg's direction is
# read off this: a role asking for more must .inc, for less .dec.
REGS_PER_CTA = 65536
_REGS_PER_THREAD_MAX = 255
_REGS_PER_THREAD_GRANULARITY = 8


def _aligned_register_share(warps: int, min_blocks_per_sm: int) -> int:
    """The 8-aligned per-thread share of the resident warpgroup pool."""
    per_thread = REGS_PER_CTA // (min_blocks_per_sm * warps * 32)
    return per_thread & ~(_REGS_PER_THREAD_GRANULARITY - 1)


def entry_regs(warps: int, min_blocks_per_sm: int = 1) -> int:
    """The per-thread register allocation ptxas pins for a *warps*-wide entry.

    The register file split over the threads that must fit on the SM at once,
    rounded down to the 8-register allocation granularity, then capped at the
    architectural per-thread usage maximum.

    ``min_blocks_per_sm`` is part of that division, not a detail: the second
    ``__launch_bounds__`` operand promises *m* CTAs resident, so each one gets
    ``REGS_PER_CTA // m`` and each thread ``REGS_PER_CTA // (m * warps * 32)``.
    Ignoring it overstates the entry allocation by a factor of *m*, and since
    ``setmaxnreg``'s direction is read off this number, the error surfaces as a
    wrong direction: an 8-warp entry at ``min_blocks_per_sm=8`` really gets 32
    registers, so a role asking for 64 must ``.inc``. Modelled as 248 it emits
    ``.dec`` and ptxas rejects the kernel outright — ``(C7406) setmaxnreg.dec
    has register count (64) which is larger than the largest temporal register
    count in the program (32)``.

    The 255 cap applies only after the pool share is aligned. For example, four
    warps at ``min_blocks_per_sm=2`` have a 256-register ownership share but
    ptxas reports at most 255 registers used per thread, so the entry is 255
    and a role asking for the legal ``setmaxnreg`` target 256 must ``.inc``.
    """
    return min(_aligned_register_share(warps, min_blocks_per_sm), _REGS_PER_THREAD_MAX)


def cta_register_pool(warps: int, min_blocks_per_sm: int = 1) -> int:
    """Registers one CTA can redistribute after resident-warpgroup rounding."""
    return _aligned_register_share(warps, min_blocks_per_sm) * warps * 32


_TLS = threading.local()
_TXL_SOURCE_ROOT = Path(__file__).resolve().parent


def current(required: bool = True) -> Session | None:
    """The kernel session being traced on this thread."""
    session = getattr(_TLS, "session", None)
    if session is None and required:
        raise RuntimeError(
            "this call requires an active txl.device_entry inside a @txl.kernel body"
        )
    return session


class Session:
    """Trace-time state of one ``@txl.kernel`` body.

    Owns the ``IRBuilder``, the bound scope ids, and the single smem pool and
    ``specialize`` object the body is allowed to create.
    """

    platform = "cuda"
    wave_size = 32

    def __init__(self, name, warps, min_blocks_per_sm):
        self.name = name
        self.warps = warps
        self.min_blocks_per_sm = min_blocks_per_sm
        # None means the entry is UNPINNED: ptxas is free to choose, so there
        # is no promised occupancy to divide by. Keep the one-CTA model for
        # specialization diagnostics that do not request register transitions;
        # the low-level IR contract rejects setmaxnreg on such an entry.
        self.blocks_per_sm = 1 if min_blocks_per_sm is None else min_blocks_per_sm
        self.entry_regs = entry_regs(warps, self.blocks_per_sm)
        self.nthreads = warps * 32
        self.cta_id = None
        self.warp_scope_id = None
        self.lane_id = None
        self.thread_id = None
        self.params = {}
        self.pool = None
        self.specialize = None

    def warp_id(self):
        """The id the role dispatch compares against, as a **warp-uniform** value.

        ``threadIdx.x >> 5`` is already the same in every lane of a warp, but
        ptxas cannot see that: it keeps the value and everything predicated on
        it in the vector datapath. Broadcasting lane 0 through ``__shfl_sync``
        is a semantic no-op that *tells* the compiler, and the role predicate —
        plus the address math the roles hang off it — then lives in uniform
        registers.

        Measured on the GDN prefill port (7 configs, per-kernel GPU time, both
        kernels in one process): the plain shift runs at 1.014x the frozen
        hand-written kernel, the warp-uniform form at **0.977x** — a 3.7% swing,
        consistent in sign on every config. The frozen kernel does exactly this
        (`_make_warp_uniform`). An earlier revision of this method deliberately
        avoided the broadcast; that was measurably the wrong call.

        This costs nothing: the entry already declares the ``cta->warp`` scope
        id (``I.cuda.warp_id()``, emitted as ``warp_id_in_cta``) and that id
        is *already* the broadcast. Reusing it is one fewer instruction than
        even the plain shift, which computed a second, redundant value.
        """
        return self.warp_scope_id


class RocmSession(Session):
    """Trace-time state of a ROCm (CDNA, wave64) entry.

    ``warps`` counts 64-lane waves. There is no register-redistribution model
    (CDNA has no ``setmaxnreg``) and no shared-memory pool; ``txl.specialize`` roles own
    wave ranges.
    """

    platform = "rocm"
    wave_size = 64

    def __init__(self, name, waves, kernel_attrs):
        super().__init__(name, waves, None)
        self.entry_regs = None
        self.nthreads = waves * 64
        self.kernel_attrs = kernel_attrs
        self.frames = []

    def warp_id(self):
        raise RuntimeError(
            "txl.warp_id() is the 32-lane CUDA warp; on ROCm use txl.wave_id() "
            "(64-lane wave, wave-uniform)"
        )

    def wave_id(self):
        """The workgroup-local wave index, made wave-uniform with ``v_readfirstlane``."""
        return self.warp_scope_id


class Kernel:
    """The traced kernel: a ``Function`` plus the launch metadata."""

    def __init__(self, func, session):
        self.func = func
        self.session = session
        self.name = session.name
        self.warps = session.warps
        self.entry_regs = session.entry_regs

    @property
    def mod(self):
        return tvm_tirx.IRModule({"main": self.func})

    @property
    def platform(self):
        return self.session.platform

    def default_target(self):
        """``"cuda"``, or gfx950 with the entry's ``llvm-options`` for a ROCm entry."""
        if self.platform != "rocm":
            return "cuda"
        target = {"kind": "rocm", "mcpu": "gfx950"}
        options = self.session.kernel_attrs.target_llvm_options()
        if options:
            target["llvm-options"] = options
        return target

    def compile(self, target=None):
        """Compile with Target defaults overridden by the device entry settings.

        For a ROCm entry a dict ``target`` (e.g. another ``mcpu``) gets the entry's
        ``llvm-options`` appended.
        """
        if target is None:
            target = self.default_target()
        elif self.platform == "rocm" and isinstance(target, dict):
            options = list(target.get("llvm-options", []))
            options += [
                o for o in self.session.kernel_attrs.target_llvm_options() if o not in options
            ]
            target = {**target, **({"llvm-options": options} if options else {})}
        return tvm_tirx.tirx.compile(self.mod, target=target, pipeline="tirx")

    def source(self, target=None):
        """Return the generated device source: CUDA C++, or gfx950 assembly on ROCm."""
        kind = "asm" if self.platform == "rocm" else "cuda"
        return self.compile(target).mod.imports[0].inspect_source(kind)

    def __repr__(self):
        unit = "waves" if self.platform == "rocm" else "warps"
        return f"<txl.kernel {self.name} {unit}={self.warps}>"


def _declare_param(name, annotation):
    """Bind an ordinary native type or shared symbolic Var as an entry parameter."""
    if isinstance(annotation, str):
        annotation = tvm_tirx.ir.PrimType(annotation)
    return I.arg_(name, annotation)


class _TraceContext:
    """Function-wide tracing state; device state exists only inside its entry."""

    def __init__(self, name, params, builder):
        self.name = name
        self.params = params
        self.builder = builder
        self.function_frame = builder.frames[-1]
        self.entry = None


class _DeviceEntry:
    """One native region, closed by a with block or by the kernel decorator."""

    def __init__(self, context, launch, kernel_attrs, backend_config):
        from tvm_tirx.backend.cuda.launch import KernelAttributes, LaunchConfig
        from tvm_tirx.backend.cuda.launch._impl import _integer
        from tvm_tirx.backend.rocm import launch as rocm_launch

        if isinstance(launch, rocm_launch.LaunchConfig):
            self._init_rocm(context, launch, kernel_attrs, backend_config)
            return
        if not isinstance(launch, LaunchConfig):
            raise TypeError(
                "device_entry launch must be a CUDA LaunchConfig (txl.cuda.LaunchConfig) "
                "or a ROCm LaunchConfig (txl.rocm.LaunchConfig)"
            )
        if kernel_attrs is not None and not isinstance(kernel_attrs, KernelAttributes):
            raise TypeError("kernel_attrs must be a CUDA KernelAttributes")
        if context.entry is not None:
            raise RuntimeError("a txl.kernel must declare exactly one device_entry")
        if not context.builder.frames[-1].same_as(context.function_frame):
            raise RuntimeError(
                "device_entry must be at function scope, outside TIR branches and loops"
            )
        if len(launch.block) != 1:
            raise ValueError("tirx-lite requires a one-dimensional block")
        nthreads = _integer(launch.block[0])
        if nthreads is None or nthreads % 32 or not 32 <= nthreads <= 1024:
            raise ValueError("tirx-lite block must be a static multiple of 32 between 32 and 1024")
        min_blocks = kernel_attrs.min_blocks_per_sm if kernel_attrs is not None else None
        self.session = Session(context.name, nthreads // 32, min_blocks)
        self.session.params = context.params
        self.session.launch = launch
        self.session.kernel_attrs = kernel_attrs
        self.frame = I.device_entry(
            launch=launch, kernel_attrs=kernel_attrs, backend_config=backend_config
        )
        self.closed = False
        self.managed = False
        self.frame.__enter__()
        context.entry = self
        _TLS.session = self.session

        def index(name, value):
            return I.bind_(value, name=name)

        cta_ids = [index("b" + axis, I.cuda.block_idx(axis)) for axis in "xyz"[: len(launch.grid)]]
        if len(cta_ids) == 1:
            self.session.cta_id = cta_ids[0]
        else:
            from tvm_ffi import convert

            self.session.cta_id = convert(cta_ids)
        self.session.warp_scope_id = index("warp_id", I.cuda.warp_id())
        self.session.lane_id = index("lane_id", I.cuda.lane_id())
        self.session.thread_id = index("thread_id", I.cuda.linear_thread_id())

    def _init_rocm(self, context, launch, kernel_attrs, backend_config):
        """Open the ROCm entry: ordinary launch_thread regions, wave64 coordinates.

        The AMDGPU path has no native launch lowering; blockIdx.* and threadIdx.x
        regions carry the launch, and KernelAttributes become function attributes
        (``rocm.llvm_fn_attrs``) plus target ``llvm-options`` (``Kernel.compile``).
        """
        from tvm_tirx.backend.rocm import launch as rocm_launch
        from tvm_tirx.backend.rocm.script import AmdgcnNamespace

        if kernel_attrs is None:
            kernel_attrs = rocm_launch.KernelAttributes()
        if not isinstance(kernel_attrs, rocm_launch.KernelAttributes):
            raise TypeError("a ROCm entry takes kernel_attrs=txl.rocm.KernelAttributes(...)")
        if backend_config is not None:
            raise ValueError("backend_config is a CUDA setting; ROCm entries take kernel_attrs")
        if context.entry is not None:
            raise RuntimeError("a txl.kernel must declare exactly one device_entry")
        if not context.builder.frames[-1].same_as(context.function_frame):
            raise RuntimeError(
                "device_entry must be at function scope, outside TIR branches and loops"
            )
        session = RocmSession(context.name, launch.waves, kernel_attrs)
        session.params = context.params
        session.launch = launch
        self.session = session
        self.frame = None
        self.closed = False
        self.managed = False
        attrs = {"tirx.noalias": bool(kernel_attrs.noalias)}
        fn_attrs = kernel_attrs.function_attrs()
        if fn_attrs:
            attrs["rocm.llvm_fn_attrs"] = fn_attrs
        I.func_attr(attrs)
        context.entry = self
        _TLS.session = session

        def open_region(tag, extent):
            frame = I.launch_thread(tag, extent)
            var = frame.__enter__()
            session.frames.append(frame)
            return var

        cta_ids = [
            open_region("blockIdx." + axis, extent) for axis, extent in zip("xyz", launch.grid)
        ]
        if len(cta_ids) == 1:
            session.cta_id = cta_ids[0]
        else:
            from tvm_ffi import convert

            session.cta_id = convert(cta_ids)
        tid = open_region("threadIdx.x", launch.block)
        session.thread_id = tid
        session.warp_scope_id = I.bind_(AmdgcnNamespace.readfirstlane(tid // 64), name="wave_id")
        session.lane_id = I.bind_(tid % 64, name="lane_id")

    def __enter__(self):
        if self.closed or self.managed:
            raise RuntimeError("device_entry cannot be entered more than once")
        self.managed = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.closed:
            return
        try:
            if self.session.platform == "rocm":
                if exc_type is None and self.session.specialize is not None:
                    self.session.specialize.finalize()
                for frame in reversed(self.session.frames):
                    frame.__exit__(exc_type, exc_value, traceback)
                return
            if exc_type is None:
                if self.session.specialize is not None:
                    self.session.specialize.finalize()
                if self.session.pool is not None:
                    self.session.pool.commit()
            self.frame.__exit__(exc_type, exc_value, traceback)
        finally:
            self.closed = True
            _TLS.session = None


def device_entry(*, launch, kernel_attrs=None, backend_config=None):
    """Start the kernel's device region with an explicit launch configuration.

    ``launch`` is a CUDA ``txl.cuda.LaunchConfig`` or a ROCm ``txl.rocm.LaunchConfig``
    (gfx950: 1-D block of whole 64-lane waves, ``kernel_attrs=txl.rocm.KernelAttributes``).

    A flat call covers the remainder of the traced function. A ``with`` block
    closes the region explicitly and permits subsequent host statements. Host
    preparation belongs before entry; launch operands can refer directly to
    function parameters. Exactly one top-level entry is required per kernel.

    The block must be a static, one-dimensional multiple of 32, between 32 and
    1024. Grid and cluster can be multidimensional. ``kernel_attrs`` supplies
    compile-time CUDA attributes, including the occupancy contract used by
    specialized warp roles.
    """
    context = getattr(_TLS, "trace", None)
    if context is None:
        raise RuntimeError("device_entry is only valid inside a @txl.kernel body")
    return _DeviceEntry(context, launch, kernel_attrs, backend_config)


def kernel(*, allowed_func_calls: tuple[str, ...] = (), check_ir: bool = True, **obsolete):
    """Trace a host function containing one explicit ``txl.device_entry``.

    Annotations bind the host entry's ABI. The function prepares host values
    and declares its launch configuration in the body, using those parameters
    directly. Only values used by the device body become device parameters.
    """

    if obsolete:
        raise TypeError(
            f"Unsupported txl.kernel options {tuple(obsolete)}; set BackendConfig on "
            "the compile Target or device_entry(backend_config=...)"
        )

    def decorator(fn):
        sig = inspect.signature(fn)
        params = {}
        previous_trace = getattr(_TLS, "trace", None)
        previous_session = getattr(_TLS, "session", None)
        function_loc = None
        try:
            _TLS.trace = None
            _TLS.session = None
            with IRBuilder() as ib:
                tracer = ib.line_trace_scope(exclude_paths=(_TXL_SOURCE_ROOT,))
                code = getattr(fn, "__code__", None)
                if code is not None:
                    function_loc = tracer.source_loc(code.co_filename, code.co_firstlineno)
                with I.function_():
                    I.func_name_(fn.__name__)
                    I.func_attr({"global_symbol": fn.__name__})
                    args, kwargs = [], {}
                    for pname, param in sig.parameters.items():
                        if param.annotation is inspect.Parameter.empty:
                            raise TypeError(f"kernel parameter {pname!r} needs an annotation")
                        value = _declare_param(pname, param.annotation)
                        params[pname] = value
                        if param.kind is inspect.Parameter.KEYWORD_ONLY:
                            kwargs[pname] = value
                        else:
                            args.append(value)
                    context = _TraceContext(fn.__name__, params, ib)
                    _TLS.trace = context
                    with tracer:
                        try:
                            fn(*args, **kwargs)
                        except BaseException:
                            if context.entry is not None:
                                context.entry.__exit__(*sys.exc_info())
                            raise
                        if context.entry is None:
                            raise RuntimeError("a txl.kernel must declare exactly one device_entry")
                        context.entry.__exit__(None, None, None)
                    session = context.entry.session
            func = ib.get()
        finally:
            _TLS.trace = previous_trace
            _TLS.session = previous_session
        if function_loc is not None:
            func = func.with_body(func.body, loc=function_loc)
        if session.specialize is not None:
            # Keep adjacent role guards mutually exclusive after tracing.
            func = session.specialize.chain_dispatch(func)
        if check_ir:
            from .low_level_ir import check_low_level_ir

            check_low_level_ir(func, allowed_func_calls=allowed_func_calls)
        return Kernel(func, session)

    return decorator


def cta_id():
    """Return the entry's CTA index, or its Array of indices for a multidimensional grid."""
    return current().cta_id


def thread_id():
    """Flattened CTA-local thread id owned by the current kernel entry."""
    return current().thread_id


def warp_id():
    """Warp-uniform CTA-local id owned by the current kernel entry (CUDA, 32 lanes)."""
    return current().warp_id()


def wave_id():
    """Wave-uniform workgroup-local wave id of a ROCm entry (64 lanes)."""
    session = current()
    if session.platform != "rocm":
        raise RuntimeError("txl.wave_id() is the ROCm 64-lane wave; on CUDA use txl.warp_id()")
    return session.wave_id()


def lane_id():
    """Warp-local lane id owned by the current kernel entry."""
    return current().lane_id
