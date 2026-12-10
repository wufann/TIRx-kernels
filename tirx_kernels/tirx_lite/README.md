# tirx-lite authoring guide

tirx-lite (txl) is the canonical source language for kernels in this package. It is a
traced, PTX-level DSL over TIRx:

```python
# Do not enable `from __future__ import annotations` in a tirx-lite module. tirx-lite
# reads live annotations while tracing the function at decoration time.
import tirx_kernels.tirx_lite as txl


@txl.kernel()
def zero(out: txl.Tensor((txl.int64(),), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))
```

`@txl.kernel` returns a `txl.Kernel`. Its principal views are:

- `zero.func`: the pre-lowering TIRx `Function` used by analysis tools and
  package runners;
- `zero.mod`: an `IRModule` containing that function;
- `zero.compile()`: a runnable module compiled through the TIRx pipeline.

## Authoring contract

- Kernel entries use `@txl.kernel`; parser entry points and raw TIRx builder
  forwarding are not part of the author-facing API.
- Native `txl.Tensor`, `txl.Ptr`, and scalar type annotations define the entry ABI.
  TensorMap descriptors use `txl.Ptr(txl.TensorMap)`.
- Ordinary tensors use `txl.alloc_tensor(...)` and `txl.decl_tensor(...)` with
  the default layout. `txl.alloc_local(...)` is the shorthand for
  `txl.alloc_tensor(..., scope="local")`; writable scalars use `txl.local_scalar`.
  Tensor memory uses raw columns and PTX operations rather than `scope="tmem"`.
- `txl.cta_id`, `txl.warp_id`, `txl.lane_id`, and `txl.thread_id` are the entry-owned
  coordinates. `txl.specialize()` defines named warp roles when the schedule is
  warp-specialized.
- Shared memory is owned by `txl.smem_pool()`. An allocation's `.data` pointer
  already includes its pool offset, so `data=t.data` aliases `t` itself; read the
  byte offset with `smem.offset_of(t)`. PTX and CUDA instructions are spelled
  through `txl.ptx` and `txl.cuda`; higher-level reusable instruction sequences
  live under `txl.idioms`.
- Every kernel is checked against the low-level IR contract when it is traced.
  Keep the default `check_ir=True`. `allowed_func_calls` is only for a task that
  explicitly owns a named runtime-call exception.
- Statements and instruction calls traced from file-backed Python code carry
  TIRx source spans pointing to the kernel or helper line that emitted them;
  the resulting `Function` points to the `@txl.kernel` declaration.

You can learn tirx-lite APIs and complete implementation patterns from the canonical
modules under `tirx_kernels/`. Do not copy API spellings from historical TIRx
parser kernels.

## Native types and tracing

`txl.Tensor` and `txl.Ptr` are the native TIRx types. Tensor arguments accept
PyTorch tensors directly. Their dtype, rank, and shape constraints are checked
by the compiled host function, including when using the standalone CUDA host
backend. No Python shape-checking or data-pointer extraction wrapper is added.
Use `.data` for a tensor's base pointer and `.ptr_to(indices)` for an indexed
pointer. `Ptr` parameters retain the native raw-pointer calling convention.

Use standard dtype strings such as `"float16"`, `"bfloat16"`, and `"uint32"`,
and native enum members such as `txl.SwizzleMode.SWIZZLE_128B_ATOM` for swizzles.
Warp intrinsics retain their native `gpu_warp_*` names, and storage synchronization
uses `gpu_storage_sync`. `local_scalar` is forwarded directly to the native builder.

Use distinct symbolic dimensions for independent extents. Reuse the same Var
when tensors must agree or a dimension must equal a scalar argument:

```python
rows = txl.Var("rows", txl.int32)
cols = txl.Var("cols", txl.int32)

@txl.kernel()
def zero_matrix(
    out: txl.Tensor((rows, cols), txl.float32),
    rows: rows,
    cols: cols,
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=rows, block=32))
    with txl.serial((cols + 31) // 32) as iteration:
        col = iteration * 32 + txl.thread_id()
        with txl.if_(col < cols), txl.then_():
            txl.ptx.st.global_.f32(out.ptr_to([txl.cta_id(), col]), txl.float32(0))
```

Primitive expressions follow the native signatures: `txl.reinterpret(value,
ty=txl.uint32)`, `txl.cast(value, "int32")`, and
`txl.tensor_store(tensor, indices, value)`. Byte offsets specify their result
pointer type: `txl.ptr_byte_offset(ptr, offset, ty=txl.Ptr(txl.uint32, ptr.ty.scope))`.

The kernel decorator uses `IRBuilder.line_trace_scope` for source locations.
Native script APIs automatically insert void calls whenever an IRBuilder is
active, independently of line tracing; non-void expressions remain values.
Emission and source locations also work for helpers using the native `T` namespace. Instruction policies specific to lite remain in lite.
Ordinary Python control flow still executes while constructing the kernel;
`with txl.serial(...)` and `with txl.if_(...)` construct runtime control flow.
Control flow uses the native TIRx names directly: `if_`, `then_`, `else_`,
`while_`, `break_`, `continue_`, and `return_`. Enter `then_()` and optional
`else_()` frames inside `if_(condition)`:

```python
with txl.if_(condition):
    with txl.then_():
        ...
    with txl.else_():
        ...
```

## Launch configuration

Declare `txl.device_entry` inside the function with
`launch=txl.cuda.LaunchConfig(grid=..., block=..., cluster=...)` and optional
`kernel_attrs=txl.cuda.KernelAttributes(...)` for compile-time CUDA kernel attributes.
`grid` counts CTAs and `cluster` counts CTAs per cluster; `block` is a static
one-dimensional multiple of 32 in tirx-lite.
The raw TIRx API also supports three-dimensional blocks.

Launch expressions refer directly to the function's bound ABI parameters:

```python
@txl.kernel()
def zero(out: txl.Tensor((txl.int64(),), "float32"), n: "int32"):
    txl.device_entry(
        launch=txl.cuda.LaunchConfig(grid=(n + 127) // 128, block=128),
        kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
    )
    i = txl.cta_id() * 128 + txl.thread_id()
    with txl.if_(i < n), txl.then_():
        txl.ptx.st.global_.f32(out.ptr_to([i]), txl.float32(0))
```

A flat `txl.device_entry(...)` opens the device region for the remainder of the
traced function. Use `with txl.device_entry(...):` for an explicit boundary;
statements after the block run on the host. Each kernel requires exactly one
entry at function scope, outside TIR branches and loops. Device coordinate,
specialization, and shared-memory-pool helpers require an active device region.

Host preparation belongs before entry. For example, a normal helper can allocate
and encode TensorMap descriptors and return them to the function:

```python
@txl.kernel()
def kernel(a: txl.Tensor((txl.int64(),), "bfloat16"), num_ctas: "int32"):
    descriptors = prepare_descriptors(a)
    with txl.device_entry(launch=txl.cuda.LaunchConfig(grid=num_ctas, block=384)):
        kernel_body(a, descriptors)
```

The function is traced once at decoration time. Its emitted host code computes
launch values and prepares descriptors on each runtime invocation. Parameters
used only by launch configuration remain host arguments; only device-body
dependencies become GPU kernel parameters. The external call signature stays
the same when the grid changes between invocations.

The decorator accepts `allowed_func_calls` and `check_ir`. It no longer
accepts launch configuration or host preparation callbacks, and `host` is not a
special injected parameter. Move former launch factories into `device_entry`
and call preparation helpers directly from the function body.

The no-argument coordinate helpers remain entry-owned. `cta_id()` returns a
scalar for a one-dimensional authored grid and an array for a two- or
three-dimensional grid. Explicit hardware coordinates are also available as
`txl.cuda.block_idx("x")`, `txl.cuda.cluster_cta_id("x")`, and the other finite
CUDA index calls. Coordinates do not supply launch extents.

## Selecting shared-memory descriptors

`SmemDescriptor` and `KDesc` implement TVM's `__tvm_ffi_object__` conversion
protocol, so an FFI-backed expression constructor such as `txl.Select` accepts
either wrapper directly. Inside a kernel, given compatible tile views and a
runtime condition `choose_a`:

```python
a_desc = a_tile.mma_desc(major="k", mma_k=16)
b_desc = b_tile.mma_desc(major="k", mma_k=16)
selected = txl.Select(choose_a, a_desc, b_desc)
```

The conversion uses the existing scalar accessor for each type:

| Wrapper | Construction | Explicit scalar accessor |
| --- | --- | --- |
| `SmemDescriptor` | `txl.SmemDescriptor()`, then `.init(...)` | `.desc` |
| `KDesc` | `tile.mma_desc(...)` or the first result of `tile.encode(...)` | `.value` |

Both accessors remain available, and either `Select` arm may use an explicit
scalar expression. Initialize both descriptors before evaluating the selection;
conversion reads their local storage and does not initialize or snapshot it.

`selected` is a `uint64` IR expression usable as a raw MMA descriptor operand.
It does not carry `KDesc.k_step` or `KDesc.major`. Both candidates must match the
consuming instruction's operand layout and format. To select a nonzero k-tile,
apply each descriptor's offset before selection, for a trace-time integer `kp`:

```python
a_desc, a_off = a_tile.encode(major="k", mma_k=16)
b_desc, b_off = b_tile.encode(major="k", mma_k=16)
selected = txl.Select(choose_a, a_desc + a_off(kp), b_desc + b_off(kp))
```

## CUDA compiler settings

Pass the nested `backend_config` mapping to the factory and place it in the compile Target.
`txl.cuda.BackendConfig` is a `TypedDict` helper returning an ordinary dictionary:

```python
import tvm_tirx

config = {"cuda": txl.cuda.BackendConfig(
    arch="sm_100a", compiler="nvrtc",
    nvrtc=["--use_fast_math", "--ftz=false"],
)}
kernel = make_kernel(..., backend_config=config)
target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a", "backend_config": config})
executable = kernel.compile(target=target)
```

A factory that chooses Python code by architecture resolves its architecture
before tracing and records it on `txl.device_entry(..., backend_config=config)`.
Factories can use `runner.resolve_backend_config` to pin that architecture while
leaving unspecified compiler defaults inheritable. Entry keys override Target/tag
settings, which override backend defaults. Each toolchain
argument list replaces the inherited list, and `[]` clears it.

Registered `get_kernel`, `run_test`, and `prepare_bench` functions receive
`backend_config` as a keyword argument. `prepare_kernel_bench` requires an
explicit architecture for CPU preparation and defaults to NVCC. The prepared
benchmark carries that configuration into its GPU stage. Decorate cached
factories with `runner.cache_backend_config`; it keys the cache on stable JSON
snapshots, including the resolved architecture and target defaults. Compiler
settings do not belong in `prepare_data` unless it chooses architecture-dependent
data or descriptors.

The test, benchmark, and remote benchmark CLIs accept, for example,
`--backend-config '{"cuda":{"compiler":"nvcc","nvcc":["--ftz=false"]}}'`.
Remote requests serialize the same nested mapping; their architecture must agree
with the assigned server. Configuration boundaries copy mutable input lists.

## ROCm (gfx950)

A kernel targets AMD Instinct MI350X / MI355X (CDNA4) by declaring a ROCm launch:

```python
import tirx_kernels.tirx_lite as txl


@txl.kernel()
def rotate(src: txl.Tensor((1024,), "int32"), dst: txl.Tensor((1024,), "int32")):
    txl.device_entry(
        launch=txl.rocm.LaunchConfig(grid=1, block=256),  # 1-D block of whole 64-lane waves
        kernel_attrs=txl.rocm.KernelAttributes(),
    )
    tid, w, lane = txl.thread_id(), txl.wave_id(), txl.lane_id()
    lds = txl.alloc_tensor((1024,), "int32", scope="shared")
    v = txl.alloc_local((4,), "int32")
    txl.tensor_store(v, [txl.Ramp(0, 1, 4)], txl.amdgcn.load(src.ptr_to([tid * 4]), "int32x4"))
    txl.amdgcn.store(lds.ptr_to([((w + 1) % 4) * 256 + lane * 4]), v[txl.Ramp(0, 1, 4)])
    txl.amdgcn.s_waitcnt(lgkmcnt=0)
    txl.amdgcn.s_barrier()
    txl.tensor_store(v, [txl.Ramp(0, 1, 4)], txl.amdgcn.load(lds.ptr_to([tid * 4]), "int32x4"))
    txl.amdgcn.store(dst.ptr_to([tid * 4]), v[txl.Ramp(0, 1, 4)])


f = rotate.compile()  # target defaults to {"kind": "rocm", "mcpu": "gfx950", ...}
asm = rotate.source()  # gfx950 assembly
```

- The entry opens ordinary ``blockIdx.*`` / ``threadIdx.x`` regions. ``txl.cta_id()``,
  ``txl.thread_id()``, ``txl.wave_id()`` (64-lane wave, made wave-uniform with
  ``v_readfirstlane``) and ``txl.lane_id()`` (0..63) are the coordinates. ``txl.warp_id()``
  is the 32-lane CUDA warp and raises on a ROCm entry.
- Instructions are spelled through ``txl.amdgcn`` (``tvm_tirx.backend.rocm.amdgcn``): MFMA
  and scaled MFMA, ``load`` / ``store`` (``ds_read_b*`` / ``ds_write_b*`` for LDS,
  ``global_load`` / ``global_store`` for global memory, picked from the pointer), ``buffer_load``
  / ``buffer_store``, ``global_load_lds`` / ``buffer_load_lds`` (DMA into LDS), ``s_waitcnt``,
  ``s_barrier``, ``s_setprio``, ``sched_group_barrier``, cross-lane ``update_dpp`` (controls in
  ``txl.amdgcn.DPP``) / ``ds_bpermute`` / ``ds_swizzle`` / ``permlane16_swap`` /
  ``permlane32_swap`` / ``readlane``, transcendentals ``exp2`` / ``log2`` / ``rcp`` / ``rsq``,
  ``readfirstlane``, ``asm``. The low-level
  IR contract applies unchanged: global and LDS memory is only touched by these
  instructions; register tensors are indexed directly. Bind value-returning instructions to
  a register tensor with ``txl.tensor_store`` so each runs once.
- ``txl.rocm.KernelAttributes`` holds code-generation settings: ``agpr_accumulators=True``
  keeps MFMA accumulators in AGPRs (function attribute plus the backend option that the
  default ``Kernel.compile()`` target carries), ``waves_per_eu``, raw ``llvm_fn_attrs`` and
  ``llvm_options``.
- LDS: allocate each buffer with ``txl.alloc_tensor(shape, dtype, scope="shared")`` -- one
  allocation per pipeline stage, so LLVM can tell a DMA into one stage from a read of another.
  ``txl.smem_pool()`` (the CUDA descriptor pool) is not available on ROCm.
- ``txl.specialize()`` roles own 64-lane wave ranges: ``sp.role(name, waves=[...], prio=...)``
  dispatches on ``txl.wave_id()`` (scalar branches); ``txl.wave_id_in_role()`` and
  ``txl.tid_in_role()`` are role-relative. ``prio=`` raises the wave priority (``s_setprio``)
  for the role body. CDNA has no ``setmaxnreg``, so ``regs=``, ``warpgroup`` and
  ``register_scope`` raise.
- ``txl.rocm.LdsRing`` drives a multi-stage LDS ring at trace time: ``issued(stage, loads)``
  records the stage's DMAs (``other_loads(n)`` other vector loads), ``acquire(stage)`` emits the
  loosest ``s_waitcnt vmcnt`` that covers it plus ``s_barrier`` and returns its buffers. A slot
  can be split into ``regions`` that are filled and released separately (``issued(stage, n,
  region)``, ``sync((stage, region), ...)``, ``read(stage, region)``). The ring rejects, at trace
  time, reading a region before a sync covered its loads and refilling a region read since the
  last barrier. ``txl.rocm.interleave(n_mfma, fillers, lead=...)`` emits the "N MFMAs, one
  filler" ``sched_group_barrier`` pattern.
- ``txl.rocm.PingPong(txl.wave_id(), num_waves=8)`` runs the waves as two groups one phase
  apart: ``pp.run(program)`` traces ``program(group)`` per group, whose ``with pp.memory():`` /
  ``with pp.compute():`` phases each end in ``s_barrier`` (compute phases under ``s_setprio``);
  group 1 starts with one extra barrier and group 0 ends with one, so one group's memory phase
  overlaps the other's MFMAs. The groups must emit the same phase sequence (checked at trace
  time). ``pp.run(program, per_group=False)`` traces one copy of ``program`` for both groups
  with ``group`` a runtime value.

The canonical ROCm kernels are ``tirx_kernels/rocm/txl_bf16_gemm.py`` and
``txl_mxfp4_gemm.py``; ``txl_bf16_gemm_pingpong.py`` and ``txl_mxfp4_gemm_pingpong.py`` are
the same GEMMs on the 8-wave ``PingPong`` schedule (faster); ``txl_bf16_gemm_rowsplit.py``
refills its LDS ring by regions (``LdsRing(..., regions=...)``) for 1.5 stages of DMA
lookahead, the fastest BF16 kernel on full grids.
