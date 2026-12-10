# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""TIRx-lite on ROCm: the gfx950 entry, its guards, and the txl GEMMs.

Tracing needs no GPU; the correctness cases run on a gfx950 GPU only.
Run with ``pytest -o addopts="" tests/rocm``. No ``from __future__ import annotations``:
tirx-lite reads the live annotations of kernel parameters.
"""

import pytest

import tirx_kernels.tirx_lite as txl
from tirx_kernels.tirx_lite.low_level_ir import LowLevelIRContractError

torch = pytest.importorskip("torch")


def _is_gfx950() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"


requires_gfx950 = pytest.mark.skipif(not _is_gfx950(), reason="requires a gfx950 GPU")


def _launch(**kwargs):
    return txl.rocm.LaunchConfig(grid=kwargs.pop("grid", 2), block=kwargs.pop("block", 128))


def test_rocm_entry_traces_waves_and_attributes():
    @txl.kernel()
    def k(out: txl.Tensor((256,), "int32")):
        txl.device_entry(
            launch=_launch(),
            kernel_attrs=txl.rocm.KernelAttributes(agpr_accumulators=True, waves_per_eu=2),
        )
        v = txl.alloc_local((1,), "int32")
        txl.tensor_store(v, [0], txl.wave_id() * 64 + txl.lane_id())
        txl.amdgcn.store(out.ptr_to([txl.cta_id() * 128 + txl.thread_id()]), v[0])

    assert repr(k) == "<txl.kernel k waves=2>"
    attrs = k.func.attrs
    assert attrs["rocm.llvm_fn_attrs"]["amdgpu-agpr-alloc"] == "256"
    assert attrs["rocm.llvm_fn_attrs"]["amdgpu-waves-per-eu"] == "2,2"
    assert k.default_target()["llvm-options"] == ["amdgpu-mfma-vgpr-form=0"]
    text = k.func.script()
    assert "threadIdx.x" in text and "blockIdx.x" in text and "readfirstlane" in text


@pytest.mark.parametrize(
    ("body", "message"),
    [(lambda: txl.warp_id(), "txl.wave_id"), (lambda: txl.smem_pool(), "alloc_tensor")],
)
def test_cuda_only_apis_explain_themselves(body, message):
    with pytest.raises(RuntimeError, match=message):

        @txl.kernel()
        def k(out: txl.Tensor((64,), "int32")):
            txl.device_entry(launch=_launch(grid=1, block=64))
            body()


def test_contract_rejects_plain_lds_access():
    """LDS (and global) accesses must be explicit txl.amdgcn instructions."""
    with pytest.raises(LowLevelIRContractError):

        @txl.kernel()
        def k(out: txl.Tensor((64,), "int32")):
            txl.device_entry(launch=_launch(grid=1, block=64))
            lds = txl.alloc_tensor((64,), "int32", scope="shared")
            v = txl.alloc_local((1,), "int32")
            txl.tensor_store(v, [0], lds[txl.lane_id()])
            txl.amdgcn.store(out.ptr_to([txl.lane_id()]), v[0])


def test_rocm_entry_rejects_partial_waves():
    with pytest.raises(ValueError, match="multiple of 64"):
        txl.rocm.LaunchConfig(grid=1, block=96)


@requires_gfx950
def test_txl_bf16_gemm():
    from tirx_kernels.rocm.txl_bf16_gemm import make_bf16_gemm

    M, N, K = 512, 256, 512
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    bt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    f = make_bf16_gemm(M, N, K).compile()
    f(a.view(torch.int16).flatten(), bt.view(torch.int16).flatten(), c.view(torch.int32).flatten())
    torch.cuda.synchronize()
    ref = (a @ bt.T).float()
    assert ((c.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2


@requires_gfx950
@pytest.mark.parametrize(
    ("tile", "K"),
    [
        ((256, 256, 64), 128),
        ((256, 256, 64), 512),
        ((128, 256, 64), 512),
        ((128, 128, 128), 512),
        ((256, 192, 64), 512),  # N = 256: the second tile column is partial (64 of 192)
    ],
)
def test_txl_bf16_gemm_pingpong(tile, K):
    from tirx_kernels.rocm.txl_bf16_gemm_pingpong import make_bf16_gemm_pingpong

    M, N = 512, 256
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    bt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    f = make_bf16_gemm_pingpong(M, N, K, *tile).compile()
    f(a.view(torch.int16).flatten(), bt.view(torch.int16).flatten(), c.view(torch.int32).flatten())
    torch.cuda.synchronize()
    ref = (a @ bt.T).float()
    assert ((c.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2


@requires_gfx950
def test_txl_mxfp4_gemm():
    from tirx_kernels.rocm.mxfp4_gemm import random_mxfp4, shuffle_scales
    from tirx_kernels.rocm.txl_mxfp4_gemm import make_mxfp4_gemm

    M, N, K = 512, 256, 1024
    gen = torch.Generator().manual_seed(0)
    pa, sa, da = random_mxfp4(M, K, gen)
    pb, sb, db = random_mxfp4(N, K, gen)
    ins = [
        x.cuda().view(torch.int32).flatten()
        for x in (pa, pb, shuffle_scales(sa), shuffle_scales(sb))
    ]
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    make_mxfp4_gemm(M, N, K).compile()(*ins, c.view(torch.int32).flatten())
    torch.cuda.synchronize()
    ref = (da.cuda() @ db.cuda().T).float()
    assert ((c.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2


@requires_gfx950
@pytest.mark.parametrize("K", [256, 1024])
def test_txl_bf16_gemm_rowsplit(K):
    from tirx_kernels.rocm.txl_bf16_gemm_rowsplit import make_bf16_gemm_rowsplit

    M, N = 512, 256
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    bt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    f = make_bf16_gemm_rowsplit(M, N, K).compile()
    f(a.view(torch.int16).flatten(), bt.view(torch.int16).flatten(), c.view(torch.int32).flatten())
    torch.cuda.synchronize()
    ref = (a @ bt.T).float()
    assert ((c.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2


@requires_gfx950
@pytest.mark.parametrize(("tile", "K"), [(256, 512), (256, 2048), (128, 2048)])
def test_txl_mxfp4_gemm_pingpong(tile, K):
    from tirx_kernels.rocm.mxfp4_gemm import random_mxfp4, shuffle_scales
    from tirx_kernels.rocm.txl_mxfp4_gemm_pingpong import make_mxfp4_gemm_pingpong

    M, N = 512, 256
    gen = torch.Generator().manual_seed(0)
    pa, sa, da = random_mxfp4(M, K, gen)
    pb, sb, db = random_mxfp4(N, K, gen)
    ins = [
        x.cuda().view(torch.int32).flatten()
        for x in (pa, pb, shuffle_scales(sa), shuffle_scales(sb))
    ]
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    make_mxfp4_gemm_pingpong(M, N, K, tile, tile).compile()(*ins, c.view(torch.int32).flatten())
    torch.cuda.synchronize()
    ref = (da.cuda() @ db.cuda().T).float()
    assert ((c.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2


KT_RING = 6


def _region_ring_kernel():
    """Two waves stream KT_RING stages through a 2-slot ring whose slots have two regions,
    refilled at two barriers per stage. Each wave DMAs half of every region and reads the half
    the other wave loaded, so a missing wait or barrier shows up as a wrong sum."""

    @txl.kernel()
    def ring_sum(X: txl.Tensor((KT_RING * 256,), "int32"), out: txl.Tensor((128,), "int32")):
        txl.device_entry(launch=txl.rocm.LaunchConfig(grid=1, block=128))
        w, lane = txl.wave_id(), txl.lane_id()
        slots = [
            {r: txl.alloc_tensor((128,), "int32", scope="shared") for r in "ab"} for _ in range(2)
        ]
        ring = txl.rocm.LdsRing(slots, regions=("a", "b"))
        acc = txl.alloc_local((1,), "int32")
        v = txl.alloc_local((1,), "int32")
        txl.tensor_store(acc, [0], txl.int32(0))

        def fill(stage, region):
            base = stage * 256 + (0 if region == "a" else 128) + w * 64
            txl.amdgcn.buffer_load_lds(
                X.ptr_to([0]),
                KT_RING * 256 * 4,
                ring.slot(stage, region).ptr_to([w * 64]),
                lane * 4,
                base * 4,
                4,
            )
            ring.issued(stage, 1, region)

        def consume(buf):
            txl.tensor_store(v, [0], txl.amdgcn.load(buf.ptr_to([(1 - w) * 64 + lane]), "int32"))
            txl.tensor_store(acc, [0], acc[0] + v[0])

        for st in range(2):
            fill(st, "a")
            fill(st, "b")
        ring.sync((0, "a"))
        consume(ring.read(0, "a"))
        for k in range(KT_RING):
            ring.sync((k, "b"))  # (k, "a") was read before this barrier
            if k + 2 < KT_RING:
                fill(k + 2, "a")
            consume(ring.read(k, "b"))
            if k + 1 < KT_RING:
                ring.sync((k + 1, "a"))  # (k, "b") was read before this barrier
                if k + 2 < KT_RING:
                    fill(k + 2, "b")
                consume(ring.read(k + 1, "a"))
        txl.amdgcn.store(out.ptr_to([w * 64 + lane]), acc[0])

    return ring_sum


def test_region_ring_waits_are_partial():
    """Each barrier waits only for the region it needs (compiles without a GPU)."""
    asm = _region_ring_kernel().source()
    assert asm.count("s_barrier") == 2 * KT_RING
    # steady state: two later loads may stay in flight behind the awaited region
    assert asm.count("s_waitcnt vmcnt(2)") >= 2 * (KT_RING - 2), asm


@requires_gfx950
def test_region_ring_sum():
    x = torch.randint(-1000, 1000, (KT_RING * 256,), dtype=torch.int32, device="cuda")
    out = torch.zeros(128, dtype=torch.int32, device="cuda")
    _region_ring_kernel().compile()(x, out)
    torch.cuda.synchronize()
    xs = x.view(KT_RING, 2, 2, 64).cpu()  # stage, region, wave half, lane
    expect = (xs.sum(dim=(0, 1))).flip(0).reshape(128)  # wave w reads half 1 - w
    assert torch.equal(out.cpu(), expect)


def _row_softmax_kernel():
    """Softmax over each 16-lane row (the column set of an MFMA 16x16 output row): row max
    and row sum by DPP rotates, exp2 / rcp on the transcendental unit."""

    @txl.kernel()
    def row_softmax(x: txl.Tensor((64,), "float32"), y: txl.Tensor((64,), "float32")):
        txl.device_entry(launch=txl.rocm.LaunchConfig(grid=1, block=64))
        lane = txl.lane_id()
        dpp = txl.amdgcn.DPP
        v = txl.alloc_local((1,), "float32")
        m = txl.alloc_local((1,), "float32")
        s = txl.alloc_local((1,), "float32")
        txl.tensor_store(v, [0], txl.amdgcn.load(x.ptr_to([lane]), "float32"))
        txl.tensor_store(m, [0], v[0])
        for k in (8, 4, 2, 1):
            txl.tensor_store(
                m, [0], txl.max(m[0], txl.amdgcn.update_dpp(m[0], m[0], dpp.row_ror(k)))
            )
        txl.tensor_store(v, [0], txl.amdgcn.exp2(v[0] - m[0]))
        txl.tensor_store(s, [0], v[0])
        for k in (8, 4, 2, 1):
            txl.tensor_store(s, [0], s[0] + txl.amdgcn.update_dpp(s[0], s[0], dpp.row_ror(k)))
        txl.amdgcn.store(y.ptr_to([lane]), v[0] * txl.amdgcn.rcp(s[0]))

    return row_softmax


def test_row_softmax_uses_dpp_and_trans_unit():
    asm = _row_softmax_kernel().source()
    for ins in ("row_ror:8", "v_exp_f32", "v_rcp_f32"):
        assert ins in asm, ins


@requires_gfx950
def test_row_softmax():
    x = torch.randn(64, device="cuda") * 4
    y = torch.empty_like(x)
    _row_softmax_kernel().compile()(x, y)
    torch.cuda.synchronize()
    ref = torch.softmax(x.view(4, 16) * torch.log(torch.tensor(2.0)), dim=1).view(64)
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-6)


def _fp8_widen_kernel(dtype):
    """8 fp8 codes per lane: one 8-byte load, a vector cast to f32, two 16-byte stores."""

    @txl.kernel()
    def widen(x: txl.Tensor((512,), dtype), y: txl.Tensor((512,), "float32")):
        txl.device_entry(launch=txl.rocm.LaunchConfig(grid=1, block=64))
        lane = txl.lane_id()
        v = txl.alloc_local((8,), "float32")
        codes = txl.amdgcn.load(x.ptr_to([lane * 8]), f"{dtype}x8")
        txl.tensor_store(v, [txl.Ramp(0, 1, 8)], txl.cast(codes, "float32x8"))
        txl.amdgcn.store(y.ptr_to([lane * 8]), v[txl.Ramp(0, 1, 4)])
        txl.amdgcn.store(y.ptr_to([lane * 8 + 4]), v[txl.Ramp(4, 1, 4)])

    return widen


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_widen_uses_hardware_conversion(dtype):
    asm = _fp8_widen_kernel(dtype).source()
    suffix = "fp8" if dtype == "float8_e4m3fn" else "bf8"
    assert asm.count(f"v_cvt_pk_f32_{suffix}") == 4


@requires_gfx950
@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_widen(dtype):
    """All 256 codes twice: zero, subnormals and NaN included."""
    codes = torch.arange(512, dtype=torch.int32, device="cuda").to(torch.uint8)
    x = codes.view(getattr(torch, dtype))
    y = torch.empty(512, device="cuda")
    _fp8_widen_kernel(dtype).compile()(x, y)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, x.float(), rtol=0, atol=0, equal_nan=True)


def _fp8_reinterpret_kernel():
    """fp8 bytes loaded as int32 words, reinterpreted as fp8 vectors, then cast."""

    @txl.kernel()
    def widen(x: txl.Tensor((128,), "int32"), y: txl.Tensor((512,), "float32")):
        txl.device_entry(launch=txl.rocm.LaunchConfig(grid=1, block=64))
        lane = txl.lane_id()
        w = txl.alloc_local((2,), "int32")
        v = txl.alloc_local((8,), "float32")
        txl.tensor_store(w, [txl.Ramp(0, 1, 2)], txl.amdgcn.load(x.ptr_to([lane * 2]), "int32x2"))
        codes = txl.reinterpret(w[txl.Ramp(0, 1, 2)], ty="float8_e4m3fnx8")
        txl.tensor_store(v, [txl.Ramp(0, 1, 8)], txl.cast(codes, "float32x8"))
        txl.amdgcn.store(y.ptr_to([lane * 8]), v[txl.Ramp(0, 1, 4)])
        txl.amdgcn.store(y.ptr_to([lane * 8 + 4]), v[txl.Ramp(4, 1, 4)])

    return widen


@requires_gfx950
def test_fp8_reinterpret_then_cast():
    codes = torch.arange(512, dtype=torch.int32, device="cuda").to(torch.uint8)
    y = torch.empty(512, device="cuda")
    kernel = _fp8_reinterpret_kernel()
    assert kernel.source().count("v_cvt_pk_f32_fp8") == 4
    kernel.compile()(codes.view(torch.int32), y)
    torch.cuda.synchronize()
    ref = codes.view(torch.float8_e4m3fn).float()
    torch.testing.assert_close(y, ref, rtol=0, atol=0, equal_nan=True)


def _ticket_kernel():
    """txl.amdgcn atomics, scoped store and the 8-bit transposing read through the proxy."""

    @txl.kernel()
    def k(
        counter: txl.Tensor((1,), "int32"),
        olds: txl.Tensor((256,), "int32"),
        src: txl.Tensor((128,), "int32"),
        dst: txl.Tensor((128,), "int32"),
    ):
        txl.device_entry(launch=txl.rocm.LaunchConfig(grid=4, block=64))
        lane = txl.lane_id()
        b = txl.cta_id()
        old = txl.alloc_local((1,), "int32")
        txl.tensor_store(
            old,
            [0],
            txl.amdgcn.atomic("add", counter.ptr_to([0]), 1, scope="agent", order="acq_rel"),
        )
        txl.amdgcn.store(olds.ptr_to([b * 64 + lane]), old[0], scope="agent")
        S = txl.alloc_tensor((128,), "int32", scope="shared")
        w = txl.alloc_local((2,), "int32")
        txl.tensor_store(w, [txl.Ramp(0, 1, 2)], txl.amdgcn.load(src.ptr_to([lane * 2]), "int32x2"))
        txl.amdgcn.store(S.ptr_to([lane * 2]), w[txl.Ramp(0, 1, 2)])
        txl.amdgcn.s_waitcnt(lgkmcnt=0)
        txl.amdgcn.s_barrier()
        txl.tensor_store(w, [txl.Ramp(0, 1, 2)], txl.amdgcn.ds_read_tr8_b64(S.ptr_to([lane * 2])))
        with txl.if_(b == 0), txl.then_():
            txl.amdgcn.store(dst.ptr_to([lane * 2]), w[txl.Ramp(0, 1, 2)], scope=None, nt=True)

    return k


def test_amdgcn_memory_ops_trace():
    asm = _ticket_kernel().source()
    for ins in ("global_atomic_add", "buffer_wbl2 sc1", "buffer_inv sc1", "ds_read_b64_tr_b8"):
        assert ins in asm, ins
    assert txl.amdgcn.CPOL.SYSTEM == 17


@requires_gfx950
def test_amdgcn_memory_ops():
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    olds = torch.zeros(256, dtype=torch.int32, device="cuda")
    rows = torch.randint(0, 256, (64, 8), dtype=torch.int32).to(torch.uint8)
    dst = torch.zeros(128, dtype=torch.int32, device="cuda")
    _ticket_kernel().compile()(counter, olds, rows.cuda().view(torch.int32).reshape(-1), dst)
    torch.cuda.synchronize()
    assert sorted(olds.tolist()) == list(range(256))
    got = dst.cpu().view(torch.uint8).reshape(64, 8)
    expected = torch.empty_like(got)
    for lane in range(64):
        base = lane // 16 * 16
        for e in range(8):
            expected[lane, e] = rows[base + 2 * e + (lane % 16) // 8, lane % 8]
    assert torch.equal(got, expected)


# ----------------------------------------------------------------------------- wave roles


def _roles_kernel(prio=2, chain=True):
    """Wave 0 fills LDS with 3 * x[:256]; waves 1..3 prefetch their part of x[64:] before the
    barrier and add the LDS slot of the next consumer wave after it:
    out[w, l] = 3 * x[(w + 1) % 3, l] + x[1 + w, l] (64-element rows)."""

    @txl.kernel()
    def roles(x: txl.Tensor((256,), "int32"), out: txl.Tensor((192,), "int32")):
        txl.device_entry(launch=txl.rocm.LaunchConfig(grid=1, block=256))
        lane = txl.lane_id()
        sp = txl.specialize(chain_dispatch=chain)
        producer = sp.role("producer", waves=[0])
        consumer = sp.role("consumer", waves=[1, 2, 3], prio=prio)
        S = txl.alloc_tensor((256,), "int32", scope="shared")
        v = txl.alloc_local((4,), "int32")
        with producer:
            txl.tensor_store(
                v, [txl.Ramp(0, 1, 4)], txl.amdgcn.load(x.ptr_to([lane * 4]), "int32x4")
            )
            for i in range(4):
                txl.tensor_store(v, [i], v[i] * 3)
            txl.amdgcn.store(S.ptr_to([lane * 4]), v[txl.Ramp(0, 1, 4)])
            txl.amdgcn.s_waitcnt(lgkmcnt=0)
        with consumer:
            txl.tensor_store(v, [1], txl.amdgcn.load(x.ptr_to([64 + txl.tid_in_role()]), "int32"))
        txl.amdgcn.s_barrier()
        with consumer:
            w = txl.wave_id_in_role()
            txl.tensor_store(
                v, [0], txl.amdgcn.load(S.ptr_to([((w + 1) % 3) * 64 + lane]), "int32")
            )
            txl.amdgcn.store(out.ptr_to([txl.tid_in_role()]), v[0] + v[1])

    return roles


def test_specialize_wave_roles_trace():
    k = _roles_kernel()
    text = k.func.script()
    # roles dispatch on the readfirstlane'd wave id; the consumer raises then restores priority
    assert "if wave_id == 0:" in text and "if wave_id >= 1 and wave_id <= 3:" in text, text
    assert text.count("s.setprio") == 4, text
    asm = k.source()
    assert "s_setprio 2" in asm and "s_setprio 0" in asm


def test_specialize_chains_adjacent_wave_roles():
    """The producer / consumer guards are adjacent statements: one if / else-if."""

    def elses(kernel):
        return kernel.func.script().count("else:")

    assert elses(_roles_kernel(chain=True)) == elses(_roles_kernel(chain=False)) + 1 == 1


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (lambda sp: sp.role("a", waves=[0], regs=128), "no setmaxnreg"),
        (lambda sp: sp.warpgroup("g", [0, 1, 2, 3]), "setmaxnreg unit"),
        (lambda sp: sp.register_scope("r", [0, 1, 2, 3], 128), "no setmaxnreg"),
        (lambda sp: sp.role("a", waves=[0, 2]), "not contiguous"),
        (lambda sp: sp.role("a", warps=[0], waves=[0]), "not both"),
        (lambda sp: sp.role("a", waves=[0], prio=4), "0..3"),
        (lambda sp: sp.role("a", waves=[0]), r"wave\(s\) \[1\] belong to no role"),
        (lambda sp: sp.role("a", waves=[0, 1, 2]), r"wave\(s\) \[2\]"),
    ],
)
def test_specialize_wave_role_checks(body, message):
    with pytest.raises(ValueError, match=message):

        @txl.kernel()
        def k(out: txl.Tensor((64,), "int32")):
            txl.device_entry(launch=_launch(grid=1, block=128))
            body(txl.specialize())


def test_specialize_wave_coordinates():
    with pytest.raises(RuntimeError, match="wave_id_in_role"):

        @txl.kernel()
        def k(out: txl.Tensor((64,), "int32")):
            txl.device_entry(launch=_launch(grid=1, block=128))
            sp = txl.specialize()
            with sp.role("all", waves=[0, 1]):
                txl.warp_id_in_role()


@requires_gfx950
def test_specialize_wave_roles():
    x = torch.randint(-1000, 1000, (256,), dtype=torch.int32, device="cuda")
    out = torch.zeros(192, dtype=torch.int32, device="cuda")
    _roles_kernel().compile()(x, out)
    torch.cuda.synchronize()
    rows = x.view(4, 64).cpu()
    expect = 3 * rows[[1, 2, 0]] + rows[1:]
    assert torch.equal(out.cpu(), expect.reshape(192))


# ----------------------------------------------------------------------------- ping-pong

KT_PP = 5


def _pingpong_kernel(prio=1):
    """8 waves in two groups of 4. Each step k, a group's memory phase copies its slice of
    x[k] into the group's LDS buffer and its compute phase accumulates (k + 1) * the slot of
    the next wave of the group; out[g, w] = sum_k (k + 1) * x[k, g, (w + 1) % 4]."""

    @txl.kernel()
    def pingpong(x: txl.Tensor((KT_PP * 512,), "int32"), out: txl.Tensor((512,), "int32")):
        txl.device_entry(launch=txl.rocm.LaunchConfig(grid=1, block=512))
        lane = txl.lane_id()
        pp = txl.rocm.PingPong(txl.wave_id(), num_waves=8, prio=prio)
        w = pp.wave_in_group()
        bufs = [txl.alloc_tensor((256,), "int32", scope="shared") for _ in range(2)]
        acc = txl.alloc_local((1,), "int32")
        v = txl.alloc_local((1,), "int32")
        txl.tensor_store(acc, [0], txl.int32(0))

        def program(group):
            S = bufs[group]
            with txl.serial(KT_PP) as k:
                with pp.memory(lgkmcnt=0):
                    src = x.ptr_to([k * 512 + group * 256 + w * 64 + lane])
                    txl.tensor_store(v, [0], txl.amdgcn.load(src, "int32"))
                    txl.amdgcn.store(S.ptr_to([w * 64 + lane]), v[0])
                with pp.compute(lgkmcnt=0):
                    txl.tensor_store(
                        v, [0], txl.amdgcn.load(S.ptr_to([((w + 1) % 4) * 64 + lane]), "int32")
                    )
                    txl.tensor_store(acc, [0], acc[0] + v[0] * (k + 1))
            txl.amdgcn.store(out.ptr_to([group * 256 + w * 64 + lane]), acc[0])

        assert pp.run(program) == ["memory", "compute"]

    return pingpong


def test_pingpong_schedule():
    asm = _pingpong_kernel().source()
    # per group (LLVM unrolls the step loop): 2 phase barriers per step + the lead (group 1)
    # or tail (group 0) barrier
    assert asm.count("s_barrier") == 2 * (2 * KT_PP + 1), asm
    assert asm.count("s_setprio 1") == asm.count("s_setprio 0") == 2 * KT_PP, asm
    assert "s_setprio" not in _pingpong_kernel(prio=None).source()


def test_pingpong_checks():
    def trace(program):
        @txl.kernel()
        def k(out: txl.Tensor((64,), "int32")):
            txl.device_entry(launch=_launch(grid=1, block=512))
            pp = txl.rocm.PingPong(txl.wave_id(), num_waves=8)
            pp.run(lambda g: program(pp, g))

    def uneven(pp, g):
        with pp.memory():
            pass
        if g == 0:
            with pp.compute():
                pass

    def twice(pp, g):
        with pp.memory():
            pass
        with pp.memory():
            pass

    def nested(pp, g):
        with pp.memory(), pp.compute():
            pass

    with pytest.raises(ValueError, match="phase sequences differ"):
        trace(uneven)
    with pytest.raises(ValueError, match="two memory phases in a row"):
        trace(twice)
    with pytest.raises(ValueError, match="do not nest"):
        trace(nested)
    with pytest.raises(ValueError, match="even number"):
        txl.rocm.PingPong(0, num_waves=3)


@requires_gfx950
def test_pingpong():
    x = torch.randint(-1000, 1000, (KT_PP * 512,), dtype=torch.int32, device="cuda")
    out = torch.zeros(512, dtype=torch.int32, device="cuda")
    _pingpong_kernel().compile()(x, out)
    torch.cuda.synchronize()
    xs = x.view(KT_PP, 2, 4, 64).cpu()
    weights = torch.arange(1, KT_PP + 1, dtype=torch.int32).view(KT_PP, 1, 1, 1)
    expect = (xs * weights).sum(dim=0).roll(-1, dims=1).reshape(512).to(torch.int32)
    assert torch.equal(out.cpu(), expect)


def test_dispatch_rules():
    from tirx_kernels.rocm.dispatch import heuristic, mxfp4_heuristic

    assert heuristic(4096, 4096, 4096) == "rs256x256k64"
    assert heuristic(8192, 1024, 2048) == "pp128x256k64"
    assert heuristic(2048, 2048, 2048) == "pp128x128k64"
    assert heuristic(1152, 1152, 1024) == "pp128x128k64"
    assert heuristic(2048, 11008, 4096) == "pp256x192k64"  # 1.34 waves of 256x256 tiles
    assert heuristic(4096, 11008, 4096) == "rs256x256k64"
    assert heuristic(3072, 4096, 4096) == "rs256x256k64"  # 0.75 wave beats 3 of 128x128
    assert heuristic(4096, 4096, 128) == "pp256x256k64"  # K too short for the rowsplit ring
    with pytest.raises(ValueError, match="multiple of 128"):
        heuristic(2048, 2048, 192)
    assert mxfp4_heuristic(4096, 4096, 4096) == "pp256"
    assert mxfp4_heuristic(2048, 4096, 4096) == "pp128"
