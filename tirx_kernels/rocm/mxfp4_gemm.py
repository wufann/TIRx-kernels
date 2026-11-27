# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MXFP4 GEMM for gfx950 (MI350X / MI355X): block-scaled MFMA v_mfma_scale_f32_16x16x128_f8f6f4.

C[M,N] (bf16) = dequant(A)[M,K] @ dequant(B)[N,K]^T, OCP MX: fp4 e2m1 values, two per byte
(even element in the low nibble), one E8M0 scale per 32 consecutive K elements.
Inputs: A [M, K/2] uint8, B [N, K/2] uint8, SA [M, K/32] uint8, SB [N, K/32] uint8 (row-major).

Structure = the best BF16 kernel (bf16_gemm.py, w4e_prio_bf16_agpr_bdma_lepi): 256x256 tiles,
4 waves x 128x128 (AGPRs), 2-stage LDS ring with buffer_load ... lds, early DMAs, s_setprio,
LDS-staged bf16 epilogue. A stage is BK = 256 fp4 = 128 B per row, i.e. exactly the bytes of a
BF16 BK=64 stage, so the data path is the BF16 one on int32 "K units" (8 fp4 each); a 16x16x128
fragment is 16 B per lane like a 16x16x32 bf16 one. New: the scales. Per stage each tile row
has 8 scale bytes (256 / 32); they come in by DMA too (2 x 4-byte loads per wave per operand)
into small LDS buffers, each lane reads its row's 8 bytes (ds_read_b64) per tile, and a
substep kk uses byte kk*4 + lane//16 (shifted into byte 0 for opsel 0).

Recommended: ``w4sa_noprio`` (pre-shuffled scales, in-place AGPR accumulation via inline asm);
on MI355X it reaches ~78-80% of aiter's gemm_a4w4 asm kernel at 4096^3..8192^3.

Usage: python -m tirx_kernels.rocm.mxfp4_gemm [--shapes M,N,K ...] [--variants NAME ...] [--repeat N]
"""
# The parser consumes named IR bindings that Python sees as unused.

import argparse
import os
import time

import torch

import tvm_tirx
from tvm_tirx.backend.rocm.amdgcn import SG
from tvm_tirx.script import tirx as T

from .common import bench
from .common import spread as _spread

TARGET = {"kind": "rocm", "mcpu": "gfx950", "llvm-options": ["amdgpu-mfma-vgpr-form=0"]}
BM = BN = 256
BKI = 32  # int32 units per tile row per stage (= 256 fp4 = 128 B); data is handled as int32
# so fragments are native int32x4 (int16x8 + reinterpret cost extra VGPR copies)
NWN = 2
NW = 4
NT = 256
WTM = WTN = 128
TM = TN = 8
S = 2  # 16x16x128 k-substeps per stage
CE = 4  # int32 per 16-byte chunk
CPR = BKI // CE  # 8 sixteen-byte chunks per row
RPI = 64 // CPR  # 8 rows per wave per data DMA
DMA_A = BM * BKI * 4 // 16 // NT  # 8
DMA_B = DMA_A
SROWS = 32  # rows per wave per scale DMA (64 lanes x 4 B, 8 B per row)
SDMA = BM // (NW * SROWS)  # 2 scale DMAs per wave per operand
READS = TM + TN
NMFMA = TM * TN

# shuf: scales pre-shuffled (shuffle_scales) so lane group g finds its two substep bytes as
#       one 16-bit pair -> ds_read_u16 per tile and opsel = substep, no per-lane shifts
# asm:  the scaled MFMA as inline asm with the accumulator tied in place in AGPRs ("=a" ... "0").
#       LLVM's v_mfma_scale_* never accumulates in place (dst != srcC), so 256 accumulators
#       need a second set of registers -> ~1/4 of them spill to VGPRs plus 560+ v_accvgpr
#       copies per loop; aiter's asm kernel accumulates in place.
VARIANTS = {
    "w4": dict(prio=True, shuf=False),
    "w4_noprio": dict(prio=False, shuf=False),
    "w4s": dict(prio=True, shuf=True),
    "w4s_noprio": dict(prio=False, shuf=True),
    "w4sa": dict(prio=True, shuf=True, asm=True),
    "w4sa_noprio": dict(prio=False, shuf=True, asm=True),
    # bpre: B pre-shuffled (shuffle_b) so each lane's 16 B fragment is one coalesced
    #       global_load_dwordx4 straight into VGPRs (aiter BpreShuffle); only A goes
    #       through LDS. B fragments of stage k+1 load during stage k (2 register slots)
    "w4sab": dict(prio=True, shuf=True, asm=True, bpre=True),
    "w4sab_noprio": dict(prio=False, shuf=True, asm=True, bpre=True),
}

FP4_VALUES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def make_mxfp4_gemm(M, N, K, variant):
    prio, shuf = VARIANTS[variant]["prio"], VARIANTS[variant]["shuf"]
    use_asm = VARIANTS[variant].get("asm", False)
    bpre = VARIANTS[variant].get("bpre", False)
    reads_sub = TM if bpre else READS  # LDS fragment reads per substep
    KI = K // 8  # int32 per row
    KS = K // 32  # scale bytes per row
    KT = K // (BKI * 8)
    SE = BM * BKI
    assert KT % 2 == 0 and M % BM == 0 and N % BN == 0
    fn_attrs = {"tirx.noalias": True, "rocm.llvm_fn_attrs": {"amdgpu-agpr-alloc": "256"}}
    sdt, sw = ("uint16", 2) if shuf else ("int32", 1)  # scale LDS element type / per-int32 count

    def emit_schedule():
        """Substep 0's reads up front; during substep 0: substep 1's reads + the next stage's DMAs."""
        T.amdgcn.sched_group_barrier(SG.DS_READ, reads_sub + TM + TN, 0)
        dmas = [SG.VMEM_READ] * (DMA_A + 2 * SDMA + (S * TN if bpre else DMA_B))
        rds = [SG.DS_READ] * reads_sub
        items = [x for pair in zip(dmas, rds) for x in pair] + dmas[len(rds) :] + rds[len(dmas) :]
        for n, item in zip(_spread(NMFMA, len(items)), items):
            T.amdgcn.sched_group_barrier(SG.MFMA, n, 0)
            T.amdgcn.sched_group_barrier(item, 1, 0)
        T.amdgcn.sched_group_barrier(SG.MFMA, NMFMA, 0)

    @T.inline
    def dma_b(Bt, Bs, bn, w, lane, kt):
        for i in T.unroll(DMA_B):
            T.amdgcn.buffer_load_lds(
                T.address_of(Bt[bn * BN * KI]),
                BN * KI * 4,
                T.address_of(Bs[(i * NW + w) * RPI * BKI]),
                (
                    (w * RPI + lane // CPR) * KI
                    + ((lane % CPR) ^ (((i * NW + w) * RPI + lane // CPR) % 8)) * CE
                )
                * 4,
                (i * NW * RPI * KI + kt * BKI) * 4,
            )

    @T.inline
    def dma_scales(SA, SB, SAs, SBs, bm, bn, w, lane, kt):
        # scales: lane -> row lane//2, 4-byte half lane%2 of the row's 8 stage bytes
        for i in T.unroll(SDMA):
            T.amdgcn.buffer_load_lds(
                T.address_of(SA[bm * BM * KS // 4]),
                BM * KS,
                T.address_of(SAs[(i * NW + w) * SROWS * 2 * sw]),
                (w * SROWS + lane // 2) * KS + (lane % 2) * 4,
                i * NW * SROWS * KS + kt * 8,
                4,
            )
        for i in T.unroll(SDMA):
            T.amdgcn.buffer_load_lds(
                T.address_of(SB[bn * BN * KS // 4]),
                BN * KS,
                T.address_of(SBs[(i * NW + w) * SROWS * 2 * sw]),
                (w * SROWS + lane // 2) * KS + (lane % 2) * 4,
                i * NW * SROWS * KS + kt * 8,
                4,
            )

    @T.inline
    def dma(A, Bt, SA, SB, As, Bs, SAs, SBs, bm, bn, w, lane, kt):
        for i in T.unroll(DMA_A):
            T.amdgcn.buffer_load_lds(
                T.address_of(A[bm * BM * KI]),
                BM * KI * 4,
                T.address_of(As[(i * NW + w) * RPI * BKI]),
                (
                    (w * RPI + lane // CPR) * KI
                    + ((lane % CPR) ^ (((i * NW + w) * RPI + lane // CPR) % 8)) * CE
                )
                * 4,
                (i * NW * RPI * KI + kt * BKI) * 4,
            )
        if not bpre:
            dma_b(Bt, Bs, bn, w, lane, kt)
        dma_scales(SA, SB, SAs, SBs, bm, bn, w, lane, kt)

    @T.inline
    def read_frags(As, Bs, af, bf, wm, wn, lane, kk):
        for t in T.unroll(TM):
            af[T.Ramp((kk * TM + t) * CE, 1, CE)] = As[
                T.Ramp(
                    (wm * WTM + t * 16 + lane % 16) * BKI
                    + ((kk * 4 + lane // 16) ^ ((wm * WTM + t * 16 + lane % 16) % 8)) * CE,
                    1,
                    CE,
                )
            ]
        if not bpre:
            for t in T.unroll(TN):
                bf[T.Ramp((kk * TN + t) * CE, 1, CE)] = Bs[
                    T.Ramp(
                        (wn * WTN + t * 16 + lane % 16) * BKI
                        + ((kk * 4 + lane // 16) ^ ((wn * WTN + t * 16 + lane % 16) % 8)) * CE,
                        1,
                        CE,
                    )
                ]

    @T.inline
    def load_b(Bt, bf, slot, bn, wn, lane, kt):
        # pre-shuffled B: block (16-row n tile, 128-fp4 k block) = 64 lanes x 16 B contiguous
        for kk in T.unroll(S):
            for t in T.unroll(TN):
                bf[T.Ramp(((slot * S + kk) * TN + t) * CE, 1, CE)] = Bt[
                    T.Ramp(
                        (
                            ((bn * (BN // 16) + wn * (WTN // 16) + t) * (K // 128) + kt * S + kk)
                            * 64
                            + lane
                        )
                        * CE,
                        1,
                        CE,
                    )
                ]

    @T.inline
    def read_scales_raw(SAs, SBs, sa, sb, wm, wn, lane):
        for t in T.unroll(TM):
            sa[T.Ramp(t * 2, 1, 2)] = SAs[T.Ramp((wm * WTM + t * 16 + lane % 16) * 2, 1, 2)]
        for t in T.unroll(TN):
            sb[T.Ramp(t * 2, 1, 2)] = SBs[T.Ramp((wn * WTN + t * 16 + lane % 16) * 2, 1, 2)]

    @T.inline
    def read_scales(SAs, SBs, sa, sb, wm, wn, lane):
        if shuf:
            # row's 8 stage bytes are [g0k0 g0k1 g1k0 g1k1 ...]: lane group g reads one u16
            # (the scale LDS buffers are uint16 typed in this mode; DMA writes raw bytes anyway --
            # aliasing a shared buffer with T.decl_tensor(buf.data) wrote to address 0)
            for t in T.unroll(TM):
                sa[t * 2] = T.Cast("int32", SAs[(wm * WTM + t * 16 + lane % 16) * 4 + lane // 16])
            for t in T.unroll(TN):
                sb[t * 2] = T.Cast("int32", SBs[(wn * WTN + t * 16 + lane % 16) * 4 + lane // 16])
        else:
            read_scales_raw(SAs, SBs, sa, sb, wm, wn, lane)

    @T.inline
    def mfmas(af, bf, sa, sb, acc, lane, kk, bslot):
        # bslot: B register slot (bpre: B of stage k lives in slot k % 2; otherwise always 0)
        # swapped operands (D = B_tile @ A_tile^T) for the row-contiguous bf16 epilogue; the
        # lane's scale byte for substep kk is byte (kk*4 + lane//16) of the row's 8 bytes
        for ti in T.unroll(TM):
            for tj in T.unroll(TN):
                if use_asm:
                    acc[T.Ramp((ti * TN + tj) * 4, 1, 4)] = T.amdgcn.mfma_scale_acc(
                        "16x16x128",
                        bf[T.Ramp(((bslot * S + kk) * TN + tj) * CE, 1, CE)],
                        af[T.Ramp((kk * TM + ti) * CE, 1, CE)],
                        acc[T.Ramp((ti * TN + tj) * 4, 1, 4)],
                        sb[tj * 2],
                        sa[ti * 2],
                        opsel_a=kk,
                        opsel_b=kk,
                    )
                elif shuf:
                    acc[T.Ramp((ti * TN + tj) * 4, 1, 4)] = T.amdgcn.mfma_scale(
                        "16x16x128",
                        bf[T.Ramp((kk * TN + tj) * CE, 1, CE)],
                        af[T.Ramp((kk * TM + ti) * CE, 1, CE)],
                        acc[T.Ramp((ti * TN + tj) * 4, 1, 4)],
                        sb[tj * 2],
                        sa[ti * 2],
                        opsel_a=kk,
                        opsel_b=kk,
                    )
                else:
                    acc[T.Ramp((ti * TN + tj) * 4, 1, 4)] = T.amdgcn.mfma_scale(
                        "16x16x128",
                        bf[T.Ramp((kk * TN + tj) * CE, 1, CE)],
                        af[T.Ramp((kk * TM + ti) * CE, 1, CE)],
                        acc[T.Ramp((ti * TN + tj) * 4, 1, 4)],
                        T.shift_right(sb[tj * 2 + kk], (lane // 16) * 8),
                        T.shift_right(sa[ti * 2 + kk], (lane // 16) * 8),
                    )

    @T.inline
    def stage(
        A,
        Bt,
        SA,
        SB,
        As,
        Bs,
        SAs,
        SBs,
        An,
        Bn,
        SAn,
        SBn,
        af,
        bf,
        sa,
        sb,
        acc,
        bm,
        bn,
        w,
        wm,
        wn,
        lane,
        kt_next,
        slot,
    ):
        T.amdgcn.s_waitcnt(vmcnt=0)
        T.amdgcn.s_barrier()
        if bpre:
            load_b(Bt, bf, 1 - slot, bn, wn, lane, kt_next)
        read_frags(As, Bs, af, bf, wm, wn, lane, 0)
        read_scales(SAs, SBs, sa, sb, wm, wn, lane)
        if prio:
            T.amdgcn.s_setprio(1)
        dma(A, Bt, SA, SB, An, Bn, SAn, SBn, bm, bn, w, lane, kt_next)
        mfmas(af, bf, sa, sb, acc, lane, 0, slot if bpre else 0)
        read_frags(As, Bs, af, bf, wm, wn, lane, 1)
        mfmas(af, bf, sa, sb, acc, lane, 1, slot if bpre else 0)
        emit_schedule()
        if prio:
            T.amdgcn.s_setprio(0)

    @T.inline
    def epilogue_lds(buf, C, acc, bm, bn, wm, wn, lane):
        for ti in T.unroll(TM):
            for tj in T.unroll(TN):
                for j in T.unroll(2):
                    buf[
                        ((ti * 16 + lane % 16) * 16 + ((tj * 2 + (lane // 16) // 2) ^ (lane % 16)))
                        * 4
                        + ((lane // 16) % 2) * 2
                        + j
                    ] = T.amdgcn.cvt_pk_bf16_f32(
                        acc[(ti * TN + tj) * 4 + 2 * j], acc[(ti * TN + tj) * 4 + 2 * j + 1]
                    )
        for it in T.unroll(WTM * WTN // 8 // 64):
            C[
                T.Ramp(
                    (bm * BM + wm * WTM + (it * 64 + lane) // 16) * (N // 2)
                    + (bn * BN + wn * WTN) // 2
                    + ((it * 64 + lane) % 16) * 4,
                    1,
                    4,
                )
            ] = buf[
                T.Ramp(
                    (
                        ((it * 64 + lane) // 16) * 16
                        + (((it * 64 + lane) % 16) ^ (((it * 64 + lane) // 16) % 16))
                    )
                    * 4,
                    1,
                    4,
                )
            ]

    @T.function
    def gemm(
        A: T.Tensor((M * KI,), "int32"),
        Bt: T.Tensor((N * KI,), "int32"),
        SA: T.Tensor((M * KS // 4,), "int32"),
        SB: T.Tensor((N * KS // 4,), "int32"),
        C: T.Tensor((M * N // 2,), "int32"),
    ):
        T.func_attr(fn_attrs)
        with T.launch_thread("blockIdx.y", M // BM) as bm:
            with T.launch_thread("blockIdx.x", N // BN) as bn:
                with T.launch_thread("threadIdx.x", NT) as tid:
                    As0 = T.alloc_tensor(ty_args=[T.Tensor((SE,), "int32", scope="shared")])
                    Bs0 = T.alloc_tensor(ty_args=[T.Tensor((SE,), "int32", scope="shared")])
                    As1 = T.alloc_tensor(ty_args=[T.Tensor((SE,), "int32", scope="shared")])
                    Bs1 = T.alloc_tensor(ty_args=[T.Tensor((SE,), "int32", scope="shared")])
                    SAs0 = T.alloc_tensor(ty_args=[T.Tensor((BM * 2 * sw,), sdt, scope="shared")])
                    SBs0 = T.alloc_tensor(ty_args=[T.Tensor((BN * 2 * sw,), sdt, scope="shared")])
                    SAs1 = T.alloc_tensor(ty_args=[T.Tensor((BM * 2 * sw,), sdt, scope="shared")])
                    SBs1 = T.alloc_tensor(ty_args=[T.Tensor((BN * 2 * sw,), sdt, scope="shared")])
                    acc = T.alloc_tensor(
                        ty_args=[T.Tensor((TM * TN * 4,), "float32", scope="local")]
                    )
                    af = T.alloc_tensor(ty_args=[T.Tensor((S * TM * CE,), "int32", scope="local")])
                    bf = T.alloc_tensor(
                        ty_args=[T.Tensor((2 * S * TN * CE,), "int32", scope="local")]
                    )
                    sa = T.alloc_tensor(ty_args=[T.Tensor((TM * 2,), "int32", scope="local")])
                    sb = T.alloc_tensor(ty_args=[T.Tensor((TN * 2,), "int32", scope="local")])
                    w = T.amdgcn.readfirstlane(tid // 64)
                    lane = tid % 64
                    wm = w // NWN
                    wn = w % NWN
                    for i in T.unroll(TM * TN * 4):
                        acc[i] = T.float32(0)
                    dma(A, Bt, SA, SB, As0, Bs0, SAs0, SBs0, bm, bn, w, lane, 0)
                    if bpre:
                        load_b(Bt, bf, 0, bn, wn, lane, 0)
                    for ko2 in range(KT // 2):
                        stage(
                            A,
                            Bt,
                            SA,
                            SB,
                            As0,
                            Bs0,
                            SAs0,
                            SBs0,
                            As1,
                            Bs1,
                            SAs1,
                            SBs1,
                            af,
                            bf,
                            sa,
                            sb,
                            acc,
                            bm,
                            bn,
                            w,
                            wm,
                            wn,
                            lane,
                            ko2 * 2 + 1,
                            0,
                        )
                        stage(
                            A,
                            Bt,
                            SA,
                            SB,
                            As1,
                            Bs1,
                            SAs1,
                            SBs1,
                            As0,
                            Bs0,
                            SAs0,
                            SBs0,
                            af,
                            bf,
                            sa,
                            sb,
                            acc,
                            bm,
                            bn,
                            w,
                            wm,
                            wn,
                            lane,
                            T.min(ko2 * 2 + 2, KT - 1),
                            1,
                        )
                    T.amdgcn.s_waitcnt(vmcnt=0)
                    if use_asm:
                        # the hazard recognizer does not know the inline-asm MFMAs: give the last
                        # ones time to write back before v_accvgpr_read (16x16x128: 8 passes)
                        T.amdgcn.asm("s_nop 7\n\ts_nop 7\n\ts_nop 7\n\ts_nop 7", "")
                    T.amdgcn.s_barrier()
                    if w == 0:
                        epilogue_lds(As0, C, acc, bm, bn, wm, wn, lane)
                    elif w == 1:
                        epilogue_lds(Bs0, C, acc, bm, bn, wm, wn, lane)
                    elif w == 2:
                        epilogue_lds(As1, C, acc, bm, bn, wm, wn, lane)
                    else:
                        epilogue_lds(Bs1, C, acc, bm, bn, wm, wn, lane)

    return gemm


def shuffle_scales(scales):
    """[rows, K/32] -> per 256-K stage, bytes (kk*4 + g) reordered to (g*2 + kk) (kk = substep,
    g = lane group): what a lane needs for its two substeps becomes one 16-bit pair."""
    rows, ks = scales.shape
    return scales.view(rows, ks // 8, 2, 4).transpose(2, 3).reshape(rows, ks).contiguous()


def shuffle_b(packed):
    """[N, K/2] fp4 bytes -> [N/16, K/128, 64 lanes, 16 B]: lane l of the 16x16x128 MFMA reads
    row l%16, K bytes (l//16)*16 .. +16 of the 64-byte k block as one contiguous 16 B piece."""
    n, kb = packed.shape
    return packed.view(n // 16, 16, kb // 64, 4, 16).permute(0, 2, 3, 1, 4).contiguous().view(n, kb)


def random_mxfp4(rows, K, gen):
    """Random fp4 codes + E8M0 scales; returns (packed uint8 [rows, K/2], scales uint8, dequant f32)."""
    codes = torch.randint(0, 16, (rows, K), generator=gen, dtype=torch.uint8)
    scales = torch.randint(122, 132, (rows, K // 32), generator=gen, dtype=torch.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    deq = FP4_VALUES[codes.long()] * torch.repeat_interleave(
        2.0 ** (scales.float() - 127), 32, dim=1
    )
    return packed, scales, deq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", nargs="*", default=["4096,4096,4096", "8192,8192,8192"])
    p.add_argument("--variants", nargs="*", default=["w4"])
    p.add_argument("--out", default="artifacts/rocm_mxfp4_gemm")
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gen = torch.Generator().manual_seed(0)
    for shape in args.shapes:
        M, N, K = map(int, shape.split(","))
        pa, sa, da = random_mxfp4(M, K, gen)
        pb, sb, db = random_mxfp4(N, K, gen)
        ref = (da.cuda() @ db.cuda().T).float()
        A, Bt = pa.cuda().view(torch.int32).flatten(), pb.cuda().view(torch.int32).flatten()
        Bsh = shuffle_b(pb).cuda().view(torch.int32).flatten()
        SA, SB = sa.cuda().view(torch.int32).flatten(), sb.cuda().view(torch.int32).flatten()
        SAs, SBs = (shuffle_scales(x).cuda().view(torch.int32).flatten() for x in (sa, sb))
        flops = 2 * M * N * K
        for variant in args.variants:
            try:
                t0 = time.perf_counter()
                f = tvm_tirx.compile(make_mxfp4_gemm(M, N, K, variant), target=TARGET)
                ct = time.perf_counter() - t0
                asm = f.mod.imports[0].inspect_source("asm")
                open(os.path.join(args.out, f"mxfp4_{variant}_{M}x{N}x{K}.s"), "w").write(asm)
                c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
                cf = c.view(torch.int32).flatten()
                xa, xb = (SAs, SBs) if VARIANTS[variant]["shuf"] else (SA, SB)
                xbt = Bsh if VARIANTS[variant].get("bpre") else Bt
                f(A, xbt, xa, xb, cf)
                err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
                ms = min(bench(lambda: f(A, xbt, xa, xb, cf)) for _ in range(args.repeat))
                print(
                    f"[mxfp4] {M}x{N}x{K} {variant}: {ms:.3f} ms {flops / ms / 1e9:.0f} TFLOPS rel_err {err:.2e} "
                    f"compile {ct:.1f}s"
                )
            except Exception as e:
                msg = [l for l in str(e).splitlines() if l.strip()]
                print(
                    f"[mxfp4] {M}x{N}x{K} {variant}: FAIL {type(e).__name__}: {msg[-1][:300] if msg else ''}"
                )


if __name__ == "__main__":
    main()
