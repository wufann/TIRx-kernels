# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""BF16 GEMM for gfx950 (MI350X / MI355X) written with the ``T.amdgcn`` dialect.

C[M,N] = A[M,K] @ Bt[N,K]^T, A and Bt row-major bf16 (TN); bf16 output (``out="bf16"``) or
fp32. One generator, ``make_gemm_v1(M, N, K, variant)``, with variant knobs (see ``BASE``):

- 256x256x64 (or 128x128) workgroup tiles; 4 waves x 128x128 (accumulators in AGPRs, needs
  ``target_for`` to pass ``llvm-options``) or 8 waves x 128x64 (accumulators fit in VGPRs).
- 2-stage LDS ring, one LDS allocation per stage and the stage loop unrolled by 2: with a
  single allocation LLVM cannot tell a DMA's target buffer from the one being read and waits
  for every DMA before each ds_read.
- Global->LDS by ``global_load_lds`` or ``buffer_load_lds`` (raw buffer resource, 32-bit
  voffset + uniform soffset), 16-byte chunks XOR-swizzled against LDS bank conflicts.
- Substep-1 fragments are read while substep-0 MFMAs run; DMAs interleaved via
  ``sched_group_barrier``; optional ``s_setprio``; LDS-staged bf16 epilogue.

Recommended: ``w4e_prio_bf16_agpr_bdma_lepi`` for large shapes, ``t128_*`` below one 256x256
tile per CU (see ``dispatch.py``). On MI355X it reaches 86-95% of hipBLASLt on 4096^3..8192^3.
Several variants (``sdma``, ``zdma``, ``fine``, ``m0split``, ``spread``) are kept as records of
schedules that LLVM turned into accumulator-copy storms or longer MFMA gaps.

Usage: python -m tirx_kernels.rocm.bf16_gemm [--shapes M,N,K ...] [--variants NAME ...] [--repeat N]
"""
# The parser consumes named IR bindings that Python sees as unused.

import argparse
import os
import time

import torch

import tvm_tirx
from tvm_tirx.backend.rocm.amdgcn import SG
from tvm_tirx.script import tirx as T

from .common import bench, loop_summary
from .common import spread as _spread

TARGET = {"kind": "rocm", "mcpu": "gfx950"}


def target_for(variant):
    """agpr variants also force the AGPR form of MFMA while compiling."""
    cfg = {**BASE, **VARIANTS[variant]}
    opts = (["amdgpu-mfma-vgpr-form=0"] if cfg["agpr"] else []) + list(cfg.get("llvm_opts", []))
    return {**TARGET, "llvm-options": opts} if opts else TARGET


# Variant knobs:
#   waves: wave grid (rows, cols) over the 256x256 tile; 2x2 = 128x128 per wave (aiter),
#          2x4 = 128x64 per wave (HipKittens)
#   prio:  s_setprio 1 around the MFMAs
#   early: the next stage's DMAs go out during substep 0 (right after the barrier) instead
#          of substep 1, giving them a whole stage of MFMAs to land
#   out:   "f32" (lane holds 4 rows of one column), "f32t" / "bf16" (operands swapped so a
#          lane holds 4 consecutive columns of one row -> one 16 B / 8 B store per tile)
#   agpr:  ask LLVM to keep MFMA accumulators in AGPRs ("amdgpu-agpr-alloc")
#   sdma:  issue the global->LDS DMAs as inline asm in the "SGPR base + 32-bit VGPR offset"
#          form (global_load_lds_dwordx4 vOff, s[base]); LLVM otherwise builds a 64-bit VGPR
#          address per DMA (VALU adds, 2x address traffic), and ATT showed those DMAs stalling
#          at issue (13.6% of cycles vs 10.5% for hipBLASLt's buffer_load ... lds)
#   zdma:  same "SGPR base + 32-bit VGPR offset" form, but through the intrinsic: the source is
#          uniform_ptr + zext(u32 byte offset), which LLVM selects as the saddr form
#   bdma:  buffer_load ... lds on a raw buffer resource over this block's rows of A / Bt: the
#          per-lane voffset is loop-invariant and the k / row-block advance goes into the
#          uniform soffset (hipBLASLt's form)
BASE = dict(
    BM=256,
    BN=256,
    BK=64,
    waves=(2, 4),
    prio=False,
    early=False,
    out="f32",
    agpr=False,
    sdma=False,
    zdma=False,
    bdma=False,
    spread=False,
    fine=False,
    lds_epi=False,
    m0split=False,
)
#   m0split: like "early" but each DMA's M0 setup (SALU) gets its own MFMA gap before the load
#   fine:  at most one non-MFMA instruction between two MFMAs: each DMA is split into its
#          M0 setup (SALU) and the load, and DMAs are spread over both substeps; ATT showed
#          "DMA + s_mov m0 + ds_read" clusters stretching MFMA gaps to 28-40 cycles while
#          hipBLASLt keeps a ~16.5-cycle MFMA cadence with single fillers
#   lds_epi: bf16 epilogue staged through LDS so each lane stores 16 B row segments
#          (global_store_dwordx4) instead of 8 B pieces
#   spread: DMAs spread evenly over all substeps of a stage (1 per ~8 MFMAs, like hipBLASLt)
#           instead of all in substep 0 ("early") -- ATT shows our DMAs stalling at issue
VARIANTS = {
    "w4": dict(waves=(2, 2)),
    "w4_prio": dict(waves=(2, 2), prio=True),
    "w8": dict(),
    "w8_prio": dict(prio=True),
    "w8e": dict(early=True),
    "w8e_prio": dict(early=True, prio=True),
    "w8e_prio_t": dict(early=True, prio=True, out="f32t"),
    "w8e_prio_bf16": dict(early=True, prio=True, out="bf16"),
    "w4e_bf16_agpr": dict(waves=(2, 2), early=True, out="bf16", agpr=True),
    "w4e_prio_bf16_agpr": dict(waves=(2, 2), early=True, prio=True, out="bf16", agpr=True),
    "w4e_prio_bf16_agpr_sdma": dict(
        waves=(2, 2), early=True, prio=True, out="bf16", agpr=True, sdma=True
    ),
    "w4e_prio_bf16_agpr_zdma": dict(
        waves=(2, 2), early=True, prio=True, out="bf16", agpr=True, zdma=True
    ),
    "w4e_prio_bf16_agpr_bdma": dict(
        waves=(2, 2), early=True, prio=True, out="bf16", agpr=True, bdma=True
    ),
    "w8e_prio_bf16_bdma": dict(early=True, prio=True, out="bf16", bdma=True),
    "w4s_prio_bf16_agpr_bdma": dict(
        waves=(2, 2), spread=True, prio=True, out="bf16", agpr=True, bdma=True
    ),
    "w4s_bf16_agpr_bdma": dict(waves=(2, 2), spread=True, out="bf16", agpr=True, bdma=True),
    "w4f_prio_bf16_agpr_bdma": dict(
        waves=(2, 2), fine=True, prio=True, out="bf16", agpr=True, bdma=True
    ),
    "w4f_exact": dict(
        waves=(2, 2),
        fine=True,
        prio=True,
        out="bf16",
        agpr=True,
        bdma=True,
        lds_epi=True,
        llvm_opts=["amdgpu-igrouplp-exact-solver=1"],
    ),
    "w4f_norp": dict(
        waves=(2, 2),
        fine=True,
        prio=True,
        out="bf16",
        agpr=True,
        bdma=True,
        lds_epi=True,
        llvm_opts=["amdgpu-disable-unclustered-high-rp-reschedule=1"],
    ),
    "w4f_maxilp": dict(
        waves=(2, 2),
        fine=True,
        prio=True,
        out="bf16",
        agpr=True,
        bdma=True,
        lds_epi=True,
        llvm_opts=["amdgpu-sched-strategy=max-ilp"],
    ),
    "w4f_trackers": dict(
        waves=(2, 2),
        fine=True,
        prio=True,
        out="bf16",
        agpr=True,
        bdma=True,
        lds_epi=True,
        llvm_opts=["amdgpu-use-amdgpu-trackers=1"],
    ),
    "w4m_prio_bf16_agpr_bdma_lepi": dict(
        waves=(2, 2),
        early=True,
        m0split=True,
        prio=True,
        out="bf16",
        agpr=True,
        bdma=True,
        lds_epi=True,
    ),
    "w4e_prio_bf16_agpr_bdma_lepi": dict(
        waves=(2, 2), early=True, prio=True, out="bf16", agpr=True, bdma=True, lds_epi=True
    ),
    "w4f_prio_bf16_agpr_bdma_lepi": dict(
        waves=(2, 2), fine=True, prio=True, out="bf16", agpr=True, bdma=True, lds_epi=True
    ),
    "w4e_prio_bf16_agpr_zdma_w1": dict(
        waves=(2, 2),
        early=True,
        prio=True,
        out="bf16",
        agpr=True,
        zdma=True,
        fn_extra={"amdgpu-waves-per-eu": "1,1"},
    ),
    "w4e_bf16": dict(waves=(2, 2), early=True, out="bf16"),
    "w4_bf16_agpr": dict(waves=(2, 2), out="bf16", agpr=True),
    "w4_prio_bf16_agpr": dict(waves=(2, 2), prio=True, out="bf16", agpr=True),
    # 128x128 tiles for shapes with few 256x256 tiles (hipBLASLt: MT128x128x128, MIWT4_4)
    "t128_w4_bk64": dict(BM=128, BN=128, waves=(2, 2), early=True, prio=True, out="bf16"),
    "t128_w4_bk128": dict(BM=128, BN=128, BK=128, waves=(2, 2), early=True, prio=True, out="bf16"),
    "t128_w8_bk64": dict(BM=128, BN=128, waves=(2, 4), early=True, prio=True, out="bf16"),
    "t128_w8_bk128": dict(BM=128, BN=128, BK=128, waves=(2, 4), early=True, prio=True, out="bf16"),
}


def make_gemm_v1(M, N, K, variant):
    cfg = {**BASE, **VARIANTS[variant]}
    BM, BN, BK, (NWM, NWN) = cfg["BM"], cfg["BN"], cfg["BK"], cfg["waves"]
    prio, early, out, sdma, zdma, bdma = (
        cfg["prio"],
        cfg["early"],
        cfg["out"],
        cfg["sdma"],
        cfg["zdma"],
        cfg["bdma"],
    )
    spread, fine, lds_epi, m0split = cfg["spread"], cfg["fine"], cfg["lds_epi"], cfg["m0split"]
    assert not lds_epi or (out == "bf16" and (NWM, NWN) == (2, 2) and BM == BN == 256 and BK == 64)
    S = BK // 32  # MFMA k-substeps per stage
    S4 = S == 4
    CPR = BK // 8  # 16-byte chunks per tile row
    RPI = 64 // CPR  # tile rows one wave covers per DMA instruction
    # Python-side flags: comparisons inside parsed code would become TIR expressions
    swap = out != "f32"
    out_f32 = out == "f32"
    out_f32t = out == "f32t"
    out_bf16 = out == "bf16"
    c_len = M * N // 2 if out_bf16 else M * N
    c_dtype = "int32" if out_bf16 else "float32"
    fn_attrs = {"tirx.noalias": True}
    if cfg["agpr"]:
        fn_attrs["rocm.llvm_fn_attrs"] = {"amdgpu-agpr-alloc": "256", **cfg.get("fn_extra", {})}
    NW = NWM * NWN
    NT = 64 * NW
    WTM, WTN = BM // NWM, BN // NWN  # wave tile
    TM, TN = WTM // 16, WTN // 16  # MFMA tiles per wave
    KT = K // BK
    SEA, SEB = BM * BK, BN * BK
    DMA_A = SEA * 2 // 16 // NT  # 16-byte DMAs per lane per stage
    DMA_B = SEB * 2 // 16 // NT
    reads = TM + TN  # ds_read_b128 per k-substep
    nmfma = TM * TN  # MFMAs per k-substep
    assert KT % 2 == 0 and DMA_A >= 1 and DMA_B >= 1 and S in (2, 4)

    def emit_schedule():
        """Plain Python (not parsed): its loops unroll at trace time into sched_group_barriers.
        Substep 0's reads go first; during substep kk the reads of substep kk+1 are spread
        between its MFMAs; the next stage's DMAs go into substep 0 ("early") or the last one."""
        ndma = DMA_A + DMA_B
        T.amdgcn.sched_group_barrier(SG.DS_READ, reads, 0)
        if fine:
            for kk in range(S):
                share = ndma // S + (1 if kk < ndma % S else 0)
                rds = [SG.DS_READ] * reads if kk + 1 < S else []
                dma_items = [SG.SALU, SG.VMEM_READ] * share  # M0 setup, then the load
                items = []
                while rds or dma_items:  # alternate one read with one DMA half
                    if rds:
                        items.append(rds.pop())
                    if dma_items:
                        items.append(dma_items.pop(0))
                for n, item in zip(_spread(nmfma, len(items)), items):
                    T.amdgcn.sched_group_barrier(SG.MFMA, n, 0)
                    T.amdgcn.sched_group_barrier(item, 1, 0)
            return
        for kk in range(S):
            if spread:
                dmas = [SG.VMEM_READ] * (ndma // S + (1 if kk < ndma % S else 0))
            else:
                dmas = (
                    [SG.VMEM_READ] * ndma if (kk == 0) == early and (early or kk == S - 1) else []
                )
            rds = [SG.DS_READ] * reads if kk + 1 < S else []
            items = [x for pair in zip(dmas, rds) for x in pair]
            items += dmas[len(rds) :] + rds[len(dmas) :]
            if not items:
                T.amdgcn.sched_group_barrier(SG.MFMA, nmfma, 0)
                continue
            for n, item in zip(_spread(nmfma, len(items)), items):
                if m0split and item == SG.VMEM_READ and n >= 2:
                    T.amdgcn.sched_group_barrier(SG.MFMA, n // 2, 0)
                    T.amdgcn.sched_group_barrier(SG.SALU, 1, 0)
                    T.amdgcn.sched_group_barrier(SG.MFMA, n - n // 2, 0)
                else:
                    T.amdgcn.sched_group_barrier(SG.MFMA, n, 0)
                T.amdgcn.sched_group_barrier(item, 1, 0)

    @T.inline
    def dma_intrin(A, Bt, As, Bs, bm, bn, w, lane, kt):
        for i in T.unroll(DMA_A):
            T.amdgcn.global_load_lds(
                T.address_of(
                    A[
                        (bm * BM + (i * NW + w) * RPI + lane // CPR) * K
                        + kt * BK
                        + ((lane % CPR) ^ (((i * NW + w) * RPI + lane // CPR) % 8)) * 8
                    ]
                ),
                T.address_of(As[(i * NW + w) * RPI * BK]),
                16,
            )
        for i in T.unroll(DMA_B):
            T.amdgcn.global_load_lds(
                T.address_of(
                    Bt[
                        (bn * BN + (i * NW + w) * RPI + lane // CPR) * K
                        + kt * BK
                        + ((lane % CPR) ^ (((i * NW + w) * RPI + lane // CPR) % 8)) * 8
                    ]
                ),
                T.address_of(Bs[(i * NW + w) * RPI * BK]),
                16,
            )

    SDMA_ASM = "s_mov_b32 m0, $2\n\tglobal_load_lds_dwordx4 $0, $1"

    @T.inline
    def dma(A, Bt, As, Bs, bm, bn, w, lane, kt):
        # wave w, instruction i covers tile rows (i*NW + w)*RPI .. +RPI; lane -> row lane//CPR,
        # LDS chunk lane%CPR holding global chunk (lane%CPR) ^ (row%8)
        if sdma:
            # uniform base (SGPR pair) + per-lane byte offset (VGPR, loop-invariant); M0 = LDS dst
            for i in T.unroll(DMA_A):
                T.amdgcn.asm(
                    SDMA_ASM,
                    "v,s,s,~{m0}",
                    (
                        ((i * NW + w) * RPI + lane // CPR) * K
                        + ((lane % CPR) ^ (((i * NW + w) * RPI + lane // CPR) % 8)) * 8
                    )
                    * 2,
                    T.address_of(A[bm * BM * K + kt * BK]),
                    T.address_of(As[(i * NW + w) * RPI * BK]),
                )
            for i in T.unroll(DMA_B):
                T.amdgcn.asm(
                    SDMA_ASM,
                    "v,s,s,~{m0}",
                    (
                        ((i * NW + w) * RPI + lane // CPR) * K
                        + ((lane % CPR) ^ (((i * NW + w) * RPI + lane // CPR) % 8)) * 8
                    )
                    * 2,
                    T.address_of(Bt[bn * BN * K + kt * BK]),
                    T.address_of(Bs[(i * NW + w) * RPI * BK]),
                )
        elif bdma:
            # resource = this block's BM (BN) rows; voffset = lane's row/chunk inside a wave's
            # RPI-row slab (loop-invariant); soffset = slab i + k-tile (uniform)
            for i in T.unroll(DMA_A):
                T.amdgcn.buffer_load_lds(
                    T.address_of(A[bm * BM * K]),
                    BM * K * 2,
                    T.address_of(As[(i * NW + w) * RPI * BK]),
                    (
                        (w * RPI + lane // CPR) * K
                        + ((lane % CPR) ^ (((i * NW + w) * RPI + lane // CPR) % 8)) * 8
                    )
                    * 2,
                    (i * NW * RPI * K + kt * BK) * 2,
                )
            for i in T.unroll(DMA_B):
                T.amdgcn.buffer_load_lds(
                    T.address_of(Bt[bn * BN * K]),
                    BN * K * 2,
                    T.address_of(Bs[(i * NW + w) * RPI * BK]),
                    (
                        (w * RPI + lane // CPR) * K
                        + ((lane % CPR) ^ (((i * NW + w) * RPI + lane // CPR) % 8)) * 8
                    )
                    * 2,
                    (i * NW * RPI * K + kt * BK) * 2,
                )
        elif zdma:
            for i in T.unroll(DMA_A):
                T.amdgcn.global_load_lds(
                    T.handle_add_byte_offset(
                        T.address_of(A[bm * BM * K + kt * BK]),
                        T.Cast(
                            "int64",
                            T.Cast(
                                "uint32",
                                (
                                    ((i * NW + w) * RPI + lane // CPR) * K
                                    + ((lane % CPR) ^ (((i * NW + w) * RPI + lane // CPR) % 8)) * 8
                                )
                                * 2,
                            ),
                        ),
                    ),
                    T.address_of(As[(i * NW + w) * RPI * BK]),
                    16,
                )
            for i in T.unroll(DMA_B):
                T.amdgcn.global_load_lds(
                    T.handle_add_byte_offset(
                        T.address_of(Bt[bn * BN * K + kt * BK]),
                        T.Cast(
                            "int64",
                            T.Cast(
                                "uint32",
                                (
                                    ((i * NW + w) * RPI + lane // CPR) * K
                                    + ((lane % CPR) ^ (((i * NW + w) * RPI + lane // CPR) % 8)) * 8
                                )
                                * 2,
                            ),
                        ),
                    ),
                    T.address_of(Bs[(i * NW + w) * RPI * BK]),
                    16,
                )
        else:
            dma_intrin(A, Bt, As, Bs, bm, bn, w, lane, kt)

    @T.inline
    def read_frags(As, Bs, af, bf, wm, wn, lane, kk):
        # lane: row l%16 of a 16-row block, 16-byte chunk kk*4 + l//16 (XOR-swizzled by row%8)
        for t in T.unroll(TM):
            af[T.Ramp(((kk % 2) * TM + t) * 8, 1, 8)] = As[
                T.Ramp(
                    (wm * WTM + t * 16 + lane % 16) * BK
                    + ((kk * 4 + lane // 16) ^ ((wm * WTM + t * 16 + lane % 16) % 8)) * 8,
                    1,
                    8,
                )
            ]
        for t in T.unroll(TN):
            bf[T.Ramp(((kk % 2) * TN + t) * 8, 1, 8)] = Bs[
                T.Ramp(
                    (wn * WTN + t * 16 + lane % 16) * BK
                    + ((kk * 4 + lane // 16) ^ ((wn * WTN + t * 16 + lane % 16) % 8)) * 8,
                    1,
                    8,
                )
            ]

    @T.inline
    def mfmas(af, bf, acc, kk):
        for ti in T.unroll(TM):
            for tj in T.unroll(TN):
                if swap:
                    # D = Bt_tile @ A_tile^T: lane holds C[row l%16, cols (l//16)*4 .. +4]
                    acc[T.Ramp((ti * TN + tj) * 4, 1, 4)] = T.amdgcn.mfma(
                        "16x16x32",
                        "bf16",
                        bf[T.Ramp(((kk % 2) * TN + tj) * 8, 1, 8)],
                        af[T.Ramp(((kk % 2) * TM + ti) * 8, 1, 8)],
                        acc[T.Ramp((ti * TN + tj) * 4, 1, 4)],
                    )
                else:
                    acc[T.Ramp((ti * TN + tj) * 4, 1, 4)] = T.amdgcn.mfma(
                        "16x16x32",
                        "bf16",
                        af[T.Ramp(((kk % 2) * TM + ti) * 8, 1, 8)],
                        bf[T.Ramp(((kk % 2) * TN + tj) * 8, 1, 8)],
                        acc[T.Ramp((ti * TN + tj) * 4, 1, 4)],
                    )

    @T.inline
    def stage(A, Bt, As, Bs, Anext, Bnext, af, bf, acc, bm, bn, w, wm, wn, lane, kt_next):
        # this stage landed for every wave, and every wave is done with the other buffer
        T.amdgcn.s_waitcnt(vmcnt=0)
        T.amdgcn.s_barrier()
        read_frags(As, Bs, af, bf, wm, wn, lane, 0)
        if prio:
            T.amdgcn.s_setprio(1)
        dma(A, Bt, Anext, Bnext, bm, bn, w, lane, kt_next)
        mfmas(af, bf, acc, 0)
        read_frags(As, Bs, af, bf, wm, wn, lane, 1)
        mfmas(af, bf, acc, 1)
        if S4:
            read_frags(As, Bs, af, bf, wm, wn, lane, 2)
            mfmas(af, bf, acc, 2)
            read_frags(As, Bs, af, bf, wm, wn, lane, 3)
            mfmas(af, bf, acc, 3)
        emit_schedule()
        if prio:
            T.amdgcn.s_setprio(0)

    @T.inline
    def epilogue_lds(buf, C, acc, bm, bn, wm, wn, lane):
        """This wave's 128x128 bf16 tile through its own 32 KB LDS region (an int16 stage
        buffer): rows of 128 bf16 = 16 chunks of 16 B, chunk index XOR-swizzled by row % 16
        against bank conflicts; then 16 B per lane straight to C."""
        for ti in T.unroll(TM):
            for tj in T.unroll(TN):
                for j in T.unroll(2):
                    # lane holds row ti*16 + l%16, bf16 cols tj*16 + (l//16)*4 + 2j .. +2, i.e.
                    # chunk tj*2 + (l//16)//2, element ((l//16)%2)*4 + 2j inside the chunk
                    buf[
                        T.Ramp(
                            (
                                (ti * 16 + lane % 16) * 16
                                + ((tj * 2 + (lane // 16) // 2) ^ (lane % 16))
                            )
                            * 8
                            + ((lane // 16) % 2) * 4
                            + 2 * j,
                            1,
                            2,
                        )
                    ] = T.reinterpret(
                        T.amdgcn.cvt_pk_bf16_f32(
                            acc[(ti * TN + tj) * 4 + 2 * j], acc[(ti * TN + tj) * 4 + 2 * j + 1]
                        ),
                        ty="int16x2",
                    )
        for it in T.unroll(WTM * WTN // 8 // 64):
            # chunk q = it*64 + lane: row q // 16, chunk q % 16 (16 B = 8 bf16 = 4 int32 of C)
            C[
                T.Ramp(
                    (bm * BM + wm * WTM + (it * 64 + lane) // 16) * (N // 2)
                    + (bn * BN + wn * WTN) // 2
                    + ((it * 64 + lane) % 16) * 4,
                    1,
                    4,
                )
            ] = T.reinterpret(
                buf[
                    T.Ramp(
                        (
                            ((it * 64 + lane) // 16) * 16
                            + (((it * 64 + lane) % 16) ^ (((it * 64 + lane) // 16) % 16))
                        )
                        * 8,
                        1,
                        8,
                    )
                ],
                ty="int32x4",
            )

    @T.function
    def gemm(
        A: T.Tensor((M * K,), "int16"),
        Bt: T.Tensor((N * K,), "int16"),
        C: T.Tensor((c_len,), c_dtype),
    ):
        T.func_attr(fn_attrs)
        with T.launch_thread("blockIdx.y", M // BM) as bm:
            with T.launch_thread("blockIdx.x", N // BN) as bn:
                with T.launch_thread("threadIdx.x", NT) as tid:
                    As0 = T.alloc_tensor(ty_args=[T.Tensor((SEA,), "int16", scope="shared")])
                    Bs0 = T.alloc_tensor(ty_args=[T.Tensor((SEB,), "int16", scope="shared")])
                    As1 = T.alloc_tensor(ty_args=[T.Tensor((SEA,), "int16", scope="shared")])
                    Bs1 = T.alloc_tensor(ty_args=[T.Tensor((SEB,), "int16", scope="shared")])
                    acc = T.alloc_tensor(
                        ty_args=[T.Tensor((TM * TN * 4,), "float32", scope="local")]
                    )
                    af = T.alloc_tensor(ty_args=[T.Tensor((2 * TM * 8,), "int16", scope="local")])
                    bf = T.alloc_tensor(ty_args=[T.Tensor((2 * TN * 8,), "int16", scope="local")])
                    w = T.amdgcn.readfirstlane(tid // 64)
                    lane = tid % 64
                    wm = w // NWN
                    wn = w % NWN
                    for i in T.unroll(TM * TN * 4):
                        acc[i] = T.float32(0)
                    dma(A, Bt, As0, Bs0, bm, bn, w, lane, 0)
                    for ko2 in range(KT // 2):
                        stage(
                            A,
                            Bt,
                            As0,
                            Bs0,
                            As1,
                            Bs1,
                            af,
                            bf,
                            acc,
                            bm,
                            bn,
                            w,
                            wm,
                            wn,
                            lane,
                            ko2 * 2 + 1,
                        )
                        stage(
                            A,
                            Bt,
                            As1,
                            Bs1,
                            As0,
                            Bs0,
                            af,
                            bf,
                            acc,
                            bm,
                            bn,
                            w,
                            wm,
                            wn,
                            lane,
                            T.min(ko2 * 2 + 2, KT - 1),
                        )
                    if out_f32:
                        for ti in T.unroll(TM):
                            for tj in T.unroll(TN):
                                for i in T.unroll(4):
                                    C[
                                        (bm * BM + wm * WTM + ti * 16 + (lane // 16) * 4 + i) * N
                                        + bn * BN
                                        + wn * WTN
                                        + tj * 16
                                        + lane % 16
                                    ] = acc[(ti * TN + tj) * 4 + i]
                    elif out_f32t:
                        for ti in T.unroll(TM):
                            for tj in T.unroll(TN):
                                C[
                                    T.Ramp(
                                        (bm * BM + wm * WTM + ti * 16 + lane % 16) * N
                                        + bn * BN
                                        + wn * WTN
                                        + tj * 16
                                        + (lane // 16) * 4,
                                        1,
                                        4,
                                    )
                                ] = acc[T.Ramp((ti * TN + tj) * 4, 1, 4)]
                    elif lds_epi:
                        # all waves are past their last LDS reads and no DMA is in flight
                        T.amdgcn.s_waitcnt(vmcnt=0)
                        T.amdgcn.s_barrier()
                        if w == 0:
                            epilogue_lds(As0, C, acc, bm, bn, wm, wn, lane)
                        elif w == 1:
                            epilogue_lds(Bs0, C, acc, bm, bn, wm, wn, lane)
                        elif w == 2:
                            epilogue_lds(As1, C, acc, bm, bn, wm, wn, lane)
                        else:
                            epilogue_lds(Bs1, C, acc, bm, bn, wm, wn, lane)
                    else:
                        # bf16 pairs packed into int32: C viewed as int32[M*N/2]
                        for ti in T.unroll(TM):
                            for tj in T.unroll(TN):
                                for j in T.unroll(2):
                                    C[
                                        (
                                            (bm * BM + wm * WTM + ti * 16 + lane % 16) * N
                                            + bn * BN
                                            + wn * WTN
                                            + tj * 16
                                            + (lane // 16) * 4
                                        )
                                        // 2
                                        + j
                                    ] = T.amdgcn.cvt_pk_bf16_f32(
                                        acc[(ti * TN + tj) * 4 + 2 * j],
                                        acc[(ti * TN + tj) * 4 + 2 * j + 1],
                                    )

    return gemm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", nargs="*", default=["4096,4096,4096", "8192,8192,8192"])
    p.add_argument("--variants", nargs="*", default=["w8e_prio", "w8e_prio_t", "w8e_prio_bf16"])
    p.add_argument("--out", default="artifacts/rocm_bf16_gemm")
    p.add_argument(
        "--repeat", type=int, default=1, help="best of N timings (shared machines are noisy)"
    )
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for shape in args.shapes:
        M, N, K = map(int, shape.split(","))
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        bt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        ref = (a @ bt.T).float()
        t_ms = min(bench(lambda: a @ bt.T) for _ in range(args.repeat))
        flops = 2 * M * N * K
        print(f"[gemm] {M}x{N}x{K} torch: {t_ms:.3f} ms {flops / t_ms / 1e9:.0f} TFLOPS")
        for variant in args.variants:
            try:
                t0 = time.perf_counter()
                f = tvm_tirx.compile(make_gemm_v1(M, N, K, variant), target=target_for(variant))
                ct = time.perf_counter() - t0
                asm = f.mod.imports[0].inspect_source("asm")
                open(os.path.join(args.out, f"gemm_{variant}_{M}x{N}x{K}.s"), "w").write(asm)
                bf16_out = VARIANTS[variant].get("out") == "bf16"
                c = torch.empty(
                    M, N, device="cuda", dtype=torch.bfloat16 if bf16_out else torch.float32
                )
                ai, bi = a.view(torch.int16).flatten(), bt.view(torch.int16).flatten()
                cf = c.view(torch.int32).flatten() if bf16_out else c.flatten()
                f(ai, bi, cf)
                err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
                ms = min(bench(lambda: f(ai, bi, cf)) for _ in range(args.repeat))
                counts, waits, meta = loop_summary(asm)
                print(
                    f"[gemm]   {variant}: {ms:.3f} ms {flops / ms / 1e9:.0f} TFLOPS ({t_ms / ms * 100:.0f}% of torch) "
                    f"rel_err {err:.2e} compile {ct:.1f}s"
                )
                print(f"           isa {counts} {meta}")
                print(f"           waits {waits}")
            except Exception as e:
                msg = [l for l in str(e).splitlines() if l.strip()]
                print(
                    f"[gemm]   {variant}: FAIL {type(e).__name__}: {msg[-1][:300] if msg else ''}"
                )


if __name__ == "__main__":
    main()
