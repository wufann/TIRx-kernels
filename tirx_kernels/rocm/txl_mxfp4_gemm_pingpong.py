# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MXFP4 GEMM for gfx950 with an 8-wave ping-pong main loop (``txl.rocm.PingPong``).

Same problem, operands and data path as ``txl_mxfp4_gemm.py`` (fp4 A / B, pre-shuffled E8M0
scales, ``v_mfma_scale_f32_16x16x128_f8f6f4`` accumulating in place through
``mfma_scale_acc``), on the schedule of ``txl_bf16_gemm_pingpong.py``:

- 8 waves = two groups of 4 (one wave of each group per SIMD); group g computes rows
  g*BM/2 .. +BM/2 of the tile, wave q of a group columns q*BN/4 .. +BN/4 (256x256: 8x4 MFMA
  tiles, 128 AGPR accumulators; 128x128 for grids that 256x256 tiles do not fill).
- Scale DMAs: chunk j of 32 rows (SA's chunks, then SB's) is loaded by wave j % 8, so every
  wave issues the same number of loads per stage and one vmcnt fits all.
- Per stage (256 fp4 of K): R0 reads both substeps' fragments and the stage's scale bytes,
  C0 substep 0, R1 issues this wave's DMAs (data and scales) of stage k + 2, C1 substep 1.
  Compute phases run at ``s_setprio 1``; the groups run one phase apart.
- Every wave waits for stage k + 1 (``vmcnt(loads per stage)``) at the end of its R1, behind
  its loads of stage k + 2.
- ``per_group=False`` (default) emits one copy of the program for both groups. With a copy
  per group (``per_group=True``) LLVM spills accumulators at the join, and since the
  ``mfma_scale_acc`` MFMAs are inline asm the spill reads an accumulator before the MFMA
  has written it (a hazard the static ISA check reports); the shared program has neither.

Usage: python -m tirx_kernels.rocm.txl_mxfp4_gemm_pingpong [--shapes M,N,K ...] [--repeat N]
"""

import argparse

import torch

import tirx_kernels.tirx_lite as txl

from .common import bench
from .mxfp4_gemm import random_mxfp4, shuffle_scales

BKI = 32  # int32 per tile row per stage (256 fp4 = 128 B)
NW = 8
NT = 64 * NW
S = 2  # 16x16x128 k-substeps per stage
CE = 4  # int32 per 16-byte chunk
CPR = BKI // CE  # 16-byte chunks per row
RPI = 64 // CPR  # rows per wave per data DMA
SROWS = 32  # rows per scale DMA (64 lanes x 4 B, 8 B per row)


def make_mxfp4_gemm_pingpong(M, N, K, BM=256, BN=256, prio=1, per_group=False):
    """The traced ``txl.Kernel`` for one (M, N, K) on BMxBN tiles (256x256 or 128x128);
    M, N multiples of the tile, K of 512. Wave tile (BM / 2) x (BN / 4)."""
    WTM, WTN = BM // 2, BN // 4  # wave tile
    TM, TN = WTM // 16, WTN // 16  # MFMA tiles per wave
    DMA_A = BM * BKI * 4 // 16 // NT  # data DMAs per wave per stage
    DMA_B = BN * BKI * 4 // 16 // NT
    # scale DMAs: chunk j of SROWS rows (SA's rows, then SB's) goes to wave j % NW
    SCH_A = BM // SROWS
    SDMA = (BM + BN) // SROWS // NW  # scale DMAs per wave per stage
    LOADS_PER_STAGE = DMA_A + DMA_B + SDMA
    CPO = WTN // 8  # 16-byte chunks per row of the epilogue tile
    KI = K // 8  # int32 per row
    KS = K // 32  # scale bytes per row
    KT = K // (BKI * 8)
    assert (BM, BN) in ((256, 256), (128, 128)) and (BM + BN) // SROWS % NW == 0
    assert KT % 2 == 0 and M % BM == 0 and N % BN == 0

    @txl.kernel()
    def gemm(
        A: txl.Tensor((M * KI,), "int32"),
        Bt: txl.Tensor((N * KI,), "int32"),
        SA: txl.Tensor((M * KS // 4,), "int32"),
        SB: txl.Tensor((N * KS // 4,), "int32"),
        C: txl.Tensor((M * N // 2,), "int32"),
    ):
        txl.device_entry(
            launch=txl.rocm.LaunchConfig(grid=(N // BN, M // BM), block=NT),
            # accumulators in AGPRs: TM * TN * 4 of them (128 for a 256x256 tile)
            kernel_attrs=txl.rocm.KernelAttributes(
                agpr_accumulators=True, agpr_alloc=max(TM * TN * 4, 32)
            ),
        )
        bn, bm = txl.cta_id()
        w = txl.wave_id()
        lane = txl.lane_id()
        pp = txl.rocm.PingPong(w, num_waves=NW, prio=prio)
        q = pp.wave_in_group()
        slots = []
        for _ in range(2):
            slots.append(
                tuple(
                    txl.alloc_tensor(shape, dtype, scope="shared")
                    for shape, dtype in (
                        ((BM * BKI,), "int32"),  # A
                        ((BN * BKI,), "int32"),  # B
                        ((BM * 4,), "uint16"),  # SA: a row's 8 stage bytes as 4 u16
                        ((BN * 4,), "uint16"),  # SB
                    )
                )
            )
        acc = txl.alloc_local((TM * TN * 4,), "float32")
        af = txl.alloc_local((S * TM * CE,), "int32")
        bf = txl.alloc_local((S * TN * CE,), "int32")
        sa = txl.alloc_local((TM,), "int32")
        sb = txl.alloc_local((TN,), "int32")

        def chunk(row, c):
            """int32 offset of 16-byte chunk ``c`` of tile row ``row`` (XOR-swizzled)."""
            return row * BKI + (c ^ (row % 8)) * CE

        def dma(stage, kt):
            As, Bs, SAs, SBs = slots[stage % 2]
            for src, dst, row0, rows, n in (
                (A, As, bm * BM, BM, DMA_A),
                (Bt, Bs, bn * BN, BN, DMA_B),
            ):
                for i in range(n):
                    row = (i * NW + w) * RPI + lane // CPR
                    txl.amdgcn.buffer_load_lds(
                        src.ptr_to([row0 * KI]),
                        rows * KI * 4,
                        dst.ptr_to([(i * NW + w) * RPI * BKI]),
                        ((w * RPI + lane // CPR) * KI + ((lane % CPR) ^ (row % 8)) * CE) * 4,
                        (i * NW * RPI * KI + kt * BKI) * 4,
                    )

            # scales: lane -> row lane//2, 4-byte half lane%2 of the row's 8 stage bytes
            def scale_dma(src, dst, row0, rows, ch):
                txl.amdgcn.buffer_load_lds(
                    src.ptr_to([row0 * KS // 4]),
                    rows * KS,
                    dst.ptr_to([ch * SROWS * 4]),
                    (lane // 2) * KS + (lane % 2) * 4,
                    ch * SROWS * KS + kt * 8,
                    4,
                )

            for i in range(SDMA):
                lo, hi = i * NW, (i + 1) * NW  # chunks of this round: lo + w
                ops_a = (SA, SAs, bm * BM, BM, lo + w)
                ops_b = (SB, SBs, bn * BN, BN, lo + w - SCH_A)
                if hi <= SCH_A:
                    scale_dma(*ops_a)
                elif lo >= SCH_A:
                    scale_dma(*ops_b)
                else:  # the round straddles SA and SB: one load per wave either way
                    with txl.if_(lo + w < SCH_A):
                        with txl.then_():
                            scale_dma(*ops_a)
                        with txl.else_():
                            scale_dma(*ops_b)

        def read_frags(stage, group):
            As, Bs, SAs, SBs = slots[stage % 2]
            for kk in range(S):
                for frag, buf, base, n in ((af, As, group * WTM, TM), (bf, Bs, q * WTN, TN)):
                    for t in range(n):
                        row = base + t * 16 + lane % 16
                        txl.tensor_store(
                            frag,
                            [txl.Ramp((kk * n + t) * CE, 1, CE)],
                            txl.amdgcn.load(
                                buf.ptr_to([chunk(row, kk * 4 + lane // 16)]), "int32x4"
                            ),
                        )
            # pre-shuffled: lane group g's two substep bytes are u16 number g of its row
            for dst, buf, base, n in ((sa, SAs, group * WTM, TM), (sb, SBs, q * WTN, TN)):
                for t in range(n):
                    row = base + t * 16 + lane % 16
                    txl.tensor_store(
                        dst,
                        [t],
                        txl.cast(
                            txl.amdgcn.load(buf.ptr_to([row * 4 + lane // 16]), "uint16"), "int32"
                        ),
                    )

        def mfmas(kk):
            # D = B_tile @ A_tile^T (row-contiguous bf16 epilogue); scale byte = substep kk
            for ti in range(TM):
                for tj in range(TN):
                    tile = txl.Ramp((ti * TN + tj) * 4, 1, 4)
                    txl.tensor_store(
                        acc,
                        [tile],
                        txl.amdgcn.mfma_scale_acc(
                            "16x16x128",
                            bf[txl.Ramp((kk * TN + tj) * CE, 1, CE)],
                            af[txl.Ramp((kk * TM + ti) * CE, 1, CE)],
                            acc[tile],
                            sb[tj],
                            sa[ti],
                            opsel_a=kk,
                            opsel_b=kk,
                        ),
                    )

        def stage(k, group, kt_next=None, last=False):
            """Stage ``k`` (trace-time slot parity; ``kt_next`` the runtime k-tile of stage
            k + 2, None when there is none)."""
            with pp.memory(lgkmcnt=0):  # the slot is free for refills after this barrier
                read_frags(k, group)
            if last:
                with pp.compute():
                    mfmas(0)
                    mfmas(1)
                return
            ready = LOADS_PER_STAGE if kt_next is not None else 0
            with pp.compute():
                mfmas(0)
            # per_group=False: one copy of the program for both groups, so both wait in R1
            g0 = per_group and group == 0
            with pp.memory(vmcnt=None if g0 else ready):
                if kt_next is not None:
                    dma(k + 2, kt_next)
            with pp.compute(vmcnt=ready if g0 else None):
                mfmas(1)

        def program(group):
            with txl.serial((KT - 2) // 2) as ko2:
                stage(0, group, ko2 * 2 + 2)
                stage(1, group, ko2 * 2 + 3)
            stage(KT - 2, group)
            stage(KT - 1, group, last=True)

        def epilogue(buf, off, group, wq):
            """Wave ``wq`` of ``group``: its bf16 tile through LDS at ``buf[off:]`` (int32; rows
            of CPO 16-byte chunks, chunk index XOR-swizzled by row % CPO), then 16 B per lane."""
            for ti in range(TM):
                for tj in range(TN):
                    for j in range(2):
                        row = ti * 16 + lane % 16
                        c = (tj * 2 + (lane // 16) // 2) ^ (lane % CPO)
                        a = (ti * TN + tj) * 4 + 2 * j
                        txl.amdgcn.store(
                            buf.ptr_to([off + (row * CPO + c) * 4 + ((lane // 16) % 2) * 2 + j]),
                            txl.amdgcn.cvt_pk_bf16_f32(acc[a], acc[a + 1]),
                        )
            for it in range(WTM * WTN // 8 // 64):
                r = it * 64 + lane  # 16-byte chunk r: row r // CPO, chunk r % CPO
                txl.amdgcn.store(
                    C.ptr_to(
                        [
                            (bm * BM + group * WTM + r // CPO) * (N // 2)
                            + (bn * BN + wq * WTN) // 2
                            + (r % CPO) * 4
                        ]
                    ),
                    txl.amdgcn.load(
                        buf.ptr_to(
                            [off + ((r // CPO) * CPO + ((r % CPO) ^ ((r // CPO) % CPO))) * 4]
                        ),
                        "int32x4",
                    ),
                )

        # epilogue regions (int32): each wave's tile in one of the four data buffers
        tile_i32 = WTM * WTN // 2
        regions = []
        for buf, rows in (
            (slots[0][0], BM),
            (slots[0][1], BN),
            (slots[1][0], BM),
            (slots[1][1], BN),
        ):
            size = rows * BKI
            for off in range(0, size - tile_i32 + 1, tile_i32):
                regions.append((buf, off))
        assert len(regions) >= NW, "the epilogue tiles do not fit in the data buffers"

        for i in range(TM * TN * 4):
            txl.tensor_store(acc, [i], txl.float32(0))
        dma(0, 0)
        dma(1, 1)
        txl.amdgcn.s_waitcnt(vmcnt=LOADS_PER_STAGE)  # stage 0 is in LDS
        txl.amdgcn.s_barrier()
        pp.run(program, per_group=per_group)
        txl.amdgcn.s_waitcnt(vmcnt=0)
        # the hazard recognizer does not see the inline-asm MFMAs: let the last ones write
        # back before their accumulators are read (16x16x128: 8 passes)
        txl.amdgcn.asm("s_nop 7\n\ts_nop 7\n\ts_nop 7\n\ts_nop 7", "")
        txl.amdgcn.s_barrier()
        for wave in range(NW):
            with txl.if_(w == wave), txl.then_():
                epilogue(*regions[wave], wave // (NW // 2), wave % (NW // 2))

    return gemm


def main():
    from .txl_mxfp4_gemm import make_mxfp4_gemm

    p = argparse.ArgumentParser()
    p.add_argument("--shapes", nargs="*", default=["4096,4096,4096", "8192,8192,8192"])
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args()
    gen = torch.Generator().manual_seed(0)
    for shape in args.shapes:
        M, N, K = map(int, shape.split(","))
        pa, sa, da = random_mxfp4(M, K, gen)
        pb, sb, db = random_mxfp4(N, K, gen)
        ref = (da.cuda() @ db.cuda().T).float()
        args_in = [
            x.cuda().view(torch.int32).flatten()
            for x in (pa, pb, shuffle_scales(sa), shuffle_scales(sb))
        ]
        c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        cf = c.view(torch.int32).flatten()
        for name, make in (("4-wave", make_mxfp4_gemm), ("ping-pong", make_mxfp4_gemm_pingpong)):
            f = make(M, N, K).compile()
            c.zero_()
            f(*args_in, cf)
            err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
            ms = min(bench(lambda: f(*args_in, cf)) for _ in range(args.repeat))
            print(
                f"[{name}] {M}x{N}x{K}: {ms:.3f} ms {2 * M * N * K / ms / 1e9:.0f} TFLOPS "
                f"rel_err {err:.2e}"
            )


if __name__ == "__main__":
    main()
