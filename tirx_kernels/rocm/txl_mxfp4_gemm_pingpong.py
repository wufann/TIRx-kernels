# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MXFP4 GEMM for gfx950 with an 8-wave ping-pong main loop (``txl.rocm.PingPong``).

Same problem, operands and data path as ``txl_mxfp4_gemm.py`` (fp4 A / B, pre-shuffled E8M0
scales, ``v_mfma_scale_f32_16x16x128_f8f6f4`` accumulating in place through
``mfma_scale_acc``), on the schedule of ``txl_bf16_gemm_pingpong.py``:

- 8 waves = two groups of 4 (one wave of each group per SIMD); group g computes rows
  g*128 .. +128 of the 256x256 tile, wave q of a group columns q*64 .. +64 (8x4 MFMA tiles,
  128 AGPR accumulators).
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

BM = BN = 256
BKI = 32  # int32 per tile row per stage (256 fp4 = 128 B)
NW = 8
NT = 64 * NW
WTM, WTN = BM // 2, BN // 4  # 128x64 wave tile
TM, TN = WTM // 16, WTN // 16  # 8x4 MFMA tiles per wave
S = 2  # 16x16x128 k-substeps per stage
CE = 4  # int32 per 16-byte chunk
CPR = BKI // CE  # 16-byte chunks per row
RPI = 64 // CPR  # rows per wave per data DMA
SE = BM * BKI  # int32 per data stage buffer
DMA_A = DMA_B = SE * 4 // 16 // NT
SROWS = 32  # rows per wave per scale DMA (64 lanes x 4 B, 8 B per row)
SDMA = BM // (NW * SROWS)  # scale DMAs per wave per operand
LOADS_PER_STAGE = DMA_A + DMA_B + 2 * SDMA


def make_mxfp4_gemm_pingpong(M, N, K, prio=1, per_group=False):
    """The traced ``txl.Kernel`` for one (M, N, K); M, N multiples of 256, K of 512."""
    KI = K // 8  # int32 per row
    KS = K // 32  # scale bytes per row
    KT = K // (BKI * 8)
    assert KT % 2 == 0 and M % BM == 0 and N % BN == 0 and SDMA >= 1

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
            # two waves per SIMD: 256 registers each, half of them accumulators
            kernel_attrs=txl.rocm.KernelAttributes(agpr_accumulators=True, agpr_alloc=128),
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
                        ((SE,), "int32"),  # A
                        ((SE,), "int32"),  # B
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
            for src, dst, row0, rows in ((A, As, bm * BM, BM), (Bt, Bs, bn * BN, BN)):
                for i in range(DMA_A):
                    row = (i * NW + w) * RPI + lane // CPR
                    txl.amdgcn.buffer_load_lds(
                        src.ptr_to([row0 * KI]),
                        rows * KI * 4,
                        dst.ptr_to([(i * NW + w) * RPI * BKI]),
                        ((w * RPI + lane // CPR) * KI + ((lane % CPR) ^ (row % 8)) * CE) * 4,
                        (i * NW * RPI * KI + kt * BKI) * 4,
                    )
            # scales: lane -> row lane//2, 4-byte half lane%2 of the row's 8 stage bytes
            for src, dst, row0, rows in ((SA, SAs, bm * BM, BM), (SB, SBs, bn * BN, BN)):
                for i in range(SDMA):
                    txl.amdgcn.buffer_load_lds(
                        src.ptr_to([row0 * KS // 4]),
                        rows * KS,
                        dst.ptr_to([(i * NW + w) * SROWS * 4]),
                        (w * SROWS + lane // 2) * KS + (lane % 2) * 4,
                        i * NW * SROWS * KS + kt * 8,
                        4,
                    )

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
            """Wave ``wq`` of ``group``: its 128x64 bf16 tile through 16 KB of LDS (rows of 8
            chunks of 16 B, chunk index XOR-swizzled by row % 8), then 16 B per lane to C."""
            for ti in range(TM):
                for tj in range(TN):
                    for j in range(2):
                        row = ti * 16 + lane % 16
                        c = (tj * 2 + (lane // 16) // 2) ^ (lane % 8)
                        a = (ti * TN + tj) * 4 + 2 * j
                        txl.amdgcn.store(
                            buf.ptr_to([off + (row * 8 + c) * 4 + ((lane // 16) % 2) * 2 + j]),
                            txl.amdgcn.cvt_pk_bf16_f32(acc[a], acc[a + 1]),
                        )
            for it in range(WTM * WTN // 8 // 64):
                r = it * 64 + lane  # 16-byte chunk r: row r // 8, chunk r % 8
                txl.amdgcn.store(
                    C.ptr_to(
                        [
                            (bm * BM + group * WTM + r // 8) * (N // 2)
                            + (bn * BN + wq * WTN) // 2
                            + (r % 8) * 4
                        ]
                    ),
                    txl.amdgcn.load(
                        buf.ptr_to([off + ((r // 8) * 8 + ((r % 8) ^ ((r // 8) % 8))) * 4]),
                        "int32x4",
                    ),
                )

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
        # each wave stages its tile through half of one of the four data buffers
        bufs = (slots[0][0], slots[0][1], slots[1][0], slots[1][1])
        for wave in range(NW):
            with txl.if_(w == wave), txl.then_():
                epilogue(
                    bufs[wave // 2],
                    (wave % 2) * WTM * WTN // 2,
                    wave // (NW // 2),
                    wave % (NW // 2),
                )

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
