# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""BF16 GEMM for gfx950 with an 8-wave ping-pong main loop (``txl.rocm.PingPong``).

Same problem and data layout as ``txl_bf16_gemm.py`` (C = A @ Bt^T, bf16 as int16 bit
patterns, bf16 output packed in int32, 256x256x64 tiles by default, XOR-swizzled two-slot
LDS ring of ``buffer_load ... lds`` DMAs), but the schedule hides memory work behind MFMAs
by running two wave groups one phase apart instead of interleaving everything inside one
wave:

- 8 waves = two groups of 4 (one wave of each group per SIMD). Group g computes rows
  g*BM/2 .. +BM/2 of the tile; wave q of a group computes columns q*BN/4 .. +BN/4 (on the
  default 256x256 tile: 8x4 MFMA 16x16x32 tiles, 128 AGPR accumulators). Tiles 128x256,
  256x128 and 128x128 (BK 64 or 128) serve grids too small for 256x256 (``dispatch.py``).
- Each stage k is four phases: R0 reads both 32-k substeps' fragments of stage k; C0 runs
  substep 0's 32 MFMAs; R1 issues this wave's DMAs of stage k + 2; C1 runs substep 1. Compute
  phases run at ``s_setprio 1``; every phase ends with ``s_barrier`` (``PingPong``), so while
  one group runs a compute phase the other runs a memory phase on the same SIMD.
- Slot k % 2 is free once group 1's R0 of stage k has passed its barrier: that is the R1
  phase of either group. Every wave waits for stage k + 1 at the end of its R1, behind its
  DMAs of stage k + 2 (``vmcnt(DMAs per stage)``); for both groups that precedes the barrier
  before group 0's next R0.
- ``per_group=False`` (default): one copy of the program for both groups, the group index a
  runtime value (``PingPong.run(..., per_group=False)``). ``per_group=True`` traces a copy per
  group and moves group 0's wait to the end of C1 (one more phase of DMA latency); it is as
  fast, but register allocation over two copies of the loop spills a few registers.

Usage: python -m tirx_kernels.rocm.txl_bf16_gemm_pingpong [--shapes M,N,K ...] [--repeat N]
"""

import argparse

import torch

import tirx_kernels.tirx_lite as txl

from .common import bench, loop_summary

NW = 8
NT = 64 * NW
NUM_XCD = 8  # MI350X / MI355X: workgroup i is dispatched to XCD i % 8


def tile_order(bx, by, gn, gm, group_m):
    """(bn, bm) of workgroup (bx, by) on a gn x gm tile grid.

    ``group_m=None``: the launch order. Otherwise XCD-aware grouped order: XCD x (which gets
    the workgroups with linear id L, L % 8 == x) takes the contiguous logical tiles
    t = x * T/8 + L // 8, and logical tiles run down ``group_m`` tile rows before moving to
    the next column, so the workgroups sharing an L2 also share A rows and B columns. Needs
    T % 8 == 0 (else the launch order is kept); ``group_m`` is halved until it divides gm."""
    total = gn * gm
    if group_m is None or total % NUM_XCD:
        return bx, by
    while gm % group_m:
        group_m //= 2
    lin = by * gn + bx
    t = (lin % NUM_XCD) * (total // NUM_XCD) + lin // NUM_XCD
    return (t % (group_m * gn)) // group_m, (t // (group_m * gn)) * group_m + t % group_m


def make_bf16_gemm_pingpong(M, N, K, BM=256, BN=256, BK=64, prio=1, per_group=False, group_m=4):
    """The traced ``txl.Kernel`` for one (M, N, K) on BMxBN tiles with BK-deep stages.

    BM in {128, 256}, BN in {128, 192, 256}, BK in {64, 128}; M a multiple of BM, K of 2 * BK,
    N of 8 (a partial last column of tiles reads zeros past N and masks its stores). Wave
    tile (BM / 2) x (BN / 4); a stage has BK / 32 MFMA substeps, the first half run in C0 and
    the second half in C1. ``group_m``: tile order (``tile_order``; None = launch order)."""
    WTM, WTN = BM // 2, BN // 4  # wave tile
    TM, TN = WTM // 16, WTN // 16  # MFMA tiles per wave
    S = BK // 32  # MFMA k-substeps per stage
    CPR = BK // 8  # 16-byte chunks per tile row
    RPI = 64 // CPR  # tile rows one wave covers per DMA instruction
    DMA_A = BM * BK * 2 // 16 // NT  # 16-byte DMAs per lane per stage
    DMA_B = BN * BK * 2 // 16 // NT
    NDMA = DMA_A + DMA_B
    CPO = WTN // 8  # 16-byte chunks per row of the epilogue tile
    KT = K // BK
    GN = -(-N // BN)  # tile columns; the last one may be partial
    assert BM in (128, 256) and BN in (128, 192, 256) and BK in (64, 128)
    assert M % BM == 0 and N % 8 == 0 and KT % 2 == 0
    assert 2 * (BM + BN) * BK * 2 <= 160 * 1024, "two stages must fit in 160 KB of LDS"

    @txl.kernel()
    def gemm(
        A: txl.Tensor((M * K,), "int16"),
        Bt: txl.Tensor((N * K,), "int16"),
        C: txl.Tensor((M * N // 2,), "int32"),
    ):
        txl.device_entry(
            launch=txl.rocm.LaunchConfig(grid=(GN, M // BM), block=NT),
            # accumulators in AGPRs: TM * TN * 4 of them (128 for a 256x256 tile)
            kernel_attrs=txl.rocm.KernelAttributes(
                agpr_accumulators=True, agpr_alloc=max(TM * TN * 4, 32)
            ),
        )
        bn, bm = tile_order(*txl.cta_id(), GN, M // BM, group_m)
        # rows of Bt this tile may read: loads past them return zero
        rows_b = BN if N % BN == 0 else txl.min(BN, N - bn * BN)
        w = txl.wave_id()
        lane = txl.lane_id()
        pp = txl.rocm.PingPong(w, num_waves=NW, prio=prio)
        q = pp.wave_in_group()
        As0 = txl.alloc_tensor((BM * BK,), "int16", scope="shared")
        Bs0 = txl.alloc_tensor((BN * BK,), "int16", scope="shared")
        As1 = txl.alloc_tensor((BM * BK,), "int16", scope="shared")
        Bs1 = txl.alloc_tensor((BN * BK,), "int16", scope="shared")
        slots = [(As0, Bs0), (As1, Bs1)]
        acc = txl.alloc_local((TM * TN * 4,), "float32")
        af = txl.alloc_local((S * TM * 8,), "int16")
        bf = txl.alloc_local((S * TN * 8,), "int16")

        def chunk(row, c):
            """Element offset of 16-byte chunk ``c`` of tile row ``row`` (XOR-swizzled)."""
            return row * BK + ((c ^ (row % 8)) * 8)

        def dma(stage, kt):
            # as in txl_bf16_gemm.py with 8 waves: instruction i of wave w covers tile rows
            # (i*NW + w)*RPI .. +RPI; voffset is loop-invariant, the k-tile goes into soffset.
            As, Bs = slots[stage % 2]
            for src, dst, row0, rows, n in (
                (A, As, bm * BM, BM, DMA_A),
                (Bt, Bs, bn * BN, rows_b, DMA_B),
            ):
                for i in range(n):
                    row = (i * NW + w) * RPI + lane // CPR
                    txl.amdgcn.buffer_load_lds(
                        src.ptr_to([row0 * K]),
                        rows * K * 2,
                        dst.ptr_to([(i * NW + w) * RPI * BK]),
                        ((w * RPI + lane // CPR) * K + ((lane % CPR) ^ (row % 8)) * 8) * 2,
                        (i * NW * RPI * K + kt * BK) * 2,
                    )

        def read_frags(stage, group):
            # lane: row l%16 of a 16-row block, chunk kk*4 + l//16; all substeps
            As, Bs = slots[stage % 2]
            for kk in range(S):
                for frag, buf, base, n in ((af, As, group * WTM, TM), (bf, Bs, q * WTN, TN)):
                    for t in range(n):
                        row = base + t * 16 + lane % 16
                        txl.tensor_store(
                            frag,
                            [txl.Ramp((kk * n + t) * 8, 1, 8)],
                            txl.amdgcn.load(
                                buf.ptr_to([chunk(row, kk * 4 + lane // 16)]), "int16x8"
                            ),
                        )

        def mfmas(substeps):
            # D = Bt_tile @ A_tile^T: a lane holds C[row l%16, cols (l//16)*4 .. +4]
            for kk in substeps:
                for ti in range(TM):
                    for tj in range(TN):
                        tile = txl.Ramp((ti * TN + tj) * 4, 1, 4)
                        txl.tensor_store(
                            acc,
                            [tile],
                            txl.amdgcn.mfma(
                                "16x16x32",
                                "bf16",
                                bf[txl.Ramp((kk * TN + tj) * 8, 1, 8)],
                                af[txl.Ramp((kk * TM + ti) * 8, 1, 8)],
                                acc[tile],
                            ),
                        )

        first, second = range(S // 2), range(S // 2, S)

        def stage(k, group, kt_next=None, last=False):
            """Stage ``k`` (trace-time slot parity; ``kt_next`` the runtime k-tile of stage
            k + 2, None when there is none)."""
            with pp.memory(lgkmcnt=0):  # the slot is free for refills after this barrier
                read_frags(k, group)
            if last:
                with pp.compute():
                    mfmas(range(S))
                return
            # wait for stage k + 1 behind the DMAs of stage k + 2 (if issued)
            ready = NDMA if kt_next is not None else 0
            with pp.compute():
                mfmas(first)
            # per_group=False: one copy of the program for both groups, so both wait in R1
            g0 = per_group and group == 0
            with pp.memory(vmcnt=None if g0 else ready):
                if kt_next is not None:
                    dma(k + 2, kt_next)
            with pp.compute(vmcnt=ready if g0 else None):
                mfmas(second)

        def program(group):
            with txl.serial((KT - 2) // 2) as ko2:
                stage(0, group, ko2 * 2 + 2)
                stage(1, group, ko2 * 2 + 3)
            stage(KT - 2, group)
            stage(KT - 1, group, last=True)

        def swz(row, c):
            """Physical chunk of logical chunk ``c`` in epilogue row ``row``: XOR by row % CPO
            for a power-of-two CPO, else rotated by row."""
            return c ^ (row % CPO) if CPO & (CPO - 1) == 0 else (c + row) % CPO

        def epilogue(buf, off, group, wq):
            """Wave ``wq`` of ``group``: its bf16 tile through LDS at ``buf[off:]`` (rows of
            CPO 16-byte chunks, swizzled by ``swz``), then 16 B per lane (masked past N)."""
            for ti in range(TM):
                for tj in range(TN):
                    for j in range(2):
                        # lane: row ti*16 + l%16, bf16 cols tj*16 + (l//16)*4 + 2j .. +2
                        row = ti * 16 + lane % 16
                        c = swz(row, tj * 2 + (lane // 16) // 2)
                        a = (ti * TN + tj) * 4 + 2 * j
                        txl.amdgcn.store(
                            buf.ptr_to(
                                [off + (row * CPO + c) * 8 + ((lane // 16) % 2) * 4 + 2 * j]
                            ),
                            txl.amdgcn.cvt_pk_bf16_f32(acc[a], acc[a + 1]),
                        )
            for it in range(WTM * WTN // 8 // 64):
                r = it * 64 + lane  # 16-byte chunk r: row r // CPO, chunk r % CPO
                col = bn * BN + wq * WTN + (r % CPO) * 8

                def store(r=r, col=col):
                    txl.amdgcn.store(
                        C.ptr_to([(bm * BM + group * WTM + r // CPO) * (N // 2) + col // 2]),
                        txl.amdgcn.load(
                            buf.ptr_to([off + ((r // CPO) * CPO + swz(r // CPO, r % CPO)) * 8]),
                            "int32x4",
                        ),
                    )

                if N % BN:
                    with txl.if_(col < N), txl.then_():
                        store()
                else:
                    store()

        # epilogue regions: each wave's tile in one of the four stage buffers
        regions = []
        for buf, size in ((As0, BM * BK), (Bs0, BN * BK), (As1, BM * BK), (Bs1, BN * BK)):
            for off in range(0, size - WTM * WTN + 1, WTM * WTN):
                regions.append((buf, off))
        assert len(regions) >= NW, "the epilogue tiles do not fit in the stage buffers"

        for i in range(TM * TN * 4):
            txl.tensor_store(acc, [i], txl.float32(0))
        dma(0, 0)
        dma(1, 1)
        txl.amdgcn.s_waitcnt(vmcnt=NDMA)  # stage 0 is in LDS, stage 1 may be in flight
        txl.amdgcn.s_barrier()
        pp.run(program, per_group=per_group)
        # every wave is past its last LDS read and no DMA is in flight
        txl.amdgcn.s_waitcnt(vmcnt=0)
        txl.amdgcn.s_barrier()
        for wave in range(NW):
            with txl.if_(w == wave), txl.then_():
                epilogue(*regions[wave], wave // (NW // 2), wave % (NW // 2))

    return gemm


def main():
    from .txl_bf16_gemm import make_bf16_gemm

    p = argparse.ArgumentParser()
    p.add_argument("--shapes", nargs="*", default=["4096,4096,4096", "8192,8192,8192"])
    p.add_argument("--repeat", type=int, default=1, help="best of N timings")
    args = p.parse_args()
    for shape in args.shapes:
        M, N, K = map(int, shape.split(","))
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        bt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        ref = (a @ bt.T).float()
        t_ms = min(bench(lambda: a @ bt.T) for _ in range(args.repeat))
        c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        ai, bi, ci = (
            x.view(dt).flatten()
            for x, dt in ((a, torch.int16), (bt, torch.int16), (c, torch.int32))
        )
        for name, make in (("4-wave", make_bf16_gemm), ("ping-pong", make_bf16_gemm_pingpong)):
            f = make(M, N, K).compile()
            c.zero_()
            f(ai, bi, ci)
            err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
            ms = min(bench(lambda: f(ai, bi, ci)) for _ in range(args.repeat))
            counts, waits, meta = loop_summary(f.mod.imports[0].inspect_source("asm"))
            flops = 2 * M * N * K
            print(
                f"[{name}] {M}x{N}x{K}: {ms:.3f} ms {flops / ms / 1e9:.0f} TFLOPS "
                f"({t_ms / ms * 100:.0f}% of torch {t_ms:.3f} ms) rel_err {err:.2e}"
            )
            print(f"           isa {counts} {meta}")
            print(f"           waits {waits}")


if __name__ == "__main__":
    main()
