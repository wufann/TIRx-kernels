# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""BF16 GEMM for gfx950 with an 8-wave ping-pong main loop (``txl.rocm.PingPong``).

Same problem and data layout as ``txl_bf16_gemm.py`` (C = A @ Bt^T, bf16 as int16 bit
patterns, bf16 output packed in int32, 256x256x64 tiles, XOR-swizzled two-slot LDS ring of
``buffer_load ... lds`` DMAs), but the schedule hides memory work behind MFMAs by running two
wave groups one phase apart instead of interleaving everything inside one wave:

- 8 waves = two groups of 4 (one wave of each group per SIMD). Group g computes rows
  g*128 .. +128 of the tile; wave q of a group computes columns q*64 .. +64 (8x4 MFMA
  16x16x32 tiles, 128 AGPR accumulators).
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

BM = BN = 256
BK = 64
NW = 8
NT = 64 * NW
WTM, WTN = BM // 2, BN // 4  # 128x64 wave tile
TM, TN = WTM // 16, WTN // 16  # 8x4 MFMA tiles per wave
S = BK // 32  # MFMA k-substeps per stage
CPR = BK // 8  # 16-byte chunks per tile row
RPI = 64 // CPR  # tile rows one wave covers per DMA instruction
SE = BM * BK  # int16 elements per stage buffer (A and B alike)
DMA_A = DMA_B = SE * 2 // 16 // NT  # 16-byte DMAs per lane per stage
NDMA = DMA_A + DMA_B


def make_bf16_gemm_pingpong(M, N, K, prio=1, per_group=False):
    """The traced ``txl.Kernel`` for one (M, N, K); M, N multiples of 256, K of 128."""
    KT = K // BK
    assert M % BM == 0 and N % BN == 0 and KT % 2 == 0

    @txl.kernel()
    def gemm(
        A: txl.Tensor((M * K,), "int16"),
        Bt: txl.Tensor((N * K,), "int16"),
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
        As0 = txl.alloc_tensor((SE,), "int16", scope="shared")
        Bs0 = txl.alloc_tensor((SE,), "int16", scope="shared")
        As1 = txl.alloc_tensor((SE,), "int16", scope="shared")
        Bs1 = txl.alloc_tensor((SE,), "int16", scope="shared")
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
                (Bt, Bs, bn * BN, BN, DMA_B),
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
            # lane: row l%16 of a 16-row block, chunk kk*4 + l//16; both substeps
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

        def mfmas(kk):
            # D = Bt_tile @ A_tile^T: a lane holds C[row l%16, cols (l//16)*4 .. +4]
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
            # wait for stage k + 1 behind the DMAs of stage k + 2 (if issued)
            ready = NDMA if kt_next is not None else 0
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
            """Wave ``wq`` of ``group``: its 128x64 bf16 tile through 16 KB of LDS: rows of 8 chunks of 16 B,
            chunk index XOR-swizzled by row % 8; then 16 B per lane to C."""
            for ti in range(TM):
                for tj in range(TN):
                    for j in range(2):
                        # lane: row ti*16 + l%16, bf16 cols tj*16 + (l//16)*4 + 2j .. +2
                        row = ti * 16 + lane % 16
                        c = (tj * 2 + (lane // 16) // 2) ^ (lane % 8)
                        a = (ti * TN + tj) * 4 + 2 * j
                        txl.amdgcn.store(
                            buf.ptr_to([off + (row * 8 + c) * 8 + ((lane // 16) % 2) * 4 + 2 * j]),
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
                        buf.ptr_to([off + ((r // 8) * 8 + ((r % 8) ^ ((r // 8) % 8))) * 8]),
                        "int32x4",
                    ),
                )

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
                buf = (As0, Bs0, As1, Bs1)[wave // 2]
                epilogue(buf, (wave % 2) * WTM * WTN, wave // (NW // 2), wave % (NW // 2))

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
