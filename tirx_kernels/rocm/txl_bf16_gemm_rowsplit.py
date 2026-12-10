# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""BF16 GEMM for gfx950: 4 waves, LDS ring refilled by regions (1.5 stages of DMA lookahead).

Same problem and data layout as ``txl_bf16_gemm.py`` (C = A @ Bt^T, bf16 as int16 bit
patterns, bf16 output packed in int32, 256x256x64 tiles, 4 waves x 128x128 with AGPR
accumulators, XOR-swizzled ``buffer_load ... lds`` DMAs into a two-slot ring), but each slot
is released in two parts instead of at once:

- Region ``a`` holds the stage's B tile and the first 64 A rows of each wave row (A rows
  0..63 and 128..191); region ``b`` the other A rows. Each region of each slot is its own LDS
  allocation, so LLVM tells a DMA into one from a read of another.
- A stage is computed in two halves by A rows. Half a uses the B fragments (whole stage, both
  substeps, kept in registers) and the half-a A fragments; half b reuses those B fragments
  with the half-b A fragments. Fragments are read one half ahead, between the MFMAs of the
  current half (two register sets for B, two for A).
- Barrier Y_k (before half a of stage k) finds region a of stage k read by every wave, so
  stage k + 2's region a is issued right after it; barrier X_k (before half b) does the same
  for region b. Each byte is thus refilled half a stage after its last read instead of a
  whole stage, and the DMA for it has 1.5 stages to land instead of 1.

``txl.rocm.LdsRing(..., regions=("a", "b"))`` does the vmcnt accounting and checks at trace
time that no region is read before its loads were waited for or refilled while in use.
Compared with the 8-wave ``txl_bf16_gemm_pingpong.py``: the same bytes of LDS feed twice the
MFMAs per wave (128x128 instead of 128x64), and the DMA lookahead is longer; one wave per
SIMD has less latency hiding. Which wins depends on the shape (``dispatch.py``).

Usage: python -m tirx_kernels.rocm.txl_bf16_gemm_rowsplit [--shapes M,N,K ...] [--repeat N]
"""

import argparse

import torch

import tirx_kernels.tirx_lite as txl
from tvm_tirx.backend.rocm.amdgcn import SG

from .common import bench, bench_cold
from .txl_bf16_gemm_pingpong import tile_order

BM = BN = 256
BK = 64
NWM = NWN = 2
NW = NWM * NWN
NT = 64 * NW
WTM, WTN = BM // NWM, BN // NWN  # 128x128 wave tile
TM, TN = WTM // 16, WTN // 16  # 8x8 MFMA tiles per wave
HTM = TM // 2  # MFMA tile rows per half
S = BK // 32  # MFMA k-substeps per stage
CPR = BK // 8  # 16-byte chunks per tile row
RPI = 64 // CPR  # tile rows one wave covers per DMA instruction (8)
HALF = BM // 2  # A rows per region (HROWS of each wave row)
HROWS = WTM // 2  # A rows of one wave in one region (64)
DMA_AH = HALF * BK * 2 // 16 // NT  # DMAs per lane for one A region (4)
DMA_B = BN * BK * 2 // 16 // NT  # DMAs per lane for B (8)
NMFMA = HTM * TN * S  # MFMAs per half (64)


def make_bf16_gemm_rowsplit(M, N, K, prio=1, group_m=4):
    """The traced ``txl.Kernel`` for one (M, N, K); M, N multiples of 256, K of 256."""
    KT = K // BK
    assert M % BM == 0 and N % BN == 0 and KT % 2 == 0 and KT >= 4

    @txl.kernel()
    def gemm(
        A: txl.Tensor((M * K,), "int16"),
        Bt: txl.Tensor((N * K,), "int16"),
        C: txl.Tensor((M * N // 2,), "int32"),
    ):
        txl.device_entry(
            launch=txl.rocm.LaunchConfig(grid=(N // BN, M // BM), block=NT),
            kernel_attrs=txl.rocm.KernelAttributes(agpr_accumulators=True),
        )
        bn, bm = tile_order(*txl.cta_id(), N // BN, M // BM, group_m)
        w = txl.wave_id()
        lane = txl.lane_id()
        wm = w // NWN
        wn = w % NWN
        slots = []
        for _ in range(2):
            slots.append(
                {
                    "a": (
                        txl.alloc_tensor((HALF * BK,), "int16", scope="shared"),  # A half a
                        txl.alloc_tensor((BN * BK,), "int16", scope="shared"),  # B
                    ),
                    "b": txl.alloc_tensor((HALF * BK,), "int16", scope="shared"),  # A half b
                }
            )
        ring = txl.rocm.LdsRing(slots, regions=("a", "b"))
        acc = txl.alloc_local((TM * TN * 4,), "float32")
        af = txl.alloc_local((2 * S * HTM * 8,), "int16")  # [half set][substep][tile]
        bf = txl.alloc_local((2 * S * TN * 8,), "int16")  # [stage parity][substep][tile]

        def chunk(row, c):
            """Element offset of 16-byte chunk ``c`` of tile row ``row`` (XOR-swizzled)."""
            return row * BK + ((c ^ (row % 8)) * 8)

        def dma(dst, src, row0, rows, n, row_of, kt):
            # instruction i of wave w fills local rows (i*NW + w)*RPI .. +RPI of ``dst``;
            # ``row_of(i)`` is the global row (relative to row0) of local row (i*NW)*RPI
            for i in range(n):
                txl.amdgcn.buffer_load_lds(
                    src.ptr_to([row0 * K]),
                    rows * K * 2,
                    dst.ptr_to([(i * NW + w) * RPI * BK]),
                    ((w * RPI + lane // CPR) * K + ((lane % CPR) ^ (lane // CPR)) * 8) * 2,
                    (row_of(i) * K + kt * BK) * 2,
                )

        def fill(stage, region, kt):
            if region == "a":
                ah, b = ring.slot(stage, "a")
                dma(ah, A, bm * BM, BM, DMA_AH, a_rows(0), kt)
                dma(b, Bt, bn * BN, BN, DMA_B, lambda i: i * NW * RPI, kt)
                ring.issued(stage, DMA_AH + DMA_B, "a")
            else:
                dma(ring.slot(stage, "b"), A, bm * BM, BM, DMA_AH, a_rows(1), kt)
                ring.issued(stage, DMA_AH, "b")

        def a_rows(h):
            # region h holds A rows wm*128 + h*64 + 0..63 for wm = 0, 1: local row
            # lr = wm*64 + r. Local rows (i*NW)*RPI .. +NW*RPI (32) stay inside one wm block.
            def row_of(i):
                lr = i * NW * RPI
                return (lr // HROWS) * WTM + h * HROWS + lr % HROWS

            return row_of

        def read_a(buf, hset):
            for kk in range(S):
                for t in range(HTM):
                    row = wm * HROWS + t * 16 + lane % 16
                    txl.tensor_store(
                        af,
                        [txl.Ramp(((hset * S + kk) * HTM + t) * 8, 1, 8)],
                        txl.amdgcn.load(buf.ptr_to([chunk(row, kk * 4 + lane // 16)]), "int16x8"),
                    )

        def read_b(buf, bset):
            for kk in range(S):
                for t in range(TN):
                    row = wn * WTN + t * 16 + lane % 16
                    txl.tensor_store(
                        bf,
                        [txl.Ramp(((bset * S + kk) * TN + t) * 8, 1, 8)],
                        txl.amdgcn.load(buf.ptr_to([chunk(row, kk * 4 + lane // 16)]), "int16x8"),
                    )

        def mfmas(h, bset):
            # D = Bt_tile @ A_tile^T; both substeps of an accumulator back to back
            for t in range(HTM):
                ti = h * HTM + t
                for tj in range(TN):
                    tile = txl.Ramp((ti * TN + tj) * 4, 1, 4)
                    for kk in range(S):
                        txl.tensor_store(
                            acc,
                            [tile],
                            txl.amdgcn.mfma(
                                "16x16x32",
                                "bf16",
                                bf[txl.Ramp(((bset * S + kk) * TN + tj) * 8, 1, 8)],
                                af[txl.Ramp(((h * S + kk) * HTM + t) * 8, 1, 8)],
                                acc[tile],
                            ),
                        )

        def segment(h, bset, dmas, reads, issue):
            """Half ``h`` of a stage: ``issue()`` (the DMAs and LDS reads for later halves),
            then the half's MFMAs, with the DMAs / reads spread between them."""
            if prio:
                txl.amdgcn.s_setprio(prio)
            issue()
            mfmas(h, bset)
            txl.rocm.interleave(
                NMFMA, txl.rocm.alternate([SG.VMEM_READ] * dmas, [SG.DS_READ] * reads)
            )
            if prio:
                txl.amdgcn.s_setprio(0)

        def stage(s, kt2, last=False):
            """Stage ``s`` (trace-time number; slot s % 2); ``kt2`` the runtime k-tile of stage
            s + 2, or None when there is none."""
            ring.sync((s, "b"))  # Y_s: half b of s has landed; region a of s is free

            def issue_a():
                if kt2 is not None:
                    fill(s + 2, "a", kt2)
                read_a(ring.read(s, "b"), 1)

            segment(0, s % 2, DMA_AH + DMA_B if kt2 is not None else 0, S * HTM, issue_a)
            if last:
                segment(1, s % 2, 0, 0, lambda: None)
                return
            ring.sync((s + 1, "a"))  # X_s: region b of s is free

            def issue_b():
                if kt2 is not None:
                    fill(s + 2, "b", kt2)
                ah, b = ring.read(s + 1, "a")
                read_b(b, (s + 1) % 2)
                read_a(ah, 0)

            segment(1, s % 2, DMA_AH if kt2 is not None else 0, S * (TN + HTM), issue_b)

        def epilogue(lo, hi):
            """This wave's 128x128 bf16 tile through LDS: rows 0..63 at ``lo`` and 64..127 at
            ``hi`` ((buffer, offset) pairs, 16 KB each; rows of 16 chunks of 16 B, chunk
            index XOR-swizzled by row % 16), then 16 B per lane to C."""
            for ti in range(TM):
                buf, off = lo if ti < HTM else hi
                for tj in range(TN):
                    for j in range(2):
                        row = (ti % HTM) * 16 + lane % 16
                        c = (tj * 2 + (lane // 16) // 2) ^ (lane % 16)
                        a = (ti * TN + tj) * 4 + 2 * j
                        txl.amdgcn.store(
                            buf.ptr_to([off + (row * 16 + c) * 8 + ((lane // 16) % 2) * 4 + 2 * j]),
                            txl.amdgcn.cvt_pk_bf16_f32(acc[a], acc[a + 1]),
                        )
            for it in range(WTM * WTN // 8 // 64):
                q = it * 64 + lane  # 16-byte chunk q: row q // 16, chunk q % 16
                buf, off = lo if it < WTM * WTN // 8 // 64 // 2 else hi
                r = (q // 16) % HROWS
                txl.amdgcn.store(
                    C.ptr_to(
                        [
                            (bm * BM + wm * WTM + q // 16) * (N // 2)
                            + (bn * BN + wn * WTN) // 2
                            + (q % 16) * 4
                        ]
                    ),
                    txl.amdgcn.load(
                        buf.ptr_to([off + (r * 16 + ((q % 16) ^ (r % 16))) * 8]), "int32x4"
                    ),
                )

        for i in range(TM * TN * 4):
            txl.tensor_store(acc, [i], txl.float32(0))
        for st in range(2):
            fill(st, "a", st)
            fill(st, "b", st)
        ring.sync((0, "a"))
        ah, b = ring.read(0, "a")
        read_b(b, 0)
        read_a(ah, 0)
        with txl.serial((KT - 2) // 2) as ko2:  # trace stages 0, 1 = k-tiles 2*ko2, +1
            stage(0, ko2 * 2 + 2)
            stage(1, ko2 * 2 + 3)
        stage(2, None)  # k-tiles KT - 2 and KT - 1 (the ring's stage numbers continue)
        stage(3, None, last=True)
        # every wave is past its last LDS read and no DMA is in flight
        txl.amdgcn.s_waitcnt(vmcnt=0, lgkmcnt=0)
        txl.amdgcn.s_barrier()
        # LDS for the epilogue: B buffers (32 KB) for waves 0, 1; A halves (16 KB) for 2, 3
        regions = [
            ((slots[0]["a"][1], 0), (slots[0]["a"][1], HROWS * 128)),
            ((slots[1]["a"][1], 0), (slots[1]["a"][1], HROWS * 128)),
            ((slots[0]["a"][0], 0), (slots[0]["b"], 0)),
            ((slots[1]["a"][0], 0), (slots[1]["b"], 0)),
        ]
        for wave in range(NW):
            with txl.if_(w == wave), txl.then_():
                epilogue(*regions[wave])

    return gemm


def main():
    from .txl_bf16_gemm_pingpong import make_bf16_gemm_pingpong

    p = argparse.ArgumentParser()
    p.add_argument("--shapes", nargs="*", default=["4096,4096,4096", "8192,8192,8192"])
    p.add_argument("--repeat", type=int, default=3, help="best of N warm timings")
    args = p.parse_args()
    for shape in args.shapes:
        M, N, K = map(int, shape.split(","))
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        bt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        ref = (a @ bt.T).float()
        c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        args_k = [
            x.view(dt).flatten()
            for x, dt in ((a, torch.int16), (bt, torch.int16), (c, torch.int32))
        ]
        tw = min(bench(lambda: a @ bt.T) for _ in range(args.repeat))
        tc = bench_cold(lambda: a @ bt.T)
        for name, make in (
            ("rowsplit", make_bf16_gemm_rowsplit),
            ("ping-pong", make_bf16_gemm_pingpong),
        ):
            f = make(M, N, K).compile()
            c.zero_()
            f(*args_k)
            err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
            w = min(bench(lambda: f(*args_k)) for _ in range(args.repeat))
            cl = bench_cold(lambda: f(*args_k))
            print(
                f"[{name}] {M}x{N}x{K}: warm {tw / w * 100:.0f}% / cold {tc / cl * 100:.0f}% "
                f"of torch, rel_err {err:.2e}"
            )


if __name__ == "__main__":
    main()
