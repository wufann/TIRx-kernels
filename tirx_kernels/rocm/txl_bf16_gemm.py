# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""BF16 GEMM for gfx950 (MI350X / MI355X) in TIRx-lite (``txl``).

The txl form of ``bf16_gemm.py``'s best variant (``w4e_prio_bf16_agpr_bdma_lepi``):
C[M,N] = A[M,K] @ Bt[N,K]^T, A / Bt row-major bf16 (as int16 bit patterns), bf16 output
packed in int32.

- 256x256x64 workgroup tiles, 4 waves x 128x128 (8x8 MFMA 16x16x32 tiles per wave),
  accumulators in AGPRs (``KernelAttributes(agpr_accumulators=True)``).
- Two LDS stages, one allocation per stage, driven by ``txl.rocm.LdsRing``: stage k+1's
  ``buffer_load ... lds`` DMAs go out right after stage k is acquired (vmcnt + barrier).
  16-byte chunks are XOR-swizzled (chunk ^ row % 8) against LDS bank conflicts.
- Substep-1 fragments are read while substep-0 MFMAs run; ``txl.rocm.interleave`` spreads
  the DMAs and LDS reads between the MFMAs; ``s_setprio 1`` around the MFMA block.
- Epilogue through LDS: each wave packs its 128x128 tile to bf16 in its own stage buffer,
  then writes 16 bytes per lane.

Every LDS and global access is an explicit ``txl.amdgcn`` instruction, as the TIRx-lite
low-level IR contract requires.

Usage: python -m tirx_kernels.rocm.txl_bf16_gemm [--shapes M,N,K ...] [--repeat N]
"""

import argparse

import torch

import tirx_kernels.tirx_lite as txl
from tvm_tirx.backend.rocm.amdgcn import SG

from .common import bench, loop_summary

BM = BN = 256
BK = 64
NWM = NWN = 2
NW = NWM * NWN
NT = 64 * NW
WTM, WTN = BM // NWM, BN // NWN  # 128x128 wave tile
TM, TN = WTM // 16, WTN // 16  # 8x8 MFMA tiles per wave
S = BK // 32  # MFMA k-substeps per stage
CPR = BK // 8  # 16-byte chunks per tile row
RPI = 64 // CPR  # tile rows one wave covers per DMA instruction
SE = BM * BK  # int16 elements per stage buffer (A and B alike)
DMA_A = DMA_B = SE * 2 // 16 // NT  # 16-byte DMAs per lane per stage
READS = TM + TN  # ds_read_b128 per substep
NMFMA = TM * TN  # MFMAs per substep


def make_bf16_gemm(M, N, K):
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
            kernel_attrs=txl.rocm.KernelAttributes(agpr_accumulators=True),
        )
        bn, bm = txl.cta_id()
        w = txl.wave_id()
        lane = txl.lane_id()
        wm = w // NWN
        wn = w % NWN
        As0 = txl.alloc_tensor((SE,), "int16", scope="shared")
        Bs0 = txl.alloc_tensor((SE,), "int16", scope="shared")
        As1 = txl.alloc_tensor((SE,), "int16", scope="shared")
        Bs1 = txl.alloc_tensor((SE,), "int16", scope="shared")
        acc = txl.alloc_local((TM * TN * 4,), "float32")
        af = txl.alloc_local((2 * TM * 8,), "int16")
        bf = txl.alloc_local((2 * TN * 8,), "int16")
        ring = txl.rocm.LdsRing([(As0, Bs0), (As1, Bs1)])

        def chunk(row, c):
            """Element offset of 16-byte chunk ``c`` of tile row ``row`` (XOR-swizzled)."""
            return row * BK + ((c ^ (row % 8)) * 8)

        def dma(stage, kt):
            # wave w, instruction i covers tile rows (i*NW + w)*RPI .. +RPI; lane -> row
            # lane//CPR, chunk lane%CPR. The resource spans this block's rows; voffset is
            # loop-invariant, the k-tile advance goes into soffset.
            As, Bs = ring.slot(stage)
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
            ring.issued(stage, DMA_A + DMA_B)

        def read_frags(As, Bs, kk):
            # lane: row l%16 of a 16-row block, chunk kk*4 + l//16
            for frag, buf, base, n in ((af, As, wm * WTM, TM), (bf, Bs, wn * WTN, TN)):
                for t in range(n):
                    row = base + t * 16 + lane % 16
                    txl.tensor_store(
                        frag,
                        [txl.Ramp(((kk % 2) * n + t) * 8, 1, 8)],
                        txl.amdgcn.load(buf.ptr_to([chunk(row, kk * 4 + lane // 16)]), "int16x8"),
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
                            bf[txl.Ramp(((kk % 2) * TN + tj) * 8, 1, 8)],
                            af[txl.Ramp(((kk % 2) * TM + ti) * 8, 1, 8)],
                            acc[tile],
                        ),
                    )

        def stage(k, kt_next):
            As, Bs = ring.acquire(k)
            read_frags(As, Bs, 0)
            txl.amdgcn.s_setprio(1)
            dma(k + 1, kt_next)
            mfmas(0)
            read_frags(As, Bs, 1)
            mfmas(1)
            # substep 0: the next stage's DMAs and substep 1's reads between its MFMAs
            txl.rocm.interleave(
                NMFMA,
                txl.rocm.alternate([SG.VMEM_READ] * (DMA_A + DMA_B), [SG.DS_READ] * READS),
                lead=(SG.DS_READ, READS),
            )
            txl.rocm.interleave(NMFMA, [])
            txl.amdgcn.s_setprio(0)

        def epilogue(buf):
            """This wave's 128x128 bf16 tile through its own 32 KB LDS buffer: rows of 16
            chunks of 16 B, chunk index XOR-swizzled by row % 16; then 16 B per lane to C."""
            for ti in range(TM):
                for tj in range(TN):
                    for j in range(2):
                        # lane: row ti*16 + l%16, bf16 cols tj*16 + (l//16)*4 + 2j .. +2
                        row = ti * 16 + lane % 16
                        c = (tj * 2 + (lane // 16) // 2) ^ (lane % 16)
                        a = (ti * TN + tj) * 4 + 2 * j
                        txl.amdgcn.store(
                            buf.ptr_to([(row * 16 + c) * 8 + ((lane // 16) % 2) * 4 + 2 * j]),
                            txl.amdgcn.cvt_pk_bf16_f32(acc[a], acc[a + 1]),
                        )
            for it in range(WTM * WTN // 8 // 64):
                q = it * 64 + lane  # 16-byte chunk q: row q // 16, chunk q % 16
                txl.amdgcn.store(
                    C.ptr_to(
                        [
                            (bm * BM + wm * WTM + q // 16) * (N // 2)
                            + (bn * BN + wn * WTN) // 2
                            + (q % 16) * 4
                        ]
                    ),
                    txl.amdgcn.load(
                        buf.ptr_to([((q // 16) * 16 + ((q % 16) ^ ((q // 16) % 16))) * 8]),
                        "int32x4",
                    ),
                )

        for i in range(TM * TN * 4):
            txl.tensor_store(acc, [i], txl.float32(0))
        dma(0, 0)
        with txl.serial(KT // 2) as ko2:
            stage(0, ko2 * 2 + 1)
            stage(1, txl.min(ko2 * 2 + 2, KT - 1))
        # every wave is past its last LDS read and no DMA is in flight
        txl.amdgcn.s_waitcnt(vmcnt=0)
        txl.amdgcn.s_barrier()
        for wave, buf in enumerate((As0, Bs0, As1, Bs1)):
            with txl.if_(w == wave), txl.then_():
                epilogue(buf)

    return gemm


def main():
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
        kernel = make_bf16_gemm(M, N, K)
        f = kernel.compile()
        c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        ai, bi, ci = (
            x.view(dt).flatten()
            for x, dt in ((a, torch.int16), (bt, torch.int16), (c, torch.int32))
        )
        f(ai, bi, ci)
        err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
        ms = min(bench(lambda: f(ai, bi, ci)) for _ in range(args.repeat))
        counts, waits, meta = loop_summary(f.mod.imports[0].inspect_source("asm"))
        flops = 2 * M * N * K
        print(
            f"[txl-gemm] {M}x{N}x{K}: {ms:.3f} ms {flops / ms / 1e9:.0f} TFLOPS "
            f"({t_ms / ms * 100:.0f}% of torch {t_ms:.3f} ms) rel_err {err:.2e}"
        )
        print(f"           isa {counts} {meta}")
        print(f"           waits {waits}")


if __name__ == "__main__":
    main()
