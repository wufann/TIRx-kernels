# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MXFP4 GEMM for gfx950 (MI350X / MI355X) in TIRx-lite (``txl``).

The txl form of ``mxfp4_gemm.py``'s ``w4sa_noprio``: C[M,N] (bf16) = dequant(A) @ dequant(B)^T
with OCP MX operands -- A [M, K/2], B [N, K/2] fp4 e2m1 (two per byte, even element in the low
nibble) and E8M0 scales SA [M, K/32], SB [N, K/32], the scales pre-shuffled by
``mxfp4_gemm.shuffle_scales`` (lane group g finds its two substep bytes as one u16).

Same skeleton as ``txl_bf16_gemm``: 256x256 tiles, 4 waves x 128x128, a two-stage
``txl.rocm.LdsRing`` of ``buffer_load ... lds`` DMAs (data and scales), interleaved schedule,
LDS-staged bf16 epilogue. A stage is 256 fp4 = 128 B per row; ``v_mfma_scale_f32_16x16x128``
consumes 16 B of A and of B per lane plus one scale byte each (``opsel`` = substep), issued
through ``mfma_scale_acc`` so the 256 accumulators stay in place in AGPRs.

Usage: python -m tirx_kernels.rocm.txl_mxfp4_gemm [--shapes M,N,K ...] [--repeat N]
"""

import argparse

import torch

import tirx_kernels.tirx_lite as txl
from tvm_tirx.backend.rocm.amdgcn import SG

from .common import bench
from .mxfp4_gemm import random_mxfp4, shuffle_scales

BM = BN = 256
BKI = 32  # int32 per tile row per stage (256 fp4 = 128 B)
NWN = 2
NW = 4
NT = 256
WTM = WTN = 128
TM = TN = 8
S = 2  # 16x16x128 k-substeps per stage
CE = 4  # int32 per 16-byte chunk
CPR = BKI // CE  # 16-byte chunks per row
RPI = 64 // CPR  # rows per wave per data DMA
SE = BM * BKI  # int32 per data stage buffer
DMA_A = DMA_B = SE * 4 // 16 // NT
SROWS = 32  # rows per wave per scale DMA (64 lanes x 4 B, 8 B per row)
SDMA = BM // (NW * SROWS)  # scale DMAs per wave per operand
LOADS_PER_STAGE = DMA_A + DMA_B + 2 * SDMA
READS = TM + TN
NMFMA = TM * TN


def make_mxfp4_gemm(M, N, K):
    """The traced ``txl.Kernel`` for one (M, N, K); M, N multiples of 256, K of 512."""
    KI = K // 8  # int32 per row
    KS = K // 32  # scale bytes per row
    KT = K // (BKI * 8)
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
            kernel_attrs=txl.rocm.KernelAttributes(agpr_accumulators=True),
        )
        bn, bm = txl.cta_id()
        w = txl.wave_id()
        lane = txl.lane_id()
        wm = w // NWN
        wn = w % NWN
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
        ring = txl.rocm.LdsRing(slots)
        acc = txl.alloc_local((TM * TN * 4,), "float32")
        af = txl.alloc_local((S * TM * CE,), "int32")
        bf = txl.alloc_local((S * TN * CE,), "int32")
        sa = txl.alloc_local((TM,), "int32")
        sb = txl.alloc_local((TN,), "int32")

        def chunk(row, c):
            """int32 offset of 16-byte chunk ``c`` of tile row ``row`` (XOR-swizzled)."""
            return row * BKI + (c ^ (row % 8)) * CE

        def dma(stage, kt):
            As, Bs, SAs, SBs = ring.slot(stage)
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
            ring.issued(stage, LOADS_PER_STAGE)

        def read_frags(As, Bs, kk):
            for frag, buf, base, n in ((af, As, wm * WTM, TM), (bf, Bs, wn * WTN, TN)):
                for t in range(n):
                    row = base + t * 16 + lane % 16
                    txl.tensor_store(
                        frag,
                        [txl.Ramp((kk * n + t) * CE, 1, CE)],
                        txl.amdgcn.load(buf.ptr_to([chunk(row, kk * 4 + lane // 16)]), "int32x4"),
                    )

        def read_scales(SAs, SBs):
            # pre-shuffled: lane group g's two substep bytes are u16 number g of its row
            for dst, buf, base, n in ((sa, SAs, wm * WTM, TM), (sb, SBs, wn * WTN, TN)):
                for t in range(n):
                    txl.tensor_store(
                        dst,
                        [t],
                        txl.cast(
                            txl.amdgcn.load(
                                buf.ptr_to([(base + t * 16 + lane % 16) * 4 + lane // 16]), "uint16"
                            ),
                            "int32",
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

        def stage(k, kt_next):
            As, Bs, SAs, SBs = ring.acquire(k)
            read_frags(As, Bs, 0)
            read_scales(SAs, SBs)
            dma(k + 1, kt_next)
            mfmas(0)
            read_frags(As, Bs, 1)
            mfmas(1)
            txl.rocm.interleave(
                NMFMA,
                txl.rocm.alternate([SG.VMEM_READ] * LOADS_PER_STAGE, [SG.DS_READ] * READS),
                lead=(SG.DS_READ, READS + TM + TN),
            )
            txl.rocm.interleave(NMFMA, [])

        def epilogue(buf):
            """This wave's 128x128 bf16 tile through its own LDS buffer (rows of 16 chunks of
            16 B, chunk index XOR-swizzled by row % 16), then 16 B per lane to C."""
            for ti in range(TM):
                for tj in range(TN):
                    for j in range(2):
                        row = ti * 16 + lane % 16
                        c = (tj * 2 + (lane // 16) // 2) ^ (lane % 16)
                        a = (ti * TN + tj) * 4 + 2 * j
                        txl.amdgcn.store(
                            buf.ptr_to([(row * 16 + c) * 4 + ((lane // 16) % 2) * 2 + j]),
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
                        buf.ptr_to([((q // 16) * 16 + ((q % 16) ^ ((q // 16) % 16))) * 4]),
                        "int32x4",
                    ),
                )

        for i in range(TM * TN * 4):
            txl.tensor_store(acc, [i], txl.float32(0))
        dma(0, 0)
        with txl.serial(KT // 2) as ko2:
            stage(0, ko2 * 2 + 1)
            stage(1, txl.min(ko2 * 2 + 2, KT - 1))
        txl.amdgcn.s_waitcnt(vmcnt=0)
        # the hazard recognizer does not see the inline-asm MFMAs: let the last ones write
        # back before their accumulators are read (16x16x128: 8 passes)
        txl.amdgcn.asm("s_nop 7\n\ts_nop 7\n\ts_nop 7\n\ts_nop 7", "")
        txl.amdgcn.s_barrier()
        # each wave stages its tile through one of the four data buffers
        for wave, buf in enumerate((slots[0][0], slots[0][1], slots[1][0], slots[1][1])):
            with txl.if_(w == wave), txl.then_():
                epilogue(buf)

    return gemm


def main():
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
        f = make_mxfp4_gemm(M, N, K).compile()
        cf = c.view(torch.int32).flatten()
        f(*args_in, cf)
        err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
        ms = min(bench(lambda: f(*args_in, cf)) for _ in range(args.repeat))
        print(
            f"[txl-mxfp4] {M}x{N}x{K}: {ms:.3f} ms {2 * M * N * K / ms / 1e9:.0f} TFLOPS "
            f"rel_err {err:.2e}"
        )


if __name__ == "__main__":
    main()
