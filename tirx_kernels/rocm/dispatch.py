# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Shape -> kernel-variant dispatch for the BF16 and MXFP4 GEMMs (library-level view).

BF16 candidates are ``bf16_gemm.py`` (TVMScript) variants, the 8-wave ping-pong TIRx-lite
kernel (``txl_bf16_gemm_pingpong.py``) on several tiles, named ``pp{BM}x{BN}k{BK}``, and the
4-wave region-refill kernel (``txl_bf16_gemm_rowsplit.py``, ``ROWSPLIT``). MXFP4
candidates are the 4-wave ``txl_mxfp4_gemm.py`` (``w4``) and the ping-pong kernel
(``txl_mxfp4_gemm_pingpong.py``) on 256x256 / 128x128 tiles (``pp256``, ``pp128``).
``compile_variant`` builds any of them.

Single-shape tuning (CAKE's term) picks the best variant per shape by measurement; the
library view also needs a rule for shapes it has not seen. Both are recorded here:
``tune`` sweeps the candidates on a shape list and writes a JSON table; ``heuristic`` /
``mxfp4_heuristic`` are the fallback rules distilled from those tables.

Usage: python -m tirx_kernels.rocm.dispatch --tune [--kind bf16|mxfp4] [--shapes M,N,K ...]
       [--out table.json]
"""

import argparse
import json
import os
import re

import torch

import tvm_tirx

from .bf16_gemm import BASE, VARIANTS, make_gemm_v1, target_for
from .common import bench, bench_cold

NUM_CU = 256  # MI350X / MI355X
PINGPONG = "pp256x256k64"
ROWSPLIT = "rs256x256k64"
CANDIDATES = [
    ROWSPLIT,
    PINGPONG,
    "pp256x192k64",
    "pp128x256k64",
    "pp256x128k64",
    "pp128x128k64",
    "pp128x128k128",
    "w4e_prio_bf16_agpr",
    "w8e_prio_bf16",
    "t128_w4_bk64",
    "t128_w4_bk128",
    "t128_w8_bk64",
    "t128_w8_bk128",
]
MXFP4_CANDIDATES = ["w4", "pp256", "pp128"]
SHAPES = [
    "8192,8192,8192",
    "4096,8192,2048",
    "8192,4096,2048",
    "8192,2048,4096",
    "4096,4096,4096",
    "2048,4096,4096",
    "2048,2048,4096",
    "2048,2048,2048",
]
_PP = re.compile(r"(?:pp|rs)(\d+)x(\d+)k(\d+)$")


# Throughput of a ping-pong tile relative to 256x256 when every CU is busy (8192^3, warm)
PP_EFFICIENCY = {PINGPONG: 1.0, "pp256x192k64": 0.88, "pp128x256k64": 0.87, "pp128x128k64": 0.78}


def heuristic(M, N, K):
    """The ping-pong tile with the lowest modelled time: waves of tiles over the 256 CUs
    (``ceil(tiles / 256)``) x tile area / the tile's full-GPU efficiency (``PP_EFFICIENCY``).
    Going from the largest tile down, a smaller tile replaces the current pick only if it is
    modelled at least 10% faster (a partly filled wave of big tiles runs faster than the
    full-GPU efficiency says). In effect: 256x256 when its tiles fill the CUs, 256x192 when
    the last wave of 256x256 tiles would be mostly empty (2048x11008x4096: 344 tiles of
    256x256 = 1.34 waves vs 464 of 256x192 = 1.81), else 128x256, else 128x128. A 256x256
    pick runs on the 4-wave region-refill kernel (``ROWSPLIT``) when the shape allows (best or
    within 1% of the best on 8 of 9 such shapes, warm and cold; 4% behind ping-pong on
    8192x2048x4096). M must be a multiple of 128, N of 8, K of 128.

    Measured on MI355X (``--tune`` over 25 shapes, warm and cold): the rule picks the best
    candidate on all 25 in both modes; see the dispatch section of the ROCm wiki kernels.md."""

    def cost(v):
        BM, BN, _ = _tile(v)
        tiles = (M // BM) * -(-N // BN)
        return -(-tiles // NUM_CU) * BM * BN / PP_EFFICIENCY[v]

    fits = [v for v in PP_EFFICIENCY if applicable(v, M, N, K)]  # largest tile first
    if not fits:
        raise ValueError(f"no kernel for {M}x{N}x{K}: M must be a multiple of 128, K of 128")
    pick = fits[0]
    for v in fits[1:]:
        if cost(v) < 0.9 * cost(pick):
            pick = v
    if pick == PINGPONG and applicable(ROWSPLIT, M, N, K):
        return ROWSPLIT  # same tile, 1.5 stages of DMA lookahead
    return pick


def mxfp4_heuristic(M, N, K):
    """Ping-pong on 256x256 tiles once they fill the GPU, else on 128x128 tiles.

    Measured on MI355X (``--tune --kind mxfp4`` over 15 shapes, warm): the rule picks the best
    candidate on all 15. 256x256 ping-pong is 5-9% faster than the 4-wave ``w4`` kernel on
    full grids; on smaller grids 128x128 ping-pong is 1.2-2.0x faster than ``w4``."""
    return "pp256" if (M // 256) * (N // 256) >= NUM_CU else "pp128"


def _tile(variant):
    m = _PP.match(variant)
    if m:
        return tuple(int(x) for x in m.groups())
    cfg = {**BASE, **VARIANTS[variant]}
    return cfg["BM"], cfg["BN"], cfg["BK"]


def compile_variant(variant, M, N, K, kind="bf16"):
    """The compiled kernel of a candidate: ``f(A, Bt, C)`` (int16 / int16 / int32 views) for
    bf16, ``f(A, B, SA, SB, C)`` for mxfp4."""
    if kind == "mxfp4":
        if variant == "w4":
            from .txl_mxfp4_gemm import make_mxfp4_gemm

            return make_mxfp4_gemm(M, N, K).compile()
        from .txl_mxfp4_gemm_pingpong import make_mxfp4_gemm_pingpong

        t = int(variant[2:])
        return make_mxfp4_gemm_pingpong(M, N, K, t, t).compile()
    if variant == ROWSPLIT:
        from .txl_bf16_gemm_rowsplit import make_bf16_gemm_rowsplit

        return make_bf16_gemm_rowsplit(M, N, K).compile()
    if _PP.match(variant):
        from .txl_bf16_gemm_pingpong import make_bf16_gemm_pingpong

        return make_bf16_gemm_pingpong(M, N, K, *_tile(variant)).compile()
    return tvm_tirx.compile(make_gemm_v1(M, N, K, variant), target=target_for(variant))


def applicable(variant, M, N, K, kind="bf16"):
    if kind == "mxfp4":
        t = 256 if variant in ("w4", "pp256") else 128
        return M % t == 0 and N % t == 0 and K % 512 == 0
    BM, BN, BK = _tile(variant)
    if variant == ROWSPLIT:
        return M % BM == 0 and N % BN == 0 and K % (2 * BK) == 0 and K >= 4 * BK
    if _PP.match(variant):  # a partial last column of tiles is masked
        return M % BM == 0 and N % 8 == 0 and K % (2 * BK) == 0
    return M % BM == 0 and N % BN == 0 and (K // BK) % 2 == 0


def _bf16_problem(M, N, K):
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    bt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    args = [
        x.view(dt).flatten() for x, dt in ((a, torch.int16), (bt, torch.int16), (c, torch.int32))
    ]
    return args, c, (a @ bt.T).float(), (lambda: a @ bt.T)


def _mxfp4_problem(M, N, K):
    from .mxfp4_gemm import random_mxfp4, shuffle_scales

    gen = torch.Generator().manual_seed(0)
    pa, sa, da = random_mxfp4(M, K, gen)
    pb, sb, db = random_mxfp4(N, K, gen)
    args = [
        x.cuda().view(torch.int32).flatten()
        for x in (pa, pb, shuffle_scales(sa), shuffle_scales(sb))
    ]
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    return [*args, c.view(torch.int32).flatten()], c, (da.cuda() @ db.cuda().T).float(), None


def tune(shapes, repeat, out, kind="bf16", cold=False):
    candidates, rule = (
        (MXFP4_CANDIDATES, mxfp4_heuristic) if kind == "mxfp4" else (CANDIDATES, heuristic)
    )
    table = {}
    for shape in shapes:
        M, N, K = map(int, shape.split(","))
        args, c, ref, torch_fn = (_mxfp4_problem if kind == "mxfp4" else _bf16_problem)(M, N, K)
        timer = (
            (lambda fn: bench_cold(fn))
            if cold
            else (lambda fn: min(bench(fn) for _ in range(repeat)))
        )
        t_ms = timer(torch_fn) if torch_fn else None
        res = {}
        for v in candidates:
            if not applicable(v, M, N, K, kind):
                continue
            f = compile_variant(v, M, N, K, kind)
            c.zero_()
            f(*args)
            err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
            assert err < 1e-2, (shape, v, err)
            res[v] = timer(lambda: f(*args))
        best, pick = min(res, key=res.get), rule(M, N, K)
        flops = 2 * M * N * K
        table[shape] = {
            "best": best,
            "heuristic": pick,
            "torch_ms": t_ms,
            "ms": res,
            "best_tflops": flops / res[best] / 1e9,
            "heuristic_tflops": flops / res[pick] / 1e9,
        }
        ref_note = f", torch {flops / t_ms / 1e9:.0f} TF" if t_ms else ""
        print(
            f"[dispatch {kind}] {shape}: best {best} {flops / res[best] / 1e9:.0f} TF, "
            f"heuristic {pick} {flops / res[pick] / 1e9:.0f} TF{ref_note}; "
            + " ".join(
                f"{v}={res[best] / ms:.2f}" for v, ms in sorted(res.items(), key=lambda x: x[1])
            )
        )
    if out:
        json.dump(table, open(out, "w"), indent=1)
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tune", action="store_true")
    p.add_argument("--kind", choices=("bf16", "mxfp4"), default="bf16")
    p.add_argument("--shapes", nargs="*", default=SHAPES)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--cold", action="store_true", help="time each call after a cache flush")
    p.add_argument("--out", default=None, help="JSON table (default artifacts/rocm_<kind>_gemm/)")
    args = p.parse_args()
    if args.tune:
        out = args.out or f"artifacts/rocm_{args.kind}_gemm/dispatch_table.json"
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        tune(args.shapes, args.repeat, out, args.kind, args.cold)


if __name__ == "__main__":
    main()
