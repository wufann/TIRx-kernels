# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Shape -> kernel-variant dispatch for the BF16 GEMM (library-level view).

Candidates are ``bf16_gemm.py`` (TVMScript) variants and ``PINGPONG``, the 8-wave ping-pong
TIRx-lite kernel (``txl_bf16_gemm_pingpong.py``); ``compile_variant`` builds either.

Single-shape tuning (CAKE's term) picks the best variant per shape by measurement; the
library view also needs a rule for shapes it has not seen. Both are recorded here:
``tune`` sweeps the candidates on a shape list and writes a JSON table; ``heuristic``
is the fallback rule distilled from that table.

Usage: python -m tirx_kernels.rocm.dispatch --tune [--shapes M,N,K ...] [--out table.json]
"""

import argparse
import json
import os

import torch

import tvm_tirx

from .bf16_gemm import BASE, VARIANTS, make_gemm_v1, target_for
from .common import bench

PINGPONG = "txl_pingpong"
CANDIDATES = [
    PINGPONG,
    "w4e_prio_bf16_agpr",
    "w8e_prio_bf16",
    "t128_w4_bk64",
    "t128_w4_bk128",
    "t128_w8_bk64",
    "t128_w8_bk128",
]
NUM_CU = 256  # MI350X / MI355X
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


def heuristic(M, N, K):
    """256x256 tiles on the 8-wave ping-pong schedule once they fill the GPU, else 128x128
    (8 waves with BK=128 while the 128x128 tiles fit in one wave of CUs, else 4 waves with
    BK=64).

    Measured on MI355X (``--tune`` over 17 shapes, warm): the ping-pong kernel is the best
    candidate on every shape with at least 256 tiles of 256x256 (5-14% over the 4-wave
    ``w4e_prio_bf16_agpr``), and the rule picks the best (or a tie within 1%) on all 17."""
    if (M // 256) * (N // 256) >= NUM_CU:
        return PINGPONG
    tiles128 = (M // 128) * (N // 128)
    return "t128_w8_bk128" if tiles128 <= NUM_CU else "t128_w4_bk64"


def compile_variant(variant, M, N, K):
    """The compiled kernel ``f(A, Bt, C)`` of a candidate (int16 / int16 / int32 views)."""
    if variant == PINGPONG:
        from .txl_bf16_gemm_pingpong import make_bf16_gemm_pingpong

        return make_bf16_gemm_pingpong(M, N, K).compile()
    return tvm_tirx.compile(make_gemm_v1(M, N, K, variant), target=target_for(variant))


def applicable(variant, M, N, K):
    cfg = {**BASE, **VARIANTS.get(variant, {})}
    if variant == PINGPONG:
        cfg = {"BM": 256, "BN": 256, "BK": 64}
    return M % cfg["BM"] == 0 and N % cfg["BN"] == 0 and (K // cfg["BK"]) % 2 == 0


def run_variant(variant, M, N, K, a, bt, repeat):
    f = compile_variant(variant, M, N, K)
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    ai, bi, cf = (
        a.view(torch.int16).flatten(),
        bt.view(torch.int16).flatten(),
        c.view(torch.int32).flatten(),
    )
    f(ai, bi, cf)
    return c, min(bench(lambda: f(ai, bi, cf)) for _ in range(repeat))


def tune(shapes, repeat, out):
    table = {}
    for shape in shapes:
        M, N, K = map(int, shape.split(","))
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        bt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        ref = a @ bt.T
        t_ms = min(bench(lambda: a @ bt.T) for _ in range(repeat))
        res = {}
        for v in CANDIDATES:
            if not applicable(v, M, N, K):
                continue
            c, ms = run_variant(v, M, N, K, a, bt, repeat)
            err = ((c.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
            assert err < 1e-2, (shape, v, err)
            res[v] = ms
        best = min(res, key=res.get)
        flops = 2 * M * N * K
        table[shape] = {
            "best": best,
            "heuristic": heuristic(M, N, K),
            "torch_ms": t_ms,
            "ms": res,
            "best_tflops": flops / res[best] / 1e9,
            "heuristic_tflops": flops / res[heuristic(M, N, K)] / 1e9,
            "torch_tflops": flops / t_ms / 1e9,
        }
        e = table[shape]
        print(
            f"[dispatch] {shape}: best {best} {e['best_tflops']:.0f} TF ({t_ms / res[best] * 100:.0f}% of torch), "
            f"heuristic {e['heuristic']} {e['heuristic_tflops']:.0f} TF ({t_ms / res[e['heuristic']] * 100:.0f}%), "
            f"torch {e['torch_tflops']:.0f} TF"
        )
    if out:
        json.dump(table, open(out, "w"), indent=1)
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tune", action="store_true")
    p.add_argument("--shapes", nargs="*", default=SHAPES)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--out", default="artifacts/rocm_bf16_gemm/dispatch_table.json")
    args = p.parse_args()
    if args.tune:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        tune(args.shapes, args.repeat, args.out)


if __name__ == "__main__":
    main()
