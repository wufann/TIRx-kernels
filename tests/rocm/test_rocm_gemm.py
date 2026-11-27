# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Correctness of the gfx950 GEMMs in ``tirx_kernels.rocm`` at small shapes.

Skipped unless torch sees a gfx950 GPU. Run on the device with
``pytest -o addopts="" tests/rocm``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def _is_gfx950() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"


pytestmark = pytest.mark.skipif(not _is_gfx950(), reason="requires a gfx950 GPU")


def _rel_err(out, ref):
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


@pytest.mark.parametrize(
    "variant, shape",
    [
        ("w4e_prio_bf16_agpr_bdma_lepi", (512, 512, 512)),
        ("w4e_prio_bf16_agpr", (512, 256, 1024)),
        ("w8e_prio", (256, 512, 512)),
        ("t128_w4_bk64", (256, 384, 512)),
    ],
)
def test_bf16_gemm(variant, shape):
    import tvm_tirx
    from tirx_kernels.rocm.bf16_gemm import VARIANTS, make_gemm_v1, target_for

    M, N, K = shape
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    bt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    f = tvm_tirx.compile(make_gemm_v1(M, N, K, variant), target=target_for(variant))
    bf16_out = VARIANTS[variant].get("out") == "bf16"
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16 if bf16_out else torch.float32)
    f(
        a.view(torch.int16).flatten(),
        bt.view(torch.int16).flatten(),
        c.view(torch.int32).flatten() if bf16_out else c.flatten(),
    )
    torch.cuda.synchronize()
    assert _rel_err(c, (a @ bt.T).float()) < 1e-2


@pytest.mark.parametrize("variant", ["w4", "w4s", "w4sa_noprio", "w4sab_noprio"])
def test_mxfp4_gemm(variant):
    import tvm_tirx
    from tirx_kernels.rocm.mxfp4_gemm import (
        TARGET,
        VARIANTS,
        make_mxfp4_gemm,
        random_mxfp4,
        shuffle_b,
        shuffle_scales,
    )

    M, N, K = 512, 256, 1024
    gen = torch.Generator().manual_seed(0)
    pa, sa, da = random_mxfp4(M, K, gen)
    pb, sb, db = random_mxfp4(N, K, gen)
    cfg = VARIANTS[variant]
    if cfg["shuf"]:
        sa, sb = shuffle_scales(sa), shuffle_scales(sb)
    if cfg.get("bpre"):
        pb = shuffle_b(pb)
    args = [x.cuda().view(torch.int32).flatten() for x in (pa, pb, sa, sb)]
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    f = tvm_tirx.compile(make_mxfp4_gemm(M, N, K, variant), target=TARGET)
    f(*args, c.view(torch.int32).flatten())
    torch.cuda.synchronize()
    assert _rel_err(c, (da.cuda() @ db.cuda().T).float()) < 1e-2
