# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""TIRx-lite on ROCm: the gfx950 entry, its guards, and the txl GEMMs.

Tracing needs no GPU; the correctness cases run on a gfx950 GPU only.
Run with ``pytest -o addopts="" tests/rocm``. No ``from __future__ import annotations``:
tirx-lite reads the live annotations of kernel parameters.
"""

import pytest

import tirx_kernels.tirx_lite as txl
from tirx_kernels.tirx_lite.low_level_ir import LowLevelIRContractError

torch = pytest.importorskip("torch")


def _is_gfx950() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"


requires_gfx950 = pytest.mark.skipif(not _is_gfx950(), reason="requires a gfx950 GPU")


def _launch(**kwargs):
    return txl.rocm.LaunchConfig(grid=kwargs.pop("grid", 2), block=kwargs.pop("block", 128))


def test_rocm_entry_traces_waves_and_attributes():
    @txl.kernel()
    def k(out: txl.Tensor((256,), "int32")):
        txl.device_entry(
            launch=_launch(),
            kernel_attrs=txl.rocm.KernelAttributes(agpr_accumulators=True, waves_per_eu=2),
        )
        v = txl.alloc_local((1,), "int32")
        txl.tensor_store(v, [0], txl.wave_id() * 64 + txl.lane_id())
        txl.amdgcn.store(out.ptr_to([txl.cta_id() * 128 + txl.thread_id()]), v[0])

    assert repr(k) == "<txl.kernel k waves=2>"
    attrs = k.func.attrs
    assert attrs["rocm.llvm_fn_attrs"]["amdgpu-agpr-alloc"] == "256"
    assert attrs["rocm.llvm_fn_attrs"]["amdgpu-waves-per-eu"] == "2,2"
    assert k.default_target()["llvm-options"] == ["amdgpu-mfma-vgpr-form=0"]
    text = k.func.script()
    assert "threadIdx.x" in text and "blockIdx.x" in text and "readfirstlane" in text


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (lambda: txl.warp_id(), "txl.wave_id"),
        (lambda: txl.smem_pool(), "alloc_tensor"),
        (lambda: txl.specialize(), "wave_id"),
    ],
)
def test_cuda_only_apis_explain_themselves(body, message):
    with pytest.raises(RuntimeError, match=message):

        @txl.kernel()
        def k(out: txl.Tensor((64,), "int32")):
            txl.device_entry(launch=_launch(grid=1, block=64))
            body()


def test_contract_rejects_plain_lds_access():
    """LDS (and global) accesses must be explicit txl.amdgcn instructions."""
    with pytest.raises(LowLevelIRContractError):

        @txl.kernel()
        def k(out: txl.Tensor((64,), "int32")):
            txl.device_entry(launch=_launch(grid=1, block=64))
            lds = txl.alloc_tensor((64,), "int32", scope="shared")
            v = txl.alloc_local((1,), "int32")
            txl.tensor_store(v, [0], lds[txl.lane_id()])
            txl.amdgcn.store(out.ptr_to([txl.lane_id()]), v[0])


def test_rocm_entry_rejects_partial_waves():
    with pytest.raises(ValueError, match="multiple of 64"):
        txl.rocm.LaunchConfig(grid=1, block=96)


@requires_gfx950
def test_txl_bf16_gemm():
    from tirx_kernels.rocm.txl_bf16_gemm import make_bf16_gemm

    M, N, K = 512, 256, 512
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    bt = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    f = make_bf16_gemm(M, N, K).compile()
    f(a.view(torch.int16).flatten(), bt.view(torch.int16).flatten(), c.view(torch.int32).flatten())
    torch.cuda.synchronize()
    ref = (a @ bt.T).float()
    assert ((c.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2


@requires_gfx950
def test_txl_mxfp4_gemm():
    from tirx_kernels.rocm.mxfp4_gemm import random_mxfp4, shuffle_scales
    from tirx_kernels.rocm.txl_mxfp4_gemm import make_mxfp4_gemm

    M, N, K = 512, 256, 1024
    gen = torch.Generator().manual_seed(0)
    pa, sa, da = random_mxfp4(M, K, gen)
    pb, sb, db = random_mxfp4(N, K, gen)
    ins = [
        x.cuda().view(torch.int32).flatten()
        for x in (pa, pb, shuffle_scales(sa), shuffle_scales(sb))
    ]
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    make_mxfp4_gemm(M, N, K).compile()(*ins, c.view(torch.int32).flatten())
    torch.cuda.synchronize()
    ref = (da.cuda() @ db.cuda().T).float()
    assert ((c.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2
