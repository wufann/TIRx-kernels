# ROCm gfx950 kernels

GEMMs for gfx950 (MI350X / MI355X, CDNA4) written in TIRx with the `T.amdgcn` dialect
(`tvm_tirx.backend.rocm.amdgcn`): MFMA / scaled MFMA, global/buffer -> LDS DMA,
`s_waitcnt`, `s_setprio`, `sched_group_barrier`, and inline asm where LLVM's choice is worse.
They exist as TVMScript (`bf16_gemm.py`, `mxfp4_gemm.py`, with their variant sets) and as
TIRx-lite (`txl_*.py`; see the ROCm section of `tirx_kernels/tirx_lite/README.md`).

They need the `rocm-gfx950` branch of tvm-tirx (https://github.com/wufann/tvm-tirx), which adds
the dialect, the ROCm target fixes, `rocm.llvm_fn_attrs` and the target's `llvm-options`.
They are standalone scripts, not entries of the CUDA kernel registry.

| Module | What | Recommended variant | MI355X (4096^3 .. 8192^3) |
| --- | --- | --- | --- |
| `bf16_gemm.py` | BF16 TN GEMM, bf16 or fp32 out | `w4e_prio_bf16_agpr_bdma_lepi` | 86-95% of hipBLASLt |
| `mxfp4_gemm.py` | OCP MXFP4 (e2m1 + E8M0 per 32) TN GEMM, bf16 out | `w4sa_noprio` | 78-80% of aiter `gemm_a4w4` |
| `txl_bf16_gemm.py` | the BF16 GEMM in TIRx-lite (`txl.rocm` entry, `LdsRing`, explicit `txl.amdgcn` memory instructions); bit-identical to `bf16_gemm.py`'s recommended variant, same speed | | |
| `txl_mxfp4_gemm.py` | the MXFP4 GEMM in TIRx-lite; bit-identical to `w4sa_noprio`, same speed | | |
| `dispatch.py` | shape -> BF16 variant: measured table (`--tune`) + fallback `heuristic` | | |
| `common.py` | timing, loop ISA summary, schedule helpers | | |

Run (inside a ROCm container with torch):

```bash
python -m tirx_kernels.rocm.bf16_gemm --shapes 8192,8192,8192 --variants w4e_prio_bf16_agpr_bdma_lepi --repeat 3
python -m tirx_kernels.rocm.mxfp4_gemm --shapes 8192,8192,8192 --variants w4sa_noprio --repeat 3
python -m tirx_kernels.rocm.dispatch --tune --out artifacts/rocm_dispatch.json
pytest -o addopts="" tests/rocm
```

Each run prints time, TFLOPS, the error against torch, and writes the kernel's ISA to `--out`.
Profiling and ISA-analysis tools (rocprofv3 counters / ATT, hsaco export, hipBLASLt and aiter
baselines) live in TIRx-harness under `tools/rocm/`.

Known limits:

- The 4-wave 128x128-per-wave shapes keep 256 accumulators in AGPRs. That needs
  `amdgpu-agpr-alloc` (set per function) plus `-amdgpu-mfma-vgpr-form=0` (`target_for`);
  otherwise LLVM copies accumulators between VGPRs and AGPRs every iteration.
- LLVM never selects the scaled MFMA in place (dst != srcC), so `mxfp4_gemm` issues it as inline
  asm with the accumulator tied (`T.amdgcn.mfma_scale_acc`).
- The remaining BF16 gap is MFMA issue cadence (~22 cycles per 16x16x32 MFMA vs ~16.6 for
  hipBLASLt): bubbles at the stage boundary and fillers that LLVM's scheduler clusters.
