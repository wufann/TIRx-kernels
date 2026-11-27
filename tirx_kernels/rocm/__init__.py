# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Standalone gfx950 (MI350X / MI355X) kernels written with the ``T.amdgcn`` dialect.

These modules are not registered in the CUDA kernel registry (no ``KERNEL_META``); each one is
runnable as ``python -m tirx_kernels.rocm.<module>``. See README.md in this directory.
"""
