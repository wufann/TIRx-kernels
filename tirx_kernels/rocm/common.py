# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Shared helpers for the ROCm (gfx950) kernels: timing, ISA summaries, schedule spreading."""

import re
import time

import torch


def spread(total, groups):
    """Split ``total`` items into ``groups`` near-equal consecutive chunks."""
    q, r = divmod(total, groups)
    return [q + (1 if g < r else 0) for g in range(groups)]


def loop_summary(asm):
    from collections import Counter

    lines = [l.strip() for l in asm.splitlines()]
    ops = [
        l.split()[0]
        for l in lines
        if l and not l.startswith((".", ";", "//")) and not l.endswith(":")
    ]
    c = Counter()
    for o in ops:
        for k in (
            "v_mfma",
            "ds_read",
            "global_load_lds",
            "s_waitcnt",
            "s_barrier",
            "s_setprio",
            "scratch_",
            "buffer_store",
            "global_store",
        ):
            if o.startswith(k):
                c[k] += 1
    waits = Counter(re.sub(r"\s+", " ", l) for l in lines if l.startswith("s_waitcnt"))
    meta = {
        k: int(m.group(1))
        for k in (
            "vgpr_count",
            "agpr_count",
            "sgpr_count",
            "group_segment_fixed_size",
            "private_segment_fixed_size",
        )
        for m in [re.search(rf"\.{k}:\s+(\d+)", asm)]
        if m
    }
    return dict(c), dict(waits.most_common(8)), meta


def bench(fn, iters=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / iters


_FLUSH = []


def bench_cold(fn, iters=30):
    """Median ms of ``fn`` after reading a 512 MB buffer (evicts L2 and MALL without dirty
    write-backs), timed with events per call: the cold-cache view of one launch."""
    if not _FLUSH:
        _FLUSH.append(torch.zeros(512 * 1024 * 1024 // 8, dtype=torch.int64, device="cuda"))
    fn()
    times = []
    for _ in range(iters):
        torch.sum(_FLUSH[0])
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]
