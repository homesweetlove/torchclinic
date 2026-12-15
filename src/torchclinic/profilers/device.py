"""Micro-benchmarks that measure the *achievable* compute and memory bandwidth of
the current device.  These are used as the roofline reference in bottleneck
typing.  They are measured, not taken from datasheets, and are cached per
process."""

from __future__ import annotations

import time
from functools import lru_cache

import torch


def _time_fn(fn, device: torch.device, reps: int) -> float:
    for _ in range(3):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize(device)
        return s.elapsed_time(e) / 1e3 / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


@lru_cache(maxsize=8)
def device_peaks(device_str: str, dtype_str: str = "float32") -> dict[str, float]:
    """Return measured ``{"flops": FLOP/s, "bandwidth": B/s, "h2d": B/s, "d2h": B/s, "async": bool}``
    (``async``: kernels run asynchronously to the host, i.e. CUDA)."""
    device = torch.device(device_str)
    dtype = getattr(torch, dtype_str)
    n = 4096 if device.type == "cuda" else 1024
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    t = _time_fn(lambda: torch.mm(a, b), device, reps=20 if device.type == "cuda" else 5)
    flops = 2 * n**3 / t
    m = (64 if device.type == "cuda" else 16) * 1024 * 1024 // 4
    x = torch.empty(m, device=device, dtype=torch.float32)
    y = torch.empty_like(x)
    t = _time_fn(lambda: y.copy_(x), device, reps=50 if device.type == "cuda" else 10)
    bw = 2 * m * 4 / t  # read + write
    out = {
        "flops": float(flops),
        "bandwidth": float(bw),
        "h2d": float("nan"),
        "d2h": float("nan"),
        "async": device.type == "cuda",
    }
    if device.type == "cuda":
        host = torch.empty(m, dtype=torch.float32).pin_memory()
        dev = torch.empty(m, dtype=torch.float32, device=device)
        out["h2d"] = float(m * 4 / _time_fn(lambda: dev.copy_(host, non_blocking=True), device, reps=20))
        out["d2h"] = float(m * 4 / _time_fn(lambda: host.copy_(dev, non_blocking=True), device, reps=20))
    return out
