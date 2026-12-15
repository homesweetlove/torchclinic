"""Environment / hardware description, including unified-memory detection."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from typing import Any

import torch


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def device_info(device: torch.device | str | None = None) -> dict[str, Any]:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    info: dict[str, Any] = {"type": device.type}
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        p = torch.cuda.get_device_properties(idx)
        integrated = bool(getattr(p, "is_integrated", 0))
        info.update(
            name=p.name,
            index=idx,
            capability=f"{p.major}.{p.minor}",
            multiprocessors=p.multi_processor_count,
            total_memory=int(p.total_memory),
            integrated=integrated,
            memory_model=("unified (CPU and GPU share one physical pool)" if integrated else "dedicated device memory"),
        )
        try:
            free, total = torch.cuda.mem_get_info(idx)
            info["mem_free_at_start"] = int(free)
            info["mem_total_reported"] = int(total)
        except Exception:
            pass
    else:
        info.update(name=platform.processor() or platform.machine(), integrated=None, memory_model="host memory")
    return info


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import psutil

        info["system_memory_total"] = psutil.virtual_memory().total
    except Exception:
        info["system_memory_total"] = None
    if torch.cuda.is_available():
        info["gpus"] = [device_info(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        drv = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        info["driver"] = drv.splitlines()[0] if drv else None
    try:
        from torchclinic import __version__

        info["torchclinic"] = __version__
    except Exception:
        pass
    return info
