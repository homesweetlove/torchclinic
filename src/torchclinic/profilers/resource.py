"""Background system / GPU resource sampler (NVML + psutil).

System-wide values (GPU utilisation, power, temperature, system memory) are
kept separate from values attributable to this process (process CPU %, RSS,
PyTorch allocator).  Metrics NVML does not support on a device are recorded as
``None`` (written as ``N/A``).
"""

from __future__ import annotations

import csv
import os
import threading
import time
from typing import Any

import torch

FIELDS = [
    "t",
    "gpu_util_pct",
    "gpu_mem_util_pct",
    "gpu_power_w",
    "gpu_temp_c",
    "gpu_mem_used_nvml",
    "sys_cpu_pct",
    "sys_mem_used",
    "proc_cpu_pct",
    "proc_rss",
    "torch_alloc",
    "torch_reserved",
    "torch_max_alloc",
    "other_gpu_procs",
]


class ResourceMonitor:
    def __init__(self, interval: float = 0.5, device_index: int = 0, csv_path: str | None = None) -> None:
        self.interval = interval
        self.idx = device_index
        self.csv_path = csv_path
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml = None
        self._handle = None
        self.t0 = time.time()
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except Exception:
            self._nvml = None
        try:
            import psutil

            self._psutil = psutil
            self._proc = psutil.Process()
            self._proc.cpu_percent(None)
            psutil.cpu_percent(None)
        except Exception:
            self._psutil = None

    def _nv(self, fn: str, *a: Any) -> Any:
        if self._nvml is None:
            return None
        try:
            return getattr(self._nvml, fn)(self._handle, *a)
        except Exception:
            return None

    def sample(self) -> dict[str, Any]:
        s: dict[str, Any] = dict.fromkeys(FIELDS)
        s["t"] = round(time.time() - self.t0, 3)
        u = self._nv("nvmlDeviceGetUtilizationRates")
        if u is not None:
            s["gpu_util_pct"], s["gpu_mem_util_pct"] = u.gpu, u.memory
        p = self._nv("nvmlDeviceGetPowerUsage")
        s["gpu_power_w"] = p / 1000 if p is not None else None
        if self._nvml is not None:
            s["gpu_temp_c"] = self._nv("nvmlDeviceGetTemperature", 0)
        mi = self._nv("nvmlDeviceGetMemoryInfo")
        s["gpu_mem_used_nvml"] = getattr(mi, "used", None)
        procs = self._nv("nvmlDeviceGetComputeRunningProcesses")
        if procs is not None:
            s["other_gpu_procs"] = sum(1 for pr in procs if pr.pid != os.getpid())
        if self._psutil is not None:
            s["sys_cpu_pct"] = self._psutil.cpu_percent(None)
            s["sys_mem_used"] = self._psutil.virtual_memory().used
            s["proc_cpu_pct"] = self._proc.cpu_percent(None)
            s["proc_rss"] = self._proc.memory_info().rss
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            s["torch_alloc"] = torch.cuda.memory_allocated(self.idx)
            s["torch_reserved"] = torch.cuda.memory_reserved(self.idx)
            s["torch_max_alloc"] = torch.cuda.max_memory_allocated(self.idx)
        return s

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self.sample())
            self._stop.wait(self.interval)

    def start(self) -> ResourceMonitor:
        self._stop.clear()  # a monitor can be started again after stop()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="torchclinic-resmon")
        self._thread.start()
        return self

    def stop(self) -> list[dict[str, Any]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self.csv_path:
            self.write_csv(self.csv_path)
        return self.samples

    def write_csv(self, path: str) -> None:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for s in self.samples:
                w.writerow({k: ("N/A" if s.get(k) is None else s[k]) for k in FIELDS})

    def __enter__(self) -> ResourceMonitor:
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    @staticmethod
    def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in FIELDS[1:]:
            vals = [s[k] for s in samples if s.get(k) is not None]
            out[k] = {"mean": (sum(vals) / len(vals)) if vals else None, "max": max(vals) if vals else None}
        return out
