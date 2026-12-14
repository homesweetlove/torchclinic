"""What-if trials on **deep copies** of the model.  The original model and its
weights are never touched.  Each trial returns measured latency (median of
repeated hook-free runs) and, where relevant, numerical deviation of outputs."""

from __future__ import annotations

import contextlib
from typing import Any

import torch
from torch import nn

from torchclinic.core.utils import call_model, move_to, safe_deepcopy, tensors_in
from torchclinic.profilers.timing import measure_latency


def _rel_err(a: Any, b: Any) -> float | None:
    ta = [t for t in tensors_in(a) if t.is_floating_point()]
    tb = [t for t in tensors_in(b) if t.is_floating_point()]
    if not ta or len(ta) != len(tb):
        return None
    num = sum(float((x.float() - y.float()).norm()) ** 2 for x, y in zip(ta, tb)) ** 0.5
    den = sum(float(x.float().norm()) ** 2 for x in ta) ** 0.5
    return num / max(den, 1e-30)


class _Autocast(nn.Module):
    def __init__(self, m: nn.Module, device_type: str, dtype: torch.dtype) -> None:
        super().__init__()
        self.m, self.device_type, self.dtype = m, device_type, dtype

    def forward(self, *a: Any, **k: Any) -> Any:
        with torch.autocast(self.device_type, dtype=self.dtype):
            return self.m(*a, **k)


def run_trials(
    model: nn.Module,
    inputs: Any,
    device: torch.device,
    iterations: int = 30,
    warmup: int = 5,
    make_inputs: Any = None,
    batch: int | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    clone = safe_deepcopy(model).eval()
    with torch.inference_mode():
        ref = call_model(clone, inputs)
    base = measure_latency(clone, inputs, device, warmup, iterations)
    res["baseline_fp32"] = {"p50_ms": base["p50"], "mean_ms": base["mean"], "kind": "measured"}
    dtypes = []
    if device.type == "cuda":
        dtypes = [("bf16", torch.bfloat16)] if torch.cuda.is_bf16_supported() else []
        dtypes.append(("fp16", torch.float16))
    else:
        dtypes = [("bf16", torch.bfloat16)]
    for label, dt in dtypes:
        try:
            m = _Autocast(clone, device.type, dt)
            with torch.inference_mode():
                out = call_model(m, inputs)
            lat = measure_latency(m, inputs, device, warmup, iterations)
            res[f"amp_{label}"] = {
                "p50_ms": lat["p50"],
                "speedup": base["p50"] / lat["p50"],
                "output_rel_err": _rel_err(ref, out),
                "kind": "measured",
            }
        except Exception as exc:
            res[f"amp_{label}"] = {"error": str(exc)[:200]}
    has_conv = any(isinstance(m, nn.Conv2d) for m in clone.modules())
    x0 = next(iter(tensors_in(inputs)), None)
    if has_conv and device.type == "cuda" and x0 is not None and x0.dim() == 4:
        with contextlib.suppress(Exception):
            cl = safe_deepcopy(clone).to(memory_format=torch.channels_last)
            xi = move_to(inputs, device)
            xi = xi.contiguous(memory_format=torch.channels_last) if isinstance(xi, torch.Tensor) else xi
            lat = measure_latency(cl, xi, device, warmup, iterations)
            res["channels_last"] = {"p50_ms": lat["p50"], "speedup": base["p50"] / lat["p50"], "kind": "measured"}
            m = _Autocast(cl, "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            lat = measure_latency(m, xi, device, warmup, iterations)
            res["channels_last_amp"] = {"p50_ms": lat["p50"], "speedup": base["p50"] / lat["p50"], "kind": "measured"}
    if make_inputs is not None and batch:
        try:
            x2 = make_inputs(batch * 2)
            lat2 = measure_latency(clone, x2, device, warmup, iterations)
            tp1 = batch / (base["p50"] / 1e3)
            tp2 = 2 * batch / (lat2["p50"] / 1e3)
            res["batch_x2"] = {
                "batch": batch * 2,
                "throughput_gain": tp2 / tp1,
                "p50_ms": lat2["p50"],
                "throughput_base": tp1,
                "throughput_x2": tp2,
                "kind": "measured",
            }
        except Exception as exc:
            res["batch_x2"] = {"error": str(exc)[:200]}
    del clone
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res
