"""What-if trials on **deep copies** of the model.  The original model and its
weights are never touched.  Each trial returns measured latency (median of
repeated hook-free runs) and, where relevant, numerical deviation of outputs."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from torchclinic.core.utils import call_model, safe_deepcopy, tensors_in
from torchclinic.profilers.timing import measure_latency


def _rel_err(a: Any, b: Any) -> float | None:
    left, right = list(tensors_in(a)), list(tensors_in(b))
    if len(left) != len(right):
        return None
    ta, tb = [], []
    for x, y in zip(left, right):
        if x.shape != y.shape or x.is_floating_point() != y.is_floating_point():
            return None
        if x.is_floating_point():
            ta.append(x)
            tb.append(y)
        elif x.dtype != y.dtype or not torch.equal(x, y):
            return None
    if not ta:
        return None
    num = sum(float((x.float() - y.float()).norm()) ** 2 for x, y in zip(ta, tb)) ** 0.5
    den = sum(float(x.float().norm()) ** 2 for x in ta) ** 0.5
    if not math.isfinite(num) or not math.isfinite(den):
        return None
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
    if not math.isfinite(base["p50"]) or base["p50"] <= 0:
        raise RuntimeError("Cannot compare trials with an invalid baseline latency")
    # Keep the historical key even for models with mixed or non-FP32 weights.
    res["baseline_fp32"] = {
        "p50_ms": base["p50"],
        "mean_ms": base["mean"],
        "kind": "measured",
        "parameter_dtypes": sorted({str(p.dtype) for p in clone.parameters()}),
    }

    def compare(key: str, candidate: nn.Module, sample: Any) -> None:
        try:
            with torch.inference_mode():
                out = call_model(candidate, sample)
                error = _rel_err(ref, out)
                del out
            latency = measure_latency(candidate, sample, device, warmup, iterations)["p50"]
            if not math.isfinite(latency) or latency <= 0:
                raise ValueError("Trial latency below timer resolution")
            res[key] = {"p50_ms": latency, "speedup": base["p50"] / latency, "output_rel_err": error, "kind": "measured"}
        except (torch.cuda.OutOfMemoryError, MemoryError):
            raise
        except Exception as exc:
            res[key] = {"error": str(exc)[:200]}

    dtypes = []
    if device.type == "cuda":
        dtypes = [("bf16", torch.bfloat16)] if torch.cuda.is_bf16_supported() else []
        dtypes.append(("fp16", torch.float16))
    else:
        dtypes = [("bf16", torch.bfloat16)]
    for label, dt in dtypes:
        compare(f"amp_{label}", _Autocast(clone, device.type, dt), inputs)
    has_conv = any(isinstance(m, nn.Conv2d) for m in clone.modules())
    if has_conv and device.type == "cuda" and isinstance(inputs, torch.Tensor) and inputs.dim() == 4:
        try:
            cl = safe_deepcopy(clone).to(memory_format=torch.channels_last)
            xi = inputs.contiguous(memory_format=torch.channels_last)
            compare("channels_last", cl, xi)
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            compare("channels_last_amp", _Autocast(cl, "cuda", dtype), xi)
            del cl, xi
        except (torch.cuda.OutOfMemoryError, MemoryError):
            raise
        except Exception as exc:
            res["channels_last"] = {"error": str(exc)[:200]}
    ref = None
    if make_inputs is not None and batch:
        try:
            x2 = make_inputs(batch * 2)
            first = next(tensors_in(x2), None)
            if first is None or not first.ndim or first.shape[0] != batch * 2:
                raise ValueError("Cannot verify the doubled batch dimension")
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
        except (torch.cuda.OutOfMemoryError, MemoryError):
            raise
        except Exception as exc:
            res["batch_x2"] = {"error": str(exc)[:200]}
    del clone
    return res
