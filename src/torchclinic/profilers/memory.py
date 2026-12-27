"""Memory analysis.

Every reported quantity carries a ``kind``:

* ``measured``  – read from the CUDA caching allocator or computed exactly from
  tensor sizes that exist in memory (parameters, gradients, optimiser state).
* ``estimated`` – derived from a model (e.g. Adam state size before any step,
  linear extrapolation over batch sizes).
* ``unavailable`` – cannot be measured on this device (e.g. allocator peaks on CPU).

On devices whose ``is_integrated`` flag is set (e.g. DGX Spark GB10) CPU and GPU
share one physical memory pool: CUDA allocator numbers and process RSS must
**not** be added together; we report them side by side with that warning.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from torch import nn

from torchclinic.core.utils import (
    backward_capable,
    call_model,
    hooks_removed_on_exit,
    named_modules_unique,
    tensor_bytes,
    tensors_in,
)


def _q(value: float | None, kind: str, note: str = "") -> dict[str, Any]:
    return {"value": value, "kind": kind if value is not None else "unavailable", "note": note}


def _unique_bytes(tensors: Iterable[torch.Tensor]) -> int:
    seen: set[tuple[torch.device, int]] = set()
    total = 0
    for t in tensors:
        try:
            storage = t.untyped_storage()
            k = (t.device, storage.data_ptr())
            size = storage.nbytes()
        except (RuntimeError, NotImplementedError):
            k = (t.device, id(t))
            size = tensor_bytes(t)
        if k in seen:
            continue
        seen.add(k)
        total += size
    return total


def _rss() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def static_memory(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    existing_grads: Iterable[torch.Tensor | None] | None = None,
) -> dict[str, Any]:
    params = list(model.parameters())
    trainable = [p for p in params if p.requires_grad]
    gradients = existing_grads if existing_grads is not None else (p.grad for p in params)
    grads = [g for g in gradients if g is not None]
    out: dict[str, Any] = {
        "parameters": _q(_unique_bytes(params), "measured"),
        "trainable_parameters": _q(_unique_bytes(trainable), "measured"),
        "buffers": _q(_unique_bytes(list(model.buffers())), "measured"),
        "gradients_existing": _q(_unique_bytes(grads), "measured", "gradients currently held by the model"),
        "gradients_expected": _q(_unique_bytes(trainable), "estimated", "one gradient per trainable parameter"),
    }
    if optimizer is not None:
        st = [t for s in optimizer.state.values() for t in tensors_in(s) if t.dim() > 0]
        if st:
            out["optimizer_state"] = _q(_unique_bytes(st), "measured")
        else:
            name = type(optimizer).__name__.lower()
            mult = (
                2
                if "adam" in name
                else (1 if "momentum" in str(optimizer.defaults) and optimizer.defaults.get("momentum") else 0)
            )
            out["optimizer_state"] = _q(
                mult * out["trainable_parameters"]["value"],
                "estimated",
                f"{type(optimizer).__name__} has no state yet; assumed {mult}x trainable bytes",
            )
    else:
        out["optimizer_state_adam_estimate"] = _q(
            2 * out["trainable_parameters"]["value"],
            "estimated",
            "if trained with Adam/AdamW (two moments at parameter precision)",
        )
    return out


def _detached_tensor_attrs(model: nn.Module) -> dict[tuple[str, str], int]:
    res = {}
    for name, m in named_modules_unique(model):
        params = set(id(p) for p in m.parameters(recurse=False)) | set(id(b) for b in m.buffers(recurse=False))
        for k, v in vars(m).items():
            if k.startswith("_"):
                continue
            if isinstance(v, torch.Tensor) and id(v) not in params:
                res[(name, k)] = tensor_bytes(v)
    return res


def dynamic_memory(
    model: nn.Module, inputs: Any, device: torch.device, *, train_step: bool = True, loss_fn: Any = None, repeats: int = 5
) -> dict[str, Any]:
    """Peak / reserved memory for inference and forward+backward, leak check and
    retained-tensor check.  The model's gradients are restored by the caller."""
    cuda = device.type == "cuda"
    res: dict[str, Any] = {}
    if cuda and (type(repeats) is not int or repeats < 1):
        raise ValueError("repeats must be a positive integer")
    before_attrs = _detached_tensor_attrs(model)
    rss0 = _rss()
    if cuda:
        torch.cuda.synchronize(device)
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            out = call_model(model, inputs)
        torch.cuda.synchronize(device)
        res["inference_peak_allocated"] = _q(
            torch.cuda.max_memory_allocated(device), "measured", "process-wide: includes every live tensor of the process"
        )
        res["inference_activation_peak"] = _q(
            torch.cuda.max_memory_allocated(device) - base,
            "measured",
            "peak minus allocated-before-forward (activations + workspace + output)",
        )
        res["output_bytes"] = _q(sum(tensor_bytes(t) for t in tensors_in(out)), "measured")
        del out
        res["reserved"] = _q(torch.cuda.memory_reserved(device), "measured", "CUDA caching allocator reserve")
        # leak check: allocated memory after repeated inference
        allocs = []
        with torch.inference_mode():
            for _ in range(repeats):
                o = call_model(model, inputs)
                del o
                torch.cuda.synchronize(device)
                allocs.append(torch.cuda.memory_allocated(device))
        res["inference_alloc_series"] = allocs
        res["inference_alloc_growth"] = _q(
            allocs[-1] - allocs[0] if len(allocs) >= 2 else None,
            "measured",
            "Growth requires two or more inference calls (0 expected)",
        )
        if train_step and any(p.requires_grad for p in model.parameters()):
            from torchclinic.profilers.timing import _default_loss

            torch.cuda.synchronize(device)
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            trace: list[tuple[str, int]] = []
            handles: list[Any] = []
            with hooks_removed_on_exit(handles), backward_capable(model):
                for name, m in named_modules_unique(model):
                    if name == "(root)" or len(list(m.children())) == 0:
                        handles.append(
                            m.register_forward_hook(
                                lambda mod, a, o, _n=name: trace.append((f"fwd:{_n}", torch.cuda.memory_allocated(device)))
                            )
                        )
                with torch.enable_grad():
                    out = call_model(model, inputs)
                    after_fwd = torch.cuda.memory_allocated(device)
                    loss = loss_fn(out) if loss_fn else _default_loss(out)
                    loss.backward()
            torch.cuda.synchronize(device)
            trace.append(("after_backward", torch.cuda.memory_allocated(device)))
            res["train_peak_allocated"] = _q(
                torch.cuda.max_memory_allocated(device),
                "measured",
                "process-wide peak, forward+backward, no optimizer step",
            )
            res["train_peak_above_base"] = _q(
                torch.cuda.max_memory_allocated(device) - base,
                "measured",
                "train peak minus allocated-before-forward (activations, gradients, workspace)",
            )
            res["train_activation_retained"] = _q(
                after_fwd - base, "measured", "allocated growth during forward with autograd (saved activations + output)"
            )
            res["train_trace"] = [(k, int(v - base)) for k, v in trace]
            del out, loss
            res["reserved_after_train"] = _q(torch.cuda.memory_reserved(device), "measured")
    else:
        res["inference_peak_allocated"] = _q(None, "unavailable", "CPU: no allocator statistics")
        with torch.inference_mode():
            out = call_model(model, inputs)
        res["output_bytes"] = _q(sum(tensor_bytes(t) for t in tensors_in(out)), "measured")
        del out
    rss1 = _rss()
    res["process_rss"] = _q(rss1, "measured", "whole-process resident set (host view)")
    res["process_rss_delta"] = _q((rss1 - rss0) if rss0 and rss1 else None, "measured", "coarse; includes allocator caching")
    after_attrs = _detached_tensor_attrs(model)
    retained = {f"{k[0]}.{k[1]}": v for k, v in after_attrs.items() if k not in before_attrs}
    res["retained_tensor_attributes"] = retained
    return res


def batch_scaling(
    model: nn.Module, make_inputs: Any, batch_sizes: list[int], device: torch.device, train: bool = False, loss_fn: Any = None
) -> dict[str, Any]:
    """Measure peak allocated memory for several batch sizes and fit
    ``peak = a + b * batch`` (least squares).  CUDA only."""
    if device.type != "cuda":
        return {"available": False, "note": "batch scaling needs CUDA allocator statistics"}
    from torchclinic.profilers.timing import _default_loss

    rows: list[dict[str, Any]] = []
    for bs in batch_sizes:
        try:
            torch.cuda.synchronize(device)
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            x = make_inputs(bs)  # include allocating the resized inputs in the peak
            if train:
                with torch.enable_grad():
                    out = call_model(model, x)
                    (loss_fn(out) if loss_fn else _default_loss(out)).backward()
                model.zero_grad(set_to_none=True)
            else:
                with torch.inference_mode():
                    out = call_model(model, x)
            torch.cuda.synchronize(device)
            rows.append({"batch": bs, "peak_bytes": int(torch.cuda.max_memory_allocated(device) - base), "ok": True})
            del out, x
        except torch.cuda.OutOfMemoryError:
            rows.append({"batch": bs, "peak_bytes": None, "ok": False})
            break
    ok = [r for r in rows if r["ok"]]
    fit = None
    if len({r["batch"] for r in ok}) >= 2:
        b, a = np.polyfit([r["batch"] for r in ok], [r["peak_bytes"] for r in ok], 1)
        free, _ = torch.cuda.mem_get_info(device)
        # A flat series can have a tiny positive fitted slope from roundoff.
        increasing = b > 0 and len({r["peak_bytes"] for r in ok}) > 1
        estimate = max(0, int((free * 0.9 - a) / b)) if increasing and len(ok) == len(rows) else None
        fit = {
            "intercept_bytes": float(a),
            "bytes_per_sample": float(b),
            "est_max_batch_in_free_memory": estimate,
            "kind": "estimated",
            "note": "Includes resized inputs. No extrapolation after OOM or flat growth. Fragmentation not modelled.",
        }
    return {"available": True, "rows": rows, "fit": fit, "mode": "train" if train else "inference"}


def memory_model_note(device_info: dict[str, Any]) -> str:
    if device_info.get("integrated"):
        return (
            "Unified memory: CUDA allocations and host allocations come from the same physical pool. "
            "Process RSS and CUDA allocator figures overlap and must not be summed."
        )
    if device_info.get("type") == "cuda":
        return "Dedicated GPU memory: CUDA allocator figures refer to device memory, RSS to host memory."
    return "CPU execution: only host-side figures are available."


@contextlib.contextmanager
def no_op() -> Any:
    yield
