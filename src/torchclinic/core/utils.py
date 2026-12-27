"""Small helpers shared across modules: input handling, devices, model state."""

from __future__ import annotations

import contextlib
import copy
import math
import random
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

InputType = Any  # Tensor | tuple | list | dict


def tensors_in(obj: Any) -> Iterator[torch.Tensor]:
    """Yield every tensor found in a nested structure (tuple/list/dict/dataclass-like)."""
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, Mapping):
        for v in obj.values():
            yield from tensors_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from tensors_in(v)
    elif hasattr(obj, "__dict__") and not isinstance(obj, nn.Module):
        for v in vars(obj).values():
            if isinstance(v, (torch.Tensor, list, tuple, dict)):
                yield from tensors_in(v)


def first_tensor(obj: Any) -> torch.Tensor | None:
    for t in tensors_in(obj):
        return t
    return None


def move_to(obj: Any, device: torch.device | str) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, Mapping):
        return type(obj)({k: move_to(v, device) for k, v in obj.items()})  # type: ignore[call-arg]
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*[move_to(v, device) for v in obj])
    if isinstance(obj, (list, tuple)):
        return type(obj)(move_to(v, device) for v in obj)
    return obj


def call_model(model: nn.Module, inputs: InputType) -> Any:
    """Call ``model`` with ``inputs`` following a simple convention.

    * Tensor -> ``model(x)``
    * tuple/list -> ``model(*inputs)``
    * dict -> ``model(**inputs)``
    """
    if isinstance(inputs, torch.Tensor):
        return model(inputs)
    if isinstance(inputs, Mapping):
        return model(**inputs)
    if isinstance(inputs, (tuple, list)):
        return model(*inputs)
    raise TypeError(
        "sample input must be a Tensor, a tuple/list of positional arguments or a dict of "
        f"keyword arguments, got {type(inputs).__name__}"
    )


def batch_size_of(inputs: InputType) -> int:
    t = first_tensor(inputs)
    if t is None or t.dim() == 0:
        return 1
    return int(t.shape[0])


def model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def tensor_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def nbytes_of(obj: Any) -> int:
    return sum(tensor_bytes(t) for t in tensors_in(obj))


def shape_of(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return [list(obj.shape), str(obj.dtype).replace("torch.", "")]
    if isinstance(obj, Mapping):
        return {str(k): shape_of(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [shape_of(v) for v in obj]
    return type(obj).__name__


class ModelStateGuard:
    """Snapshot model mode flags, ``requires_grad`` flags, existing ``.grad``
    tensors and **buffers**; restore them on exit.

    Buffers are restored both when they are mutated in place (e.g. a counter or a
    cache updated in ``forward`` even in eval mode) and when the module replaces
    the buffer object.  Weights are not copied (analysis never steps an
    optimizer on the original model); tests check them by checksum."""

    def __init__(self, model: nn.Module, *, inference_only: bool = False, device: torch.device | None = None) -> None:
        self.model = model
        self.device = device or model_device(model)
        self.inference_only = inference_only

    def __enter__(self) -> ModelStateGuard:
        self.python_rng = random.getstate()
        self.numpy_rng = np.random.get_state()
        self.cpu_rng = torch.get_rng_state()
        self.cuda_rng = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        self.modes = {m: m.training for m in self.model.modules()}
        self.req = {p: p.requires_grad for p in self.model.parameters()}
        self.grads = {p: p.grad for p in self.model.parameters()}
        self.buffers: list[tuple[nn.Module, str, torch.Tensor | None, torch.Tensor | None]] = []
        for m in self.model.modules():
            for name, b in m._buffers.items():
                self.buffers.append((m, name, b, None if b is None else b.detach().clone()))
        if not self.inference_only:
            for p in self.grads:
                p.grad = None  # backward must never accumulate into the caller's tensors
        return self

    def __exit__(self, *exc: Any) -> None:
        random.setstate(self.python_rng)
        np.random.set_state(self.numpy_rng)
        torch.set_rng_state(self.cpu_rng)
        if self.cuda_rng is not None:
            torch.cuda.set_rng_state(self.cuda_rng, self.device)
        for m, mode in self.modes.items():
            m.training = mode
        for p, r in self.req.items():
            p.requires_grad_(r)
        for p, g in self.grads.items():
            p.grad = g
        with torch.no_grad():
            for m, name, obj, saved in self.buffers:
                if m._buffers.get(name) is not obj:
                    m._buffers[name] = obj
                if obj is not None and saved is not None and not torch.equal(obj, saved):
                    obj.copy_(saved)


@contextlib.contextmanager
def hooks_removed_on_exit(handles: list[Any]) -> Iterator[list[Any]]:
    try:
        yield handles
    finally:
        for h in handles:
            with contextlib.suppress(Exception):
                h.remove()
        handles.clear()


def safe_deepcopy(model: nn.Module) -> nn.Module:
    """Deep-copy a model for what-if trials. Never mutates the original."""
    return copy.deepcopy(model)


def named_modules_unique(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """``named_modules`` without duplicates (shared modules reported once under the
    first name); root module is named ``"(root)"``."""
    out = []
    for name, m in model.named_modules(remove_duplicate=True):
        out.append((name or "(root)", m))
    return out


def is_leaf(m: nn.Module) -> bool:
    return len(list(m.children())) == 0


def fmt_bytes(n: float | None) -> str:
    if n is None:
        return "N/A"
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} TiB"


def fmt_num(n: float | None) -> str:
    if n is None:
        return "N/A"
    n = float(n)
    if not math.isfinite(n):
        return "N/A"
    for unit, div in (("T", 1e12), ("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.2f}{unit}"
    return f"{n:.0f}" if n == int(n) else f"{n:.3g}"


def as_list(x: Any) -> Sequence[Any]:
    return x if isinstance(x, (list, tuple)) else [x]
