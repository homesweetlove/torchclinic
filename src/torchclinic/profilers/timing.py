"""Layer-level and end-to-end timing.

Design
------
* End-to-end latency is measured **without hooks**: CUDA events around each
  iteration followed by one ``synchronize`` (CPU: ``perf_counter``).
* Per-layer forward timing uses module pre/post hooks that record a CUDA event
  (GPU timeline) *and* a host ``perf_counter`` stamp (dispatch time).  Events are
  only resolved after a single synchronisation at the end of the iteration, so
  the hooks do not serialise the GPU.  ``sync_each_layer=True`` is provided only
  to quantify the distortion such synchronisation would cause.
* Every module call is a node in a call tree.  ``inclusive`` time is end-start of
  the call, ``exclusive`` time is inclusive minus the inclusive time of direct
  child calls.  Shared modules called several times are aggregated per name.
* Backward timing (approximate) attaches hooks to the autograd nodes that
  produced a leaf module's output and input, so no tensors are wrapped and
  in-place activations keep working.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from torchclinic.core.utils import call_model, hooks_removed_on_exit, is_leaf, named_modules_unique, tensors_in


def _stats(xs: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(xs, dtype=float)
    if a.size == 0:
        return {}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
        "cv": float(a.std(ddof=1) / a.mean()) if a.size > 1 and a.mean() > 0 else 0.0,
    }


class _Stamp:
    """A point in time on both the host clock and (for CUDA) the device stream."""

    __slots__ = ("host", "event")

    def __init__(self, device: torch.device) -> None:
        self.host = time.perf_counter()
        self.event = None
        if device.type == "cuda":
            self.event = torch.cuda.Event(enable_timing=True)
            self.event.record(torch.cuda.current_stream(device))


def _elapsed_ms(a: _Stamp, b: _Stamp) -> tuple[float, float]:
    host = (b.host - a.host) * 1e3
    dev = a.event.elapsed_time(b.event) if a.event is not None and b.event is not None else host
    return dev, host


@dataclass(slots=True)
class _Call:
    name: str
    depth: int
    parent: int | None
    start: _Stamp
    end: _Stamp | None = None
    children: list[int] = field(default_factory=list)


def measure_latency(
    model: nn.Module, inputs: Any, device: torch.device, warmup: int, iterations: int, backward: bool = False, loss_fn: Any = None
) -> dict[str, Any]:
    """Hook-free end-to-end latency (forward, or forward+backward) distribution in ms."""
    times: list[float] = []
    ctx = torch.enable_grad() if backward else torch.inference_mode()

    def step() -> None:
        with ctx:
            out = call_model(model, inputs)
            if backward:
                loss = loss_fn(out) if loss_fn else _default_loss(out)
                loss.backward()

    for _ in range(warmup):
        if backward:
            model.zero_grad(set_to_none=True)
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for _ in range(iterations):
        if backward:
            model.zero_grad(set_to_none=True)
        a = _Stamp(device)
        step()
        b = _Stamp(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(_elapsed_ms(a, b)[0])
    if backward:
        model.zero_grad(set_to_none=True)
    return {"times_ms": times, **_stats(times)}


def _default_loss(out: Any) -> torch.Tensor:
    ts = [t for t in tensors_in(out) if t.is_floating_point() and t.requires_grad]
    if not ts:
        raise RuntimeError("model output has no differentiable floating-point tensor")
    return sum(t.float().pow(2).mean() for t in ts)  # type: ignore[return-value]


class LayerTimer:
    """Collect per-call forward timing (and optionally approximate backward)."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        *,
        leaf_only: bool = False,
        sync_each_layer: bool = False,
        backward: bool = False,
    ) -> None:
        self.model = model
        self.device = device
        self.leaf_only = leaf_only
        self.sync_each_layer = sync_each_layer
        self.backward = backward
        self.modules = [(n, m) for n, m in named_modules_unique(model) if (not leaf_only or is_leaf(m) or n == "(root)")]
        self.names = {m: n for n, m in self.modules}
        self.depth = {n: (0 if n == "(root)" else n.count(".") + 1) for n, _ in self.modules}
        self._calls: list[_Call] = []
        self._stack: list[int] = []
        self._bw: list[tuple[str, _Stamp | None, _Stamp | None]] = []
        self._bw_pending: list[dict[str, Any]] = []
        self.iterations: list[dict[str, dict[str, float]]] = []
        self.bw_iterations: list[dict[str, float]] = []
        self.handles: list[Any] = []
        self._node_handles: list[Any] = []
        self.call_order: list[str] = []

    # -- hooks ---------------------------------------------------------------
    def _pre(self, module: nn.Module, args: Any) -> None:
        if self.sync_each_layer and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        name = self.names[module]
        parent = self._stack[-1] if self._stack else None
        idx = len(self._calls)
        self._calls.append(_Call(name, self.depth[name], parent, _Stamp(self.device)))
        if parent is not None:
            self._calls[parent].children.append(idx)
        self._stack.append(idx)

    def _post(self, module: nn.Module, args: Any, output: Any) -> None:
        if self.sync_each_layer and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if not self._stack:
            return
        idx = self._stack.pop()
        self._calls[idx].end = _Stamp(self.device)
        if self.backward and is_leaf(module) and torch.is_grad_enabled():
            self._attach_backward(self.names[module], args, output)

    def _attach_backward(self, name: str, args: Any, output: Any) -> None:
        out_nodes = [t.grad_fn for t in tensors_in(output) if t.grad_fn is not None]
        if not out_nodes:
            return
        in_nodes = [t.grad_fn for t in tensors_in(args) if isinstance(t, torch.Tensor) and t.grad_fn is not None]
        rec: dict[str, Any] = {"name": name, "start": None, "end": None}
        dev = self.device

        def on_start(*_a: Any) -> None:
            if rec["start"] is None:
                rec["start"] = _Stamp(dev)

        def on_end(*_a: Any) -> None:
            if rec["end"] is None:
                rec["end"] = _Stamp(dev)

        self._node_handles.append(out_nodes[0].register_prehook(on_start))
        if in_nodes:
            self._node_handles.append(in_nodes[0].register_prehook(on_end))
        else:
            self._node_handles.append(out_nodes[0].register_hook(on_end))
        self._bw_pending.append(rec)

    # -- lifecycle -----------------------------------------------------------
    def attach(self) -> None:
        for _, m in self.modules:
            self.handles.append(m.register_forward_pre_hook(self._pre))
            self.handles.append(m.register_forward_hook(self._post))

    def detach(self) -> None:
        for handles in (self.handles, self._node_handles):
            for h in handles:
                h.remove()
            handles.clear()

    def begin_iteration(self) -> None:
        self._calls = []
        self._stack = []
        self._bw_pending = []

    def end_iteration(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        per: dict[str, dict[str, float]] = {}
        durations = [_elapsed_ms(c.start, c.end) if c.end is not None else (0.0, 0.0) for c in self._calls]
        for c, (inc, host) in zip(self._calls, durations):
            if c.end is None:
                continue
            child_inc = 0.0
            child_host = 0.0
            for ci in c.children:
                dev_ms, host_ms = durations[ci]
                child_inc += dev_ms
                child_host += host_ms
            acc = per.setdefault(
                c.name, {"inclusive": 0.0, "exclusive": 0.0, "host_inclusive": 0.0, "host_exclusive": 0.0, "calls": 0}
            )
            acc["inclusive"] += inc
            acc["exclusive"] += max(inc - child_inc, 0.0)
            acc["host_inclusive"] += host
            acc["host_exclusive"] += max(host - child_host, 0.0)
            acc["calls"] += 1
        self.iterations.append(per)
        # union of call orders over all iterations: a module reached only in a later
        # iteration (data-dependent control flow) must not be dropped from the matrix
        seen = set(self.call_order)
        for name in per:  # dicts keep first-call order
            if name not in seen:
                seen.add(name)
                self.call_order.append(name)
        if self._bw_pending:
            bw: dict[str, float] = {}
            for r in self._bw_pending:
                if r["start"] is not None and r["end"] is not None:
                    bw[r["name"]] = bw.get(r["name"], 0.0) + max(_elapsed_ms(r["start"], r["end"])[0], 0.0)
            self.bw_iterations.append(bw)

    def run(self, inputs: Any, warmup: int, iterations: int, loss_fn: Any = None) -> None:
        with hooks_removed_on_exit(self.handles):
            self.attach()
            for i in range(warmup + iterations):
                self.begin_iteration()
                if self.backward:
                    with hooks_removed_on_exit(self._node_handles), torch.enable_grad():
                        out = call_model(self.model, inputs)
                        loss = loss_fn(out) if loss_fn else _default_loss(out)
                        loss.backward()
                        del out, loss
                    self.model.zero_grad(set_to_none=True)
                else:
                    with torch.inference_mode():
                        call_model(self.model, inputs)
                if i < warmup:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    continue
                self.end_iteration()

    # -- results -------------------------------------------------------------
    def matrix(self, key: str = "exclusive") -> tuple[list[str], np.ndarray]:
        """Return (names, array[iterations, layers]) for ``key``."""
        names = [n for n in self.call_order]
        arr = np.array([[it.get(n, {}).get(key, 0.0) for n in names] for it in self.iterations], dtype=float)
        return names, arr

    def summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        names, exc = self.matrix("exclusive")
        _, inc = self.matrix("inclusive")
        _, hexc = self.matrix("host_exclusive")
        root_total = inc[:, names.index("(root)")] if "(root)" in names else inc.sum(axis=1)
        for j, n in enumerate(names):
            counts = [int(it.get(n, {}).get("calls", 0)) for it in self.iterations]
            calls = max(counts, default=0)
            share = exc[:, j] / np.maximum(root_total, 1e-12)
            out[n] = {
                "calls_per_iter": int(calls),
                "min_calls_per_iter": min(counts, default=0),
                "active_iterations": sum(c > 0 for c in counts),
                "depth": self.depth.get(n, 0),
                "exclusive_ms": _stats(exc[:, j]),
                "inclusive_ms": _stats(inc[:, j]),
                "host_exclusive_ms": _stats(hexc[:, j]),
                "share_samples": share.tolist(),
                "share_mean": float(share.mean()) if share.size else 0.0,
            }
        if self.bw_iterations:
            bnames = sorted({k for it in self.bw_iterations for k in it})
            for n in bnames:
                vals = [it.get(n, 0.0) for it in self.bw_iterations]
                out.setdefault(n, {})["backward_ms"] = _stats(vals)
        return out
