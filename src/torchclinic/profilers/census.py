"""Operator census: dispatch-level accounting of FLOPs, memory traffic, copies,
cross-device transfers and saved activations, attributed to modules.

FLOP convention
---------------
* Matrix multiplication / convolution / attention FLOPs come from PyTorch's own
  ``torch.utils.flop_counter`` registry: one multiply-add = **2 FLOPs**
  (``MACs = FLOPs / 2`` for these ops).
* Point-wise ops (``torch.Tag.pointwise``) are counted as 1 FLOP per output
  element and reported separately (``flops_pointwise``).
* All other ops with floating-point output are recorded as *uncounted* and
  listed in ``unsupported_ops`` (their FLOPs are not estimated).

Memory traffic
--------------
``bytes_read`` / ``bytes_written`` are the sizes of tensor operands / results of
each op (views and aliasing outputs excluded).  This is a lower-bound style
*estimate* of DRAM traffic: it ignores caching and kernel fusion.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch import nn
from torch.utils import flop_counter as _fc
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from torchclinic.core.utils import call_model, hooks_removed_on_exit, named_modules_unique, tensor_bytes

_aten = torch.ops.aten
_COPY_OPS = {
    _aten._to_copy.default,
    _aten.copy_.default,
    _aten.clone.default,
    _aten._copy_from.default,
    _aten._copy_from_and_resize.default,
}
_IGNORE = {
    _aten.detach.default,
    _aten.view.default,
    _aten._unsafe_view.default,
    _aten.t.default,
    _aten.transpose.int,
    _aten.permute.default,
    _aten.expand.default,
    _aten.alias.default,
    _aten.slice.Tensor,
    _aten.select.int,
    _aten.unsqueeze.default,
    _aten.squeeze.dim,
    _aten.as_strided.default,
    _aten.reshape.default,
}

_FIELDS = (
    "flops",
    "flops_pointwise",
    "bytes_read",
    "bytes_written",
    "ops",
    "copy_ops",
    "copy_bytes",
    "xfer_ops",
    "xfer_bytes",
    "saved_bytes",
)


def _storage_key(t: torch.Tensor) -> tuple[str, int]:
    try:
        return (str(t.device), t.untyped_storage().data_ptr())
    except Exception:
        return (str(t.device), id(t))


class _Mode(TorchDispatchMode):
    def __init__(self, census: OpCensus) -> None:
        super().__init__()
        self.c = census

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[override]
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        try:
            self.c._record(func, args, kwargs, out)
        except Exception as exc:  # accounting must never break the model
            self.c.errors.append(f"{func}: {exc}")
        return out


class OpCensus:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.modules = named_modules_unique(model)
        self.names = {m: n for n, m in self.modules}
        self.stack: list[str] = []
        self.excl: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(_FIELDS, 0.0))
        self.unsupported: dict[str, int] = defaultdict(int)
        self.op_hist: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.errors: list[str] = []
        self.param_keys = {_storage_key(p) for p in model.parameters()} | {_storage_key(b) for b in model.buffers()}
        self.handles: list[Any] = []

    # module stack --------------------------------------------------------------
    def _pre(self, m: nn.Module, args: Any) -> None:
        self.stack.append(self.names[m])

    def _post(self, m: nn.Module, args: Any, out: Any) -> None:
        if self.stack:
            self.stack.pop()

    def _cur(self) -> str:
        return self.stack[-1] if self.stack else "(outside)"

    def _record(self, func: Any, args: Any, kwargs: Any, out: Any) -> None:
        if func in _IGNORE:
            return
        name = self._cur()
        d = self.excl[name]
        packet = func._overloadpacket
        ins = [a for a in tree_flatten((args, kwargs))[0] if isinstance(a, torch.Tensor)]
        outs = [o for o in tree_flatten(out)[0] if isinstance(o, torch.Tensor)]
        in_keys = {_storage_key(t) for t in ins}
        inplace = torch.Tag.inplace in getattr(func, "tags", ())
        new_outs = outs if inplace else [o for o in outs if _storage_key(o) not in in_keys]
        d["ops"] += 1
        self.op_hist[name][str(packet)] += 1
        seen: set[tuple[str, int]] = set()
        for t in ins:
            k = _storage_key(t)
            if k not in seen:
                seen.add(k)
                d["bytes_read"] += tensor_bytes(t)
        d["bytes_written"] += sum(tensor_bytes(o) for o in new_outs)
        if func in _COPY_OPS:
            src = (
                args[1]
                if func in (_aten.copy_.default, _aten._copy_from.default) and len(args) > 1
                else (args[0] if args else None)
            )
            dst = args[0] if func is _aten.copy_.default else (outs[0] if outs else None)
            nbytes = tensor_bytes(dst) if isinstance(dst, torch.Tensor) else 0
            if isinstance(src, torch.Tensor) and isinstance(dst, torch.Tensor) and src.device != dst.device:
                d["xfer_ops"] += 1
                d["xfer_bytes"] += nbytes
            elif isinstance(src, torch.Tensor) and isinstance(dst, torch.Tensor):
                # same-device materialising copy (clone / contiguous / dtype cast / copy_)
                d["copy_ops"] += 1
                d["copy_bytes"] += nbytes
            return
        if packet in _fc.flop_registry:
            d["flops"] += float(_fc.flop_registry[packet](*args, **kwargs, out_val=out))
        elif torch.Tag.pointwise in getattr(func, "tags", ()):
            d["flops_pointwise"] += float(sum(o.numel() for o in new_outs))
        elif any(o.is_floating_point() for o in new_outs):
            self.unsupported[str(packet)] += 1

    def _pack(self, t: torch.Tensor) -> None:
        # Forward-only accounting pass: nothing is unpacked.  Returning ``t`` itself
        # would create an autograd-node <-> output-tensor cycle that Python's gc cannot
        # collect (it leaked the whole model).  A detached alias keeps the storage alive
        # for the duration of the pass, as real training would, so storage keys are
        # not reused and double counted / missed.
        k = _storage_key(t)
        if k not in self.param_keys and k not in self._saved_seen:
            self._saved_seen.add(k)
            self.excl[self._cur()]["saved_bytes"] += tensor_bytes(t)
        self._keep.append(t.detach())
        return None

    @staticmethod
    def _unpack(_: None) -> torch.Tensor:
        raise RuntimeError("OpCensus saved-activation pass is forward-only; backward is not supported")

    def run(self, inputs: Any, *, saved_activations: bool = True) -> None:
        self._saved_seen: set[tuple[str, int]] = set()
        with hooks_removed_on_exit(self.handles):
            for _, m in self.modules:
                self.handles.append(m.register_forward_pre_hook(self._pre))
                self.handles.append(m.register_forward_hook(self._post))
            with _Mode(self), torch.no_grad():
                call_model(self.model, inputs)
            if saved_activations and any(p.requires_grad for p in self.model.parameters()):
                self.stack.clear()
                self._keep: list[torch.Tensor] = []
                try:
                    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack):
                        out = call_model(self.model, inputs)
                    del out
                finally:
                    self._keep = []
        self.stack.clear()

    def summary(self) -> dict[str, Any]:
        """Exclusive and inclusive (subtree) totals per module."""
        excl = {k: dict(v) for k, v in self.excl.items()}
        incl: dict[str, dict[str, float]] = {}
        names = [n for n, _ in self.modules]
        for n in names:
            prefix = "" if n == "(root)" else n + "."
            agg = dict.fromkeys(_FIELDS, 0.0)
            for k, v in excl.items():
                if k == n or n == "(root)" or k.startswith(prefix):
                    if n == "(root)" and k == "(outside)":
                        continue
                    for f in _FIELDS:
                        agg[f] += v[f]
            incl[n] = agg
        total = incl.get("(root)", dict.fromkeys(_FIELDS, 0.0))
        return {
            "exclusive": excl,
            "inclusive": incl,
            "total": total,
            "unsupported_ops": dict(self.unsupported),
            "op_histogram": {k: dict(v) for k, v in self.op_hist.items()},
            "errors": self.errors[:20],
            "flop_convention": "matmul/conv/attention: 2 FLOPs per multiply-add (PyTorch flop_counter); "
            "pointwise: 1 FLOP per output element (reported separately)",
        }
