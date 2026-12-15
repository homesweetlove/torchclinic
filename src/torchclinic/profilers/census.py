"""Operator census: dispatch-level accounting of FLOPs, memory traffic, copies,
cross-device transfers and saved activations, attributed to modules.

FLOP convention
---------------
* Matrix multiplication / convolution / attention FLOPs come from PyTorch's own
  ``torch.utils.flop_counter`` registry: one multiply-add = **2 FLOPs**
  (``MACs = FLOPs / 2`` for these ops).
  Fused attention ops missing from that registry (``_native_multi_head_attention``,
  the CPU flash-attention kernel) use the same convention: input / output
  projections plus ``Q K^T`` and ``A V``.
* Point-wise ops (``torch.Tag.pointwise``) are counted as 1 FLOP per output
  element and reported separately (``flops_pointwise``).  Normalisation,
  reduction, softmax and pooling ops are added to ``flops_pointwise`` at 1 FLOP
  per *input* element (a lower-bound estimate).
* Pure data-movement ops (concatenation, embedding / index lookups, padding)
  have no FLOPs; their traffic is still counted.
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


def _packets(*names: str) -> set[Any]:
    return {getattr(_aten, n) for n in names if hasattr(_aten, n)}


# 1 FLOP per input element (normalisation / reduction / softmax / pooling)
_ELEMENTWISE_EST = _packets(
    "native_layer_norm",
    "native_batch_norm",
    "cudnn_batch_norm",
    "miopen_batch_norm",
    "_native_batch_norm_legit",
    "_native_batch_norm_legit_no_training",
    "_native_batch_norm_legit_functional",
    "native_group_norm",
    "_fused_rms_norm",
    "rms_norm",
    "mean",
    "sum",
    "var",
    "var_mean",
    "std",
    "amax",
    "amin",
    "max",
    "min",
    "prod",
    "norm",
    "linalg_vector_norm",
    "logsumexp",
    "_softmax",
    "_log_softmax",
    "max_pool1d",
    "max_pool2d",
    "max_pool2d_with_indices",
    "max_pool3d_with_indices",
    "avg_pool1d",
    "avg_pool2d",
    "avg_pool3d",
    "adaptive_avg_pool1d",
    "_adaptive_avg_pool2d",
    "_adaptive_avg_pool3d",
    "adaptive_max_pool2d",
)
# data movement only: no arithmetic
_NO_FLOPS = _packets(
    "cat",
    "stack",
    "embedding",
    "index_select",
    "gather",
    "index",
    "_unsafe_index",
    "constant_pad_nd",
    "reflection_pad2d",
    "replication_pad2d",
    "flip",
    "roll",
    "repeat",
    "split_with_sizes",
    "unbind",
    "zeros_like",
    "ones_like",
    "empty_like",
    "full_like",
    "fill",
    "zero",
    "masked_fill",
    "scatter",
)


def _mha_flops(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, embed_dim: int, *_: Any, **__: Any) -> float:
    """``_native_multi_head_attention``: Q/K/V projections, scores, A V, output projection."""
    e = int(embed_dim)
    lq = query.shape[-2] if query.dim() >= 2 else 1
    sk = key.shape[-2] if key.dim() >= 2 else 1
    b = query.numel() // max(lq * e, 1)
    proj = 2 * b * (lq * e * e + 2 * sk * e * e + lq * e * e)
    attn = 2 * b * lq * sk * e * 2
    return float(proj + attn)


def _sdpa_cpu_flops(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *_: Any, **__: Any) -> float:
    return float(_fc.sdpa_flop_count(query.shape, key.shape, value.shape))


_EXTRA_FLOPS = {
    p: f
    for p, f in (
        (getattr(_aten, "_native_multi_head_attention", None), _mha_flops),
        (getattr(_aten, "_scaled_dot_product_flash_attention_for_cpu", None), _sdpa_cpu_flops),
    )
    if p is not None and p not in _fc.flop_registry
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
            # copy_(self=dst, src) | _copy_from(self=src, dst) | _copy_from_and_resize(self=src, dst)
            # | _to_copy(self=src) -> new dst | clone(self=src) -> new dst
            if func is _aten.copy_.default:
                dst, src = (args[0], args[1]) if len(args) > 1 else (None, None)
            elif func in (_aten._copy_from.default, _aten._copy_from_and_resize.default):
                src, dst = (args[0], args[1]) if len(args) > 1 else (None, None)
            else:
                src, dst = (args[0] if args else None), (outs[0] if outs else None)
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
        elif packet in _EXTRA_FLOPS:
            d["flops"] += _EXTRA_FLOPS[packet](*args, **kwargs)
        elif torch.Tag.pointwise in getattr(func, "tags", ()):
            d["flops_pointwise"] += float(sum(o.numel() for o in new_outs))
        elif packet in _ELEMENTWISE_EST:
            d["flops_pointwise"] += float(args[0].numel()) if args and isinstance(args[0], torch.Tensor) else 0.0
        elif packet in _NO_FLOPS:
            pass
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
            "pointwise: 1 FLOP per output element; norm/reduction/softmax/pooling: 1 FLOP per input element "
            "(both reported as flops_pointwise); data movement: 0",
        }
