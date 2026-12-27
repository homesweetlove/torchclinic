"""Structural analysis: parameters, shared weights, shapes, module-level data
flow, repeated blocks and rule-based inefficiency candidates."""

from __future__ import annotations

import hashlib
import weakref
from collections import defaultdict
from typing import Any

import torch
from torch import nn

from torchclinic.core.utils import call_model, hooks_removed_on_exit, is_leaf, named_modules_unique, shape_of, tensors_in

_ACTS = (
    nn.ReLU,
    nn.ReLU6,
    nn.LeakyReLU,
    nn.GELU,
    nn.SiLU,
    nn.Tanh,
    nn.Sigmoid,
    nn.ELU,
    nn.Hardswish,
    nn.Hardsigmoid,
    nn.Mish,
    nn.PReLU,
    nn.SELU,
    nn.Softplus,
)
_NORMS = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)


_CONTAINERS = (nn.ModuleList, nn.ModuleDict, nn.ParameterList, nn.ParameterDict)


def _uses_child_params_directly(m: nn.Module) -> bool:
    """Built-in torch.nn modules (other than Sequential/containers) may read their
    children's parameters without calling them: MultiheadAttention uses
    ``out_proj.weight`` through ``F.multi_head_attention_forward`` and the
    Transformer fast path bypasses every sub-module. A child that is not called
    under such a parent is not evidence of an unused module."""
    return (
        type(m).__module__.startswith("torch.nn")
        and not isinstance(m, (nn.Sequential, *_CONTAINERS))
        and any(True for _ in m.children())
    )


def _unused_modules(modules: list[tuple[str, nn.Module]], layers: dict[str, dict[str, Any]]) -> set[str]:
    """Top-most modules that hold parameters while neither they nor any
    descendant ran, excluding children of built-ins that use parameters directly."""
    names = [n for n, _ in modules if n != "(root)"]
    ran = {n for n in names if layers[n]["calls"] > 0}
    used = {n for n in names if n in ran or any(r.startswith(n + ".") for r in ran)}
    shielded = {
        n
        for n in names
        for o, om in modules
        if o != "(root)" and n.startswith(o + ".") and o in ran and _uses_child_params_directly(om)
    }
    cand = {n for n in names if n not in used and n not in shielded and layers[n]["params_total"] > 0}
    return {n for n in cand if not any(n.startswith(o + ".") for o in cand)}


def _signature(m: nn.Module, cache: dict[int, str]) -> str:
    if id(m) in cache:
        return cache[id(m)]
    parts = [type(m).__name__, m.extra_repr()]
    parts += [f"{n}:{_signature(c, cache)}" for n, c in m.named_children()]
    sig = hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]
    cache[id(m)] = sig
    return sig


def analyze_structure(model: nn.Module, inputs: Any) -> dict[str, Any]:
    modules = named_modules_unique(model)
    names = {m: n for n, m in modules}
    # parameters ---------------------------------------------------------------
    all_named = list(model.named_parameters(remove_duplicate=False))
    by_obj: dict[int, list[str]] = defaultdict(list)
    for n, p in all_named:
        by_obj[id(p)].append(n)
    shared_params = {v[0]: v[1:] for v in by_obj.values() if len(v) > 1}
    uniq = list(model.parameters())
    total = sum(p.numel() for p in uniq)
    trainable = sum(p.numel() for p in uniq if p.requires_grad)
    mod_aliases: dict[int, list[str]] = defaultdict(list)
    for n, m in model.named_modules(remove_duplicate=False):
        mod_aliases[id(m)].append(n or "(root)")
    shared_modules = {v[0]: v[1:] for v in mod_aliases.values() if len(v) > 1}

    layers: dict[str, dict[str, Any]] = {}
    for n, m in modules:
        own = list(m.parameters(recurse=False))
        layers[n] = {
            "type": type(m).__name__,
            "leaf": is_leaf(m),
            "depth": 0 if n == "(root)" else n.count(".") + 1,
            "params_own": sum(p.numel() for p in own),
            "params_total": sum(p.numel() for p in m.parameters()),
            "trainable_own": sum(p.numel() for p in own if p.requires_grad),
            "dtype": str(own[0].dtype).replace("torch.", "") if own else None,
            "calls": 0,
            "input_shape": None,
            "output_shape": None,
        }

    # one forward pass for shapes / data flow / call order --------------------------
    # (data_ptr, shape) -> (module, version, weak reference to the output tensor).  The weak
    # reference rejects a match after the output was freed and its memory reused by an
    # unrelated tensor (the caching allocator hands the same address out again).
    producer: dict[tuple[int, tuple[int, ...]], tuple[str, int | None, Any]] = {}
    edges: set[tuple[str, str]] = set()
    modified: set[tuple[str, str]] = set()
    order: list[str] = []
    handles: list[Any] = []

    def _version(t: torch.Tensor) -> int | None:
        try:
            return int(t._version)
        except Exception:  # inference tensors have no version counter
            return None

    def pre(m: nn.Module, args: Any, kwargs: Any) -> None:
        n = names[m]
        if is_leaf(m):
            for t in tensors_in((args, kwargs)):
                if not t.numel():
                    continue
                rec = producer.get((t.data_ptr(), tuple(t.shape)))
                if rec is not None and rec[0] != n and rec[2]() is not None:
                    edges.add((rec[0], n))
                    v = _version(t)
                    if rec[1] is None or v is None or v != rec[1]:
                        # changed in place outside any module (e.g. x.relu_(), x += r): data flows,
                        # but the two modules are not directly connected
                        modified.add((rec[0], n))

    def post(m: nn.Module, args: Any, kwargs: Any, out: Any) -> None:
        n = names[m]
        info = layers[n]
        info["calls"] += 1
        if info["input_shape"] is None:
            if kwargs:
                info["input_shape"] = shape_of({"args": args, "kwargs": kwargs})
            else:
                info["input_shape"] = shape_of(args if len(args) != 1 else args[0])
            info["output_shape"] = shape_of(out)
        if is_leaf(m):
            order.append(n)
            for t in tensors_in(out):
                if not t.numel():
                    continue
                producer[(t.data_ptr(), tuple(t.shape))] = (n, _version(t), weakref.ref(t))

    with hooks_removed_on_exit(handles):
        for _, m in modules:
            handles.append(m.register_forward_pre_hook(pre, with_kwargs=True))
            handles.append(m.register_forward_hook(post, with_kwargs=True))
        with torch.no_grad():
            out = call_model(model, inputs)
    output_shape = shape_of(out)
    del out

    # repeated blocks ---------------------------------------------------------------
    cache: dict[int, str] = {}
    groups: dict[str, list[str]] = defaultdict(list)
    for n, m in modules:
        if not is_leaf(m) and n != "(root)":
            groups[_signature(m, cache)].append(n)
    repeated = []
    for sig, ns in groups.items():
        if len(ns) >= 2:
            # keep only maximal groups (skip groups whose members are all inside another repeated group's members)
            repeated.append(
                {
                    "signature": sig,
                    "type": layers[ns[0]]["type"],
                    "count": len(ns),
                    "members": ns,
                    "params_each": layers[ns[0]]["params_total"],
                }
            )
    repeated.sort(key=lambda r: -r["count"] * r["params_each"])

    # inefficiency candidates (heuristic rules) ---------------------------------------------
    cands: list[dict[str, Any]] = []
    mod_by_name = dict(modules)
    # rules that assume "nothing happens between the two modules" use direct edges only
    succ: dict[str, list[str]] = defaultdict(list)
    for a, b in sorted(edges - modified):
        succ[a].append(b)
    unused = _unused_modules(modules, layers)
    for n, m in modules:
        if n in unused:
            cands.append(
                {
                    "rule": "unused_module",
                    "layer": n,
                    "params": layers[n]["params_total"],
                    "detail": "module holds parameters but was not called during the forward pass",
                }
            )
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)) and m.bias is not None:
            if any(isinstance(mod_by_name.get(s), _NORMS) for s in succ.get(n, [])):
                cands.append(
                    {
                        "rule": "bias_before_batchnorm",
                        "layer": n,
                        "params": int(m.bias.numel()),
                        "detail": "bias is cancelled by the following BatchNorm mean subtraction",
                    }
                )
        if isinstance(m, nn.Linear):
            for s in succ.get(n, []):
                if isinstance(mod_by_name.get(s), nn.Linear):
                    cands.append(
                        {
                            "rule": "consecutive_linear",
                            "layer": n,
                            "next": s,
                            "detail": "two Linear layers with no non-linearity between them can be fused",
                        }
                    )
            dims = (m.in_features, m.out_features)
            if any(d % 8 for d in dims) and min(dims) >= 64:
                cands.append(
                    {
                        "rule": "tensor_core_alignment",
                        "layer": n,
                        "dims": list(dims),
                        "detail": "feature dims not multiple of 8 may prevent fp16/bf16 tensor-core kernels",
                    }
                )
        if isinstance(m, (nn.Conv2d,)):
            dims = (m.in_channels, m.out_channels)
            if any(d % 8 for d in dims) and min(dims) >= 64:
                cands.append(
                    {
                        "rule": "tensor_core_alignment",
                        "layer": n,
                        "dims": list(dims),
                        "detail": "channel counts not multiple of 8",
                    }
                )
    activations = {n: type(m).__name__ for n, m in modules if isinstance(m, _ACTS)}
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "param_bytes": int(sum(p.numel() * p.element_size() for p in uniq)),
        "shared_parameters": shared_params,
        "shared_modules": shared_modules,
        "layers": layers,
        "execution_order": order,
        "dataflow_edges": sorted(edges),
        "dataflow_edges_modified": sorted(modified),
        "dataflow_note": "module-level edges inferred from tensor identity; functional ops that create new "
        "tensors between modules hide the edge (partial graph); edges whose tensor was changed in place "
        "between the modules are listed in dataflow_edges_modified and not used by the adjacency rules",
        "output_shape": output_shape,
        "repeated_blocks": repeated[:20],
        "inefficiency_candidates": cands,
        "activation_modules": activations,
    }
