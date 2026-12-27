"""Compute Efficiency Analysis (CEA).

Links *measured* cost (exclusive time) with *measured* utilisation (fraction of
output units that are statistically dead, constant or redundant) through the
module data-flow graph::

    group g = (producer P  ->  activation A  ->  consumers C_1..C_m)
    r_g     = removable_units(A) / units(A)
    saving_g ~= r_g * (t_P + sum_i t_Ci)        (upper-bound estimate)

The estimate assumes cost is proportional to the number of channels on the
pruned dimension (true for dense GEMM/conv to first order; false for
memory-bound or launch-bound layers).  ``saving_g`` is therefore labelled an
*estimate* and EXP-004/EXP-009 validate it by physically removing the units in
a cloned model and re-measuring latency and accuracy.

Also reported: hardware efficiency ``e_l = achieved FLOP/s / peak FLOP/s``.
Low utilisation alone is never reported as "unnecessary".
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from torchclinic.algorithms.confidence import evidence_level


def analyze_efficiency(
    structure: dict[str, Any],
    timing: dict[str, Any] | None,
    activations: dict[str, Any] | None,
    census: dict[str, Any] | None,
    peaks: dict[str, float] | None,
) -> dict[str, Any]:
    if not activations:
        return {"groups": [], "note": "activation analysis disabled"}
    edges = structure.get("dataflow_edges", [])
    pred: dict[str, list[str]] = defaultdict(list)
    succ: dict[str, list[str]] = defaultdict(list)
    for a, b in edges:
        pred[b].append(a)
        succ[a].append(b)
    layers = structure.get("layers", {})
    root_ms = (timing or {}).get("(root)", {}).get("inclusive_ms", {}).get("mean")

    def t(n: str) -> float:
        return (timing or {}).get(n, {}).get("exclusive_ms", {}).get("mean", 0.0)

    groups = []
    for name, a in activations.get("layers", {}).items():
        units = a.get("units", 0)
        if not units:
            continue
        r = a.get("removable_fraction", 0.0)
        fam = a.get("family")
        producers = pred.get(name, []) if fam != "linear" else [name]
        consumers = succ.get(name, [])
        # skip normalisation layers between producer and activation (Conv->BN->ReLU)
        prods = []
        for p in producers:
            if layers.get(p, {}).get("type", "").startswith("BatchNorm"):
                prods += pred.get(p, []) + [p]
            else:
                prods.append(p)
        cost_ms = sum(t(module) for module in dict.fromkeys([*prods, name, *consumers]))
        saving = r * cost_ms
        stab = a.get("fold_stability")
        n = a.get("batches", 0)
        if not a.get("evidence_sufficient", False):
            level = "insufficient"
        else:
            level = evidence_level(stab if stab is not None else (1.0 if r == 0 else None), n)
        groups.append(
            {
                "activation": name,
                "family": fam,
                "producers": prods,
                "consumers": consumers,
                "units": units,
                "dead": len(a.get("dead_units", [])),
                "constant": len(a.get("constant_units", [])),
                "redundant": len(a.get("redundant_units", [])),
                "removable_fraction": r,
                "group_cost_ms": cost_ms,
                "est_saving_ms": saving,
                "est_saving_share": (saving / root_ms) if root_ms else None,
                "evidence": level,
                "fold_stability": stab,
                "kind": "estimated",
            }
        )
    groups.sort(key=lambda g: (g["evidence"] == "insufficient", -g["est_saving_ms"]))
    for group in groups:
        if group["evidence"] == "insufficient":
            group["est_saving_ms"] = group["est_saving_share"] = None
    hw = {}
    if census and timing and peaks:
        for n, ex in census.get("exclusive", {}).items():
            tm = t(n)
            fl = ex.get("flops", 0.0)
            if tm > 0 and fl > 0:
                hw[n] = {"achieved_tflops": fl / (tm / 1e3) / 1e12, "efficiency": (fl / (tm / 1e3)) / peaks["flops"]}
    return {
        "groups": groups,
        "hardware_efficiency": hw,
        "assumption": "saving estimate assumes cost proportional to channels on the pruned dimension",
    }
