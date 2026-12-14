"""Optimization Priority Ranking (OPR).

No weighted sum.  Each recommendation carries

* ``benefit``  – conservative (lower) estimate of the fraction of step time or
  memory it can save (measured by a what-if trial when available, else an
  estimate from the diagnostics),
* ``effort``   – ordinal 1 (config flag) .. 3 (architecture change),
* ``risk``     – ordinal 1 (no accuracy impact expected) .. 3 (accuracy change
  likely; needs retraining),
* ``evidence`` – ordinal evidence level from DCE.

Recommendations with ``insufficient`` evidence are listed separately as
"needs verification".  The rest are sorted by Pareto front over
(benefit ↑, effort ↓, risk ↓, evidence ↑) and, inside a front, by benefit.
"""

from __future__ import annotations

from typing import Any

from torchclinic.algorithms.confidence import level_rank


def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ka = (a["benefit"], -a["effort"], -a["risk"], level_rank(a["evidence"]))
    kb = (b["benefit"], -b["effort"], -b["risk"], level_rank(b["evidence"]))
    return all(x >= y for x, y in zip(ka, kb)) and any(x > y for x, y in zip(ka, kb))


def pareto_fronts(items: list[dict[str, Any]]) -> list[list[int]]:
    remaining = list(range(len(items)))
    fronts = []
    while remaining:
        front = [i for i in remaining if not any(_dominates(items[j], items[i]) for j in remaining if j != i)]
        fronts.append(front)
        remaining = [i for i in remaining if i not in front]
    return fronts


def prioritize(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    verified = [r for r in recs if r.get("evidence") != "insufficient"]
    unverified = [r for r in recs if r.get("evidence") == "insufficient"]
    fronts = pareto_fronts(verified)
    ordered: list[dict[str, Any]] = []
    for fi, front in enumerate(fronts, start=1):
        for i in sorted(front, key=lambda i: -verified[i]["benefit"]):
            verified[i]["pareto_front"] = fi
            ordered.append(verified[i])
    for r in sorted(unverified, key=lambda r: -r["benefit"]):
        r["pareto_front"] = None
        ordered.append(r)
    for i, r in enumerate(ordered, start=1):
        r["priority"] = i
    return ordered


def rank_by_benefit_only(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Baseline: sort by benefit alone (ignores risk / effort / evidence)."""
    return sorted(recs, key=lambda r: -r["benefit"])
