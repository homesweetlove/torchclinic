"""Shared evaluation of bottleneck-detection methods on EXP-003 scenario files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from torchclinic.algorithms.confidence import evidence_level, rank_stability

TAU = 0.10
K = 3
EXPECTED_TYPE = {"compute": "compute", "copy": "copy", "loop": "overhead", "memory": "memory", "transfer": "transfer"}


def load_scenarios(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((run_dir / "scenarios").glob("scenario_*.json"))]


def method_outputs(sc: dict[str, Any], reps: int = 300) -> dict[str, dict[str, Any]]:
    """Scores and flagged sets of every method for one scenario (block level)."""
    sh = np.array(sc["block_shares"])
    L = sh.shape[1]
    pb = sc["per_block"]
    mean = sh.mean(0)
    rs = rank_stability(sh, k=min(K, L), reps=reps, seed=0)
    fl = np.array([b["flops"] for b in pb], float)
    pa = np.array([b["params"] for b in pb], float)
    tr = np.array([b["bytes"] for b in pb], float)
    single = np.array(sc["single_iter_block_shares"])

    def norm(v: np.ndarray) -> np.ndarray:
        return v / v.sum() if v.sum() > 0 else v

    out = {
        "mmbd": {
            "score": mean,
            "flag": set(np.where(rs["ci_low"] >= TAU)[0]),
            "stability": {int(i): float(np.mean(rs["boots"][:, i] >= TAU)) for i in range(L)},
        },
        "time_mean_no_ci": {"score": mean, "flag": set(np.where(mean >= TAU)[0])},
        "time_single_iter": {"score": single, "flag": set(np.where(single >= TAU)[0])},
        "flops_only": {"score": norm(fl), "flag": set(np.where(norm(fl) >= TAU)[0])},
        "params_only": {"score": norm(pa), "flag": set(np.where(norm(pa) >= TAU)[0])},
        "traffic_only": {"score": norm(tr), "flag": set(np.where(norm(tr) >= TAU)[0])},
    }
    comp = (mean + norm(fl)) / 2
    out["simple_composite_time_flops"] = {"score": comp, "flag": set(np.where(comp >= TAU)[0])}
    return out


def truth_of(sc: dict[str, Any], gt: str = "absolute", factor: float = 2.0) -> tuple[set[int], np.ndarray]:
    """Ground-truth bottleneck set of one scenario.

    * ``absolute`` (v1 protocol): ablation saving >= TAU.
    * ``relative`` (v2 pre-registered, docs/preregistration_v2.md): saving >= TAU
      **and** >= ``factor`` x the median per-block saving of the same network, so
      that ordinary blocks of a shallow uniform network are not counted."""
    s = np.array(sc["truth"]["savings"], dtype=float)
    ok = np.isfinite(s)
    if gt == "relative":
        if ok.all():
            med = float(np.median(s))
        else:
            # partial ablation (v3): injected blocks + a few identical normal blocks were ablated; the
            # reference median comes from the ablated normal blocks, the others are negatives by construction
            inj = {i["pos"] for i in sc["scenario"]["injections"]}
            ref = [s[i] for i in range(len(s)) if ok[i] and i not in inj]
            med = float(np.median(ref)) if ref else 0.0
        return set(np.where(ok & (s >= TAU) & (s >= factor * med))[0]), s
    if gt != "absolute":
        raise ValueError(f"unknown ground truth {gt!r}")
    return set(np.where(ok & (s >= TAU))[0]), s


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def evaluate(
    scs: list[dict[str, Any]],
    methods: list[str] | None = None,
    outputs: list[dict] | None = None,
    gt: str = "absolute",
    factor: float = 2.0,
) -> dict[str, Any]:
    outputs = outputs or [method_outputs(sc) for sc in scs]
    methods = methods or list(outputs[0])
    res: dict[str, Any] = {}
    per_scn: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    for sc, out in zip(scs, outputs):
        T, s = truth_of(sc, gt, factor)
        for m in methods:
            o = out[m]
            F = o["flag"]
            tp, fp, fn = len(F & T), len(F - T), len(T - F)
            order = np.argsort(-o["score"])
            row = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "top1": float(order[0] == int(np.nanargmax(s))) if T else np.nan,
                "topk_recall": len(set(order[:K]) & T) / len(T) if T else np.nan,
                "spearman": float(stats.spearmanr(o["score"], s).statistic)
                if np.std(o["score"]) > 0 and np.isfinite(s).all()
                else np.nan,
            }
            per_scn[m].append(row)
    rng = np.random.default_rng(0)
    for m in methods:
        rows = per_scn[m]
        tp = np.array([r["tp"] for r in rows])
        fp = np.array([r["fp"] for r in rows])
        fn = np.array([r["fn"] for r in rows])

        def f1(idx: np.ndarray) -> float:
            t, f_, n = tp[idx].sum(), fp[idx].sum(), fn[idx].sum()
            p = t / (t + f_) if t + f_ else 0.0
            r = t / (t + n) if t + n else 0.0
            return 2 * p * r / (p + r) if p + r else 0.0

        n = len(rows)
        boots = [f1(rng.integers(0, n, n)) for _ in range(2000)]
        all_idx = np.arange(n)
        P = tp.sum() / max(tp.sum() + fp.sum(), 1)
        R = tp.sum() / max(tp.sum() + fn.sum(), 1)
        top1 = np.array([r["top1"] for r in rows], float)
        res[m] = {
            "precision": float(P),
            "recall": float(R),
            "f1": float(f1(all_idx)),
            "f1_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "top1": float(np.nanmean(top1)),
            "top1_n": int(np.sum(~np.isnan(top1))),
            "topk_recall": float(np.nanmean([r["topk_recall"] for r in rows])),
            "spearman_mean": float(np.nanmean([r["spearman"] for r in rows])),
            "scenarios": n,
        }
    res["_per_scenario"] = per_scn
    return res


def mcnemar(a: list[float], b: list[float]) -> dict[str, float]:
    a_ = np.array(a)
    b_ = np.array(b)
    ok = ~np.isnan(a_) & ~np.isnan(b_)
    a_, b_ = a_[ok].astype(bool), b_[ok].astype(bool)
    n01, n10 = int(np.sum(~a_ & b_)), int(np.sum(a_ & ~b_))
    p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_only": n10, "b_only": n01, "p_value": float(p)}


def type_accuracy(scs: list[dict[str, Any]], key: str = "type_full", gt: str = "absolute", factor: float = 2.0) -> dict[str, Any]:
    rows = []
    for sc in scs:
        T, _ = truth_of(sc, gt, factor)
        for inj in sc["scenario"]["injections"]:
            if inj["pos"] in T:
                got = sc["per_block"][inj["pos"]][key]
                rows.append(
                    {
                        "kind": inj["kind"],
                        "expected": EXPECTED_TYPE[inj["kind"]],
                        "got": got,
                        "correct": got == EXPECTED_TYPE[inj["kind"]],
                    }
                )
    acc = float(np.mean([r["correct"] for r in rows])) if rows else float("nan")
    return {"accuracy": acc, "n": len(rows), "rows": rows}


def dce_analysis(scs: list[dict[str, Any]], outputs: list[dict], gt: str = "absolute", factor: float = 2.0) -> dict[str, Any]:
    """Stability of 'mean share >= tau' candidates vs ground truth, by evidence level."""
    recs = []
    for sc, out in zip(scs, outputs):
        T, _ = truth_of(sc, gt, factor)
        n_iter = len(sc["block_shares"])
        for i in out["time_mean_no_ci"]["flag"] | out["mmbd"]["flag"]:
            st = out["mmbd"]["stability"][int(i)]
            recs.append({"stability": st, "level": evidence_level(st, n_iter), "correct": int(i) in T})
    by = {}
    for lv in ("strong", "moderate", "weak", "insufficient"):
        sel = [r for r in recs if r["level"] == lv]
        by[lv] = {"n": len(sel), "precision": float(np.mean([r["correct"] for r in sel])) if sel else None}
    return {"by_level": by, "records": recs}
