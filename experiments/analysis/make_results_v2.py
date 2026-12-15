"""Tables and figures for the v2 (pre-registered) experiments EXP-011..EXP-014.

The analysis plan is fixed in docs/preregistration_v2.md; this script implements
it verbatim (primary vs secondary ground truth, Holm correction, Clopper-Pearson
bounds).  Same output folders and source rules as ``make_results.py``
(``results/raw`` only, successful non-contended runs)."""

from __future__ import annotations

import traceback

import numpy as np
import pandas as pd
from scipy import stats

from experiments.analysis import make_results as mr
from experiments.common.evalbn import (
    dce_analysis,
    evaluate,
    holm,
    load_scenarios,
    mcnemar,
    method_outputs,
    truth_of,
    type_accuracy,
)

plt = mr.plt
table, save, ci95, run_dir, LOG = mr.table, mr.save, mr.ci95, mr.run_dir, mr.LOG

PRIMARY = ("relative", 2.0)
GT_VARIANTS = [
    ("relative", 2.0, "primary"),
    ("absolute", 2.0, "secondary"),
    ("relative", 1.5, "sensitivity"),
    ("relative", 3.0, "sensitivity"),
]
BASELINES_F1 = ["traffic_only", "flops_only", "params_only"]  # H1' comparisons (pre-registered)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    lo = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def _f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> float:
    t, f_, n = tp.sum(), fp.sum(), fn.sum()
    p = t / (t + f_) if t + f_ else 0.0
    r = t / (t + n) if t + n else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def paired_f1_diff(per: dict, a: str, b: str, reps: int = 2000) -> dict[str, float]:
    """Scenario-level paired bootstrap of F1(a) - F1(b) (same resampled scenarios for both)."""
    A = {k: np.array([r[k] for r in per[a]]) for k in ("tp", "fp", "fn")}
    B = {k: np.array([r[k] for r in per[b]]) for k in ("tp", "fp", "fn")}
    n = len(per[a])
    rng = np.random.default_rng(0)
    d0 = _f1(A["tp"], A["fp"], A["fn"]) - _f1(B["tp"], B["fp"], B["fn"])
    ds = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        ds.append(_f1(A["tp"][i], A["fp"][i], A["fn"][i]) - _f1(B["tp"][i], B["fp"][i], B["fn"][i]))
    return {"diff": d0, "ci_lo": float(np.percentile(ds, 2.5)), "ci_hi": float(np.percentile(ds, 97.5))}


# ------------------------------------------------------------------ EXP-011
def exp011() -> None:
    r = run_dir("EXP-011", "confirm")
    if not r:
        return
    scs = load_scenarios(r)
    outs = [method_outputs(sc) for sc in scs]
    rows, per_primary = [], None
    for gt, fac, role in GT_VARIANTS:
        ev = evaluate(scs, outputs=outs, gt=gt, factor=fac)
        per = ev.pop("_per_scenario")
        if (gt, fac) == PRIMARY:
            per_primary = per
        n_true = sum(len(truth_of(sc, gt, fac)[0]) for sc in scs)
        for m, d in ev.items():
            rows.append(
                {
                    "ground_truth": f"{gt}" + (f"_x{fac:g}" if gt == "relative" else ""),
                    "role": role,
                    "method": m,
                    "precision": d["precision"],
                    "recall": d["recall"],
                    "f1": d["f1"],
                    "f1_ci_lo": d["f1_ci"][0],
                    "f1_ci_hi": d["f1_ci"][1],
                    "top1": d["top1"],
                    "top1_n": d["top1_n"],
                    "topk_recall": d["topk_recall"],
                    "spearman_mean": d["spearman_mean"],
                    "true_bottlenecks": n_true,
                    "scenarios": d["scenarios"],
                }
            )
    t = pd.DataFrame(rows)
    table(t, "exp011_mmbd_vs_baselines_all_gt")
    prim = t[t.role == "primary"].reset_index(drop=True)
    table(prim, "exp011_mmbd_vs_baselines_primary")
    assert per_primary is not None
    # H1': paired F1 differences (MMBD - baseline), primary ground truth
    diffs = [{"comparison": f"mmbd - {b}", **paired_f1_diff(per_primary, "mmbd", b)} for b in BASELINES_F1]
    for dd in diffs:
        dd["supported"] = dd["ci_lo"] >= 0.0
    table(pd.DataFrame(diffs), "exp011_h1_paired_f1_difference")
    # H1'': McNemar on top-1 with Holm over all 6 baselines
    tests = [
        {"comparison": f"mmbd vs {m}", **mcnemar([x["top1"] for x in per_primary["mmbd"]], [x["top1"] for x in per_primary[m]])}
        for m in per_primary
        if m != "mmbd"
    ]
    mc = pd.DataFrame(tests)
    mc["p_holm"] = holm(mc.p_value.tolist())
    table(mc, "exp011_mcnemar_top1_holm")
    # H2': type accuracy with Clopper-Pearson
    ta_rows = []
    for gt, fac, role in GT_VARIANTS[:2]:
        ta = type_accuracy(scs, gt=gt, factor=fac)
        k = int(sum(x["correct"] for x in ta["rows"]))
        lo, hi = clopper_pearson(k, ta["n"])
        ta_rows.append(
            {"ground_truth": gt, "role": role, "correct": k, "n": ta["n"], "accuracy": ta["accuracy"], "cp_lo": lo, "cp_hi": hi}
        )
        if role == "primary" and ta["rows"]:
            tc = pd.DataFrame(ta["rows"])
            table(pd.crosstab(tc.expected, tc.got).reset_index(), "exp011_type_confusion")
            table(tc.groupby("kind").correct.agg(["mean", "count"]).reset_index(), "exp011_type_accuracy_by_kind")
    table(pd.DataFrame(ta_rows), "exp011_h2_type_accuracy")
    dce = dce_analysis(scs, outs, gt=PRIMARY[0], factor=PRIMARY[1])
    lv = []
    for k, v in dce["by_level"].items():
        sel = [x for x in dce["records"] if x["level"] == k]
        lo, hi = clopper_pearson(int(sum(x["correct"] for x in sel)), len(sel))
        lv.append({"level": k, **v, "cp_lo": lo, "cp_hi": hi})
    table(pd.DataFrame(lv), "exp011_dce_precision_by_level")
    table(pd.read_csv(r / "metrics.csv"), "exp011_confirm_scenarios")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].bar(prim.method, prim.f1, yerr=[prim.f1 - prim.f1_ci_lo, prim.f1_ci_hi - prim.f1], capsize=3)
    ax[0].set_ylabel("F1, primary (relative) ground truth")
    x = np.arange(len(prim))
    ax[1].bar(x - 0.2, prim.top1, 0.4, label="top-1")
    ax[1].bar(x + 0.2, prim.topk_recall, 0.4, label="top-3 recall")
    ax[1].set_xticks(x, prim.method)
    ax[1].legend()
    for a in ax:
        a.tick_params(axis="x", rotation=45)
    fig.suptitle(f"EXP-011 confirmatory split ({len(scs)} scenarios)")
    save(fig, "exp011_mmbd_vs_baselines")


# ------------------------------------------------------------------ EXP-012
def exp012() -> None:
    r = run_dir("EXP-012")
    if not r:
        return
    d = pd.read_csv(r / "metrics.csv", na_values=["N/A"])
    d["recommended"] = d.recommended.astype(str).str.lower() == "true"
    t = (
        d.groupby(["model", "intervention", "metric"])
        .agg(
            recommended_rate=("recommended", "mean"),
            gain=("gain", "mean"),
            gain_ci=("gain", ci95),
            acc_drop_pp=("acc_drop_pp", "mean"),
            effective=("verdict", lambda s: int((s == "effective").sum())),
            ineffective=("verdict", lambda s: int((s == "ineffective").sum())),
            harmful=("verdict", lambda s: int((s == "harmful").sum())),
            n=("seed", "count"),
        )
        .reset_index()
    )
    table(t, "exp012_recommendation_validation")
    rec = d[d.recommended & d.verdict.isin(["effective", "ineffective", "harmful"])]
    summ = []
    for name, g in [("all", rec), *list(rec.groupby("model"))]:
        k = int((g.verdict == "effective").sum())
        lo, hi = clopper_pearson(k, len(g))
        summ.append(
            {
                "scope": name,
                "effective": k,
                "recommended_cells": len(g),
                "rate": k / len(g) if len(g) else np.nan,
                "cp_lo": lo,
                "cp_hi": hi,
            }
        )
    s = pd.DataFrame(summ)
    s["h6_supported"] = np.where(s.scope == "all", s.cp_lo >= 0.8, np.nan)
    table(s, "exp012_h6_effective_given_recommended")
    # not-recommended cells: how often would they have been effective anyway (specificity view)
    nrec = d[~d.recommended & d.verdict.isin(["effective", "ineffective", "harmful"]) & ~d.intervention.str.startswith("prune_")]
    if len(nrec):
        table(
            nrec.groupby(["model", "intervention"]).verdict.value_counts().unstack(fill_value=0).reset_index(),
            "exp012_not_recommended_outcomes",
        )
    # H6'': CEA vs controls, paired over seeds
    pr = d[d.intervention.isin(["prune_cea", "prune_random_control", "prune_lowest_activity_baseline"])]
    if len(pr):
        w = pr.pivot_table(index="seed", columns="intervention", values="acc_drop_pp")
        rows = []
        for c in ("prune_random_control", "prune_lowest_activity_baseline"):
            if c in w and "prune_cea" in w:
                x, y = w["prune_cea"], w[c]
                ok = x.notna() & y.notna()
                p = stats.wilcoxon(x[ok], y[ok]).pvalue if ok.sum() >= 5 and (x[ok] != y[ok]).any() else np.nan
                rows.append(
                    {
                        "comparison": f"prune_cea vs {c}",
                        "seeds": int(ok.sum()),
                        "cea_acc_drop_pp_mean": float(x[ok].mean()),
                        "control_acc_drop_pp_mean": float(y[ok].mean()),
                        "cea_kept_accuracy": int((x[ok] <= 0.5).sum()),
                        "control_kept_accuracy": int((y[ok] <= 0.5).sum()),
                        "wilcoxon_p": p,
                    }
                )
        c = pd.DataFrame(rows)
        if len(c):
            c["p_holm"] = holm(c.wilcoxon_p.fillna(1.0).tolist())
            table(c, "exp012_cea_vs_controls")
    lab = t.model + ":" + t.intervention
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(lab, t.gain, yerr=t.gain_ci, capsize=2, color=[mr.PAL[0] if g >= 0.05 else mr.PAL[3] for g in t.gain.fillna(0)])
    ax.axhline(0.05, ls="--", color="grey", lw=0.8)
    ax.set_ylabel("realised gain (relative, mean ± 95% CI over seeds)")
    ax.tick_params(axis="x", rotation=70)
    save(fig, "exp012_realised_gain")


# ------------------------------------------------------------------ EXP-013 / EXP-014
def exp013() -> None:
    mr.exp001("EXP-013", "exp013", ("resnet50", "vit_b_16", "transformer_base"))


def exp014() -> None:
    mr.exp008("EXP-014", "exp014")
    r_small, r_large = run_dir("EXP-008"), run_dir("EXP-014")
    if not (r_small and r_large):
        return
    both = pd.concat(
        [
            pd.read_csv(r_small / "metrics.csv").assign(scale="EXP-008 (0.1-11M)"),
            pd.read_csv(r_large / "metrics.csv").assign(scale="EXP-014 (25-90M)"),
        ]
    )
    c = (
        both[both.condition == "layer_timer"]
        .groupby(["scale", "model"])
        .overhead_ratio.agg(["mean", "std", "count"])
        .reset_index()
    )
    table(c, "exp014_layer_timer_overhead_by_scale")


def main() -> None:
    for fn in (exp011, exp012, exp013, exp014):
        try:
            fn()
        except Exception:
            LOG.append(f"[ERROR] {fn.__name__}: {traceback.format_exc(limit=3)}")
    (mr.OUT / "processed" / "make_results_v2.log").write_text("\n".join(LOG))
    print("\n".join(LOG))
    print(f"source={mr.SRC}  output={mr.OUT}")


if __name__ == "__main__":
    main()
