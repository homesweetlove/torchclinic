"""Tables and figures for the v3 (pre-registered) experiments EXP-015..EXP-017,
plus two exploratory re-analyses of v2 data that motivated v3.

The analysis plan is fixed in docs/preregistration_v3.md; this script implements
it verbatim.  Same output folders and source rules as ``make_results.py``
(``results/raw`` only, successful non-contended runs).  Tables whose name
contains ``posthoc`` are exploratory re-analyses of v2 data, not tests."""

from __future__ import annotations

import json
import traceback
from typing import Any

import numpy as np
import pandas as pd

from experiments.analysis import make_results as mr
from experiments.analysis.make_results_v2 import clopper_pearson
from experiments.common.evalbn import EXPECTED_TYPE, TAU, load_scenarios, method_outputs, truth_of

plt = mr.plt
table, save, run_dir, LOG = mr.table, mr.save, mr.run_dir, mr.LOG

KINDS = ["compute", "memory", "copy", "loop", "transfer"]
TRIAL_BACKED = {"amp_bf16", "amp_fp16", "channels_last", "batch_x4"}  # built from the analysis' own measured trials


# ------------------------------------------------------------------ roofline regime (analytic, independent of TorchClinic)
def analytic_intensity(kind: str, b: int, d: int, sev: int) -> float | None:
    """FLOPs / DRAM bytes of an injected block from its shapes (fp32, no caching or fusion)."""
    f = 4.0
    if kind == "compute":  # Linear(d, sev d) -> ReLU -> Linear(sev d, d)
        h = sev * d
        flops = 2 * b * d * h * 2 + b * h
        weights = f * (2 * d * h + h + d)
        act = f * (b * d + b * h + 2 * b * h + b * h + b * d)
        return flops / (weights + act)
    if kind == "memory":  # Linear(d, d) then 7 element-wise ops on (b, sev, d) and a mean
        e = b * sev * d
        flops = 2 * b * d * d + 8 * e
        bytes_ = f * (d * d + d + 2 * b * d) + f * (b * d + sev * d + e) + f * 16 * e + f * b * d
        return flops / bytes_
    return None


def regime_labels(kind: str, ai: float | None, mb: float) -> tuple[str, bool]:
    """(regime label, unambiguous?)  Unambiguous = design label agrees with the regime by a factor of 3."""
    if kind not in ("compute", "memory") or ai is None:
        return EXPECTED_TYPE[kind], True
    regime = "compute" if ai >= mb else "memory"
    unamb = ai >= 3 * mb if kind == "compute" else ai <= mb / 3
    return regime, bool(unamb)


def _peaks(r: Any) -> dict[str, float]:
    return json.loads((r / "device_peaks.json").read_text())


# ------------------------------------------------------------------ EXP-015
def _precision_rows(scs: list[dict], outs: list[dict], methods: list[str]) -> dict[str, list[tuple[int, int, int]]]:
    per: dict[str, list[tuple[int, int, int]]] = {m: [] for m in methods}
    for sc, out in zip(scs, outs):
        T, _ = truth_of(sc, "relative", 2.0)
        for m in methods:
            F = out[m]["flag"]
            per[m].append((len(F & T), len(F - T), len(T - F)))
    return per


def _prec(a: np.ndarray) -> float:
    tp, fp = a[:, 0].sum(), a[:, 1].sum()
    return float(tp / (tp + fp)) if tp + fp else float("nan")


def exp015() -> None:
    r = run_dir("EXP-015", "typing")
    if not r:
        return
    scs = load_scenarios(r)
    pk = _peaks(r)
    mb = pk["flops"] / pk["bandwidth"]
    outs = [method_outputs(sc) for sc in scs]
    methods = ["mmbd", "time_mean_no_ci", "time_single_iter"]
    per = {m: np.array(v) for m, v in _precision_rows(scs, outs, methods).items()}
    rows = []
    for m in methods:
        a = per[m]
        tp, fp, fn = a.sum(0)
        rows.append({"method": m, "tp": tp, "fp": fp, "fn": fn, "precision": _prec(a), "recall": tp / max(tp + fn, 1)})
    table(pd.DataFrame(rows), "exp015_detection")
    # H3: paired scenario bootstrap of the precision difference
    rng = np.random.default_rng(0)
    n = len(scs)
    d0 = _prec(per["mmbd"]) - _prec(per["time_mean_no_ci"])
    ds = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        ds.append(_prec(per["mmbd"][i]) - _prec(per["time_mean_no_ci"][i]))
    ds = np.array(ds)
    lo, hi = float(np.nanpercentile(ds, 2.5)), float(np.nanpercentile(ds, 97.5))
    table(
        pd.DataFrame(
            [
                {
                    "comparison": "precision(mmbd) - precision(time_mean_no_ci)",
                    "diff": d0,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "h3_supported": lo > 0,
                }
            ]
        ),
        "exp015_h3_precision_difference",
    )
    # H2v3: type accuracy on true injected bottlenecks
    trows = []
    for sc in scs:
        T, s = truth_of(sc, "relative", 2.0)
        cfg = sc["scenario"]
        for inj in cfg["injections"]:
            p, k = inj["pos"], inj["kind"]
            ai = analytic_intensity(k, cfg["B"], cfg["D"], inj["severity"])
            regime, unamb = regime_labels(k, ai, mb)
            got = sc["per_block"][p]["type_full"]
            trows.append(
                {
                    "seed": cfg["seed"],
                    "kind": k,
                    "severity": inj["severity"],
                    "B": cfg["B"],
                    "D": cfg["D"],
                    "saving": s[p],
                    "true_bottleneck": p in T,
                    "analytic_ai": ai,
                    "machine_balance": mb,
                    "unambiguous": unamb,
                    "expected": EXPECTED_TYPE[k],
                    "regime": regime,
                    "got": got,
                    "correct_design": got == EXPECTED_TYPE[k],
                    "correct_regime": got == regime,
                }
            )
    tdf = pd.DataFrame(trows)
    table(tdf, "exp015_injected_blocks")
    prim = tdf[tdf.true_bottleneck & tdf.unambiguous]
    k_ok, n_ = int(prim.correct_design.sum()), len(prim)
    lo, hi = clopper_pearson(k_ok, n_)
    per_kind = []
    for k in KINDS:
        sub = prim[prim.kind == k]
        kl, kh = clopper_pearson(int(sub.correct_design.sum()), len(sub))
        per_kind.append(
            {
                "kind": k,
                "correct": int(sub.correct_design.sum()),
                "n": len(sub),
                "accuracy": sub.correct_design.mean() if len(sub) else np.nan,
                "cp_lo": kl,
                "cp_hi": kh,
                "kind_supported": bool(kl > 0.5),
            }
        )
    pk_df = pd.DataFrame(per_kind)
    table(pk_df, "exp015_type_accuracy_by_kind")
    overall_ok = (k_ok / n_ >= 0.8 if n_ else False) and lo >= 0.7
    table(
        pd.DataFrame(
            [
                {
                    "correct": k_ok,
                    "n": n_,
                    "accuracy": k_ok / n_ if n_ else np.nan,
                    "cp_lo": lo,
                    "cp_hi": hi,
                    "overall_supported": overall_ok,
                    "all_kinds_supported": bool(pk_df.kind_supported.all()),
                    "h2v3_supported": bool(overall_ok and pk_df.kind_supported.all()),
                }
            ]
        ),
        "exp015_h2v3_type_accuracy",
    )
    if len(prim):
        table(pd.crosstab(prim.expected, prim.got).reset_index(), "exp015_type_confusion")
    amb = tdf[tdf.true_bottleneck & ~tdf.unambiguous]
    if len(amb):
        al, ah = clopper_pearson(int(amb.correct_regime.sum()), len(amb))
        table(
            pd.DataFrame(
                [
                    {
                        "n": len(amb),
                        "regime_accuracy": amb.correct_regime.mean(),
                        "cp_lo": al,
                        "cp_hi": ah,
                        "design_label_accuracy": amb.correct_design.mean(),
                    }
                ]
            ),
            "exp015_ambiguous_vs_regime",
        )
    cb = tdf[tdf.kind.isin(["compute", "memory"])]
    if len(cb):
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for (k, ok), g in cb.groupby(["kind", "correct_regime"]):
            ax.scatter(
                g.analytic_ai,
                g.saving,
                label=f"{k}, typed {'as regime' if ok else 'otherwise'}",
                marker="o" if k == "compute" else "s",
                alpha=0.7,
                facecolors="none" if not ok else None,
            )
        ax.axvline(mb, color="k", lw=1, label=f"machine balance {mb:.0f} FLOP/B")
        ax.axvspan(mb / 3, 3 * mb, color="0.85", label="ambiguous band")
        ax.set_xscale("log")
        ax.set_xlabel("analytic arithmetic intensity (FLOP/byte)")
        ax.set_ylabel("ablation saving")
        ax.legend(fontsize=7)
        save(fig, "exp015_regime")


def exp011_posthoc_regime() -> None:
    """Exploratory: v2 EXP-011 compute/memory blocks scored against the roofline regime."""
    r = run_dir("EXP-011", "confirm")
    if not r or not (r / "device_peaks.json").exists():
        return
    pk = _peaks(r)
    mb = pk["flops"] / pk["bandwidth"]
    rows = []
    for sc in load_scenarios(r):
        T, _ = truth_of(sc, "relative", 2.0)
        cfg = sc["scenario"]
        for inj in cfg["injections"]:
            if inj["pos"] not in T or inj["kind"] not in ("compute", "memory"):
                continue
            ai = analytic_intensity(inj["kind"], cfg["B"], cfg["D"], inj["severity"])
            regime, unamb = regime_labels(inj["kind"], ai, mb)
            got = sc["per_block"][inj["pos"]]["type_full"]
            rows.append(
                {
                    "kind": inj["kind"],
                    "B": cfg["B"],
                    "regime": regime,
                    "unambiguous": unamb,
                    "got": got,
                    "correct_design": got == EXPECTED_TYPE[inj["kind"]],
                    "correct_regime": got == regime,
                }
            )
    df = pd.DataFrame(rows)
    if len(df):
        g = (
            df.groupby(["kind", "B"])
            .agg(
                n=("got", "size"),
                design_acc=("correct_design", "mean"),
                regime_acc=("correct_regime", "mean"),
                regime_memory=("regime", lambda x: (x == "memory").mean()),
            )
            .reset_index()
        )
        table(g, "exp011_posthoc_regime_by_batch")


# ------------------------------------------------------------------ EXP-016
def _exp016_rows(run: Any, skip_models: set[str] | None = None) -> list[dict[str, Any]]:
    """Injection rows rebuilt from the per-scenario JSON files (same fields as injections.csv)."""
    rows: list[dict[str, Any]] = []
    for f in sorted((run / "scenarios").glob("scenario_*.json")):
        r = json.loads(f.read_text())
        sc = r["scenario"]
        if skip_models and sc["model"] in skip_models:
            continue
        for row in r["injections"]:
            rows.append(
                {
                    "model": sc["model"],
                    "seed": sc["seed"],
                    "base_ms": r["base_ms"],
                    "clean_ms": r["clean_ms"],
                    "n_natural_flagged": len(r["natural_flagged"]),
                    **{k: v for k, v in row.items() if k != "flagged_children"},
                }
            )
    return rows


def exp016_frame(r: Any) -> pd.DataFrame:
    """EXP-016 injections.  Amendment A1-v3: if the run is a resume (config key ``resume``), the
    scenarios of the stopped run it names are added for the models the resume did not re-run."""
    import yaml

    cfg = yaml.safe_load((r / "config.yaml").read_text()) or {}
    res = cfg.get("resume")
    if not res:
        return pd.read_csv(r / "injections.csv")
    prev = r.parent / str(res["resume_of"])
    if not res.get("resume_of") or not (prev / "scenarios").is_dir():
        raise FileNotFoundError(f"EXP-016 resume: stopped run {prev} not found")
    only = set(res["only"])
    rows = _exp016_rows(prev, skip_models=only) + _exp016_rows(r)
    LOG.append(f"EXP-016 resume: {prev.name} (models other than {sorted(only)}) + {r.name}")
    return pd.DataFrame(rows)


def exp016() -> None:
    r = run_dir("EXP-016")
    if not r:
        return
    df = exp016_frame(r)
    df["true"] = df.saving >= TAU
    df["neg"] = df.saving < 0.03
    main = df[df.kind != "host_sync"]

    def cp_row(name: str, k: int, n: int, **kw: Any) -> dict[str, Any]:
        lo, hi = clopper_pearson(k, n)
        return {"quantity": name, "k": k, "n": n, "rate": k / n if n else np.nan, "cp_lo": lo, "cp_hi": hi, **kw}

    t = main[main.true]
    ng = main[main.neg]
    typ = t[t.detected & t.expected_type.notna()]
    h4 = cp_row("H4 recall (s>=0.10, excl. host_sync)", int(t.detected.sum()), len(t))
    h4["supported"] = bool(h4["rate"] >= 0.8 and h4["cp_lo"] >= 0.7) if len(t) else False
    h4b = cp_row("H4b flag rate (s<0.03, excl. host_sync)", int(ng.flagged.sum()), len(ng))
    h4b["supported"] = bool(h4b["cp_hi"] <= 0.2) if len(ng) else False
    h5 = cp_row("H5 type accuracy (detected true, expected type defined)", int((typ.type == typ.expected_type).sum()), len(typ))
    h5["supported"] = bool(h5["rate"] >= 0.7 and h5["cp_lo"] > 0.5) if len(typ) else False
    allk = df[df.true]
    rep = cp_row("recall incl. host_sync (reported)", int(allk.detected.sum()), len(allk))
    table(pd.DataFrame([h4, h4b, h5, rep]), "exp016_hypotheses")
    # comparison methods (same injections)
    comp = []
    for m, col in (("mmbd", "detected"), ("time_mean_no_ci", "time_mean_flag"), ("time_single_iter", "time_single_flag")):
        comp.append(
            {
                "method": m,
                "recall_true": t[col].mean() if len(t) else np.nan,
                "flag_rate_negatives": ng[col].mean() if len(ng) else np.nan,
            }
        )
    for m in ("rank_time", "rank_flops", "rank_traffic", "rank_params"):
        comp.append(
            {
                "method": m.replace("rank_", "") + "_top3",
                "recall_true": (t[m] <= 3).mean() if len(t) else np.nan,
                "flag_rate_negatives": (ng[m] <= 3).mean() if len(ng) else np.nan,
            }
        )
    table(pd.DataFrame(comp), "exp016_methods")
    by = (
        df.groupby(["kind"])
        .agg(
            n=("saving", "size"),
            true=("true", "sum"),
            detected_true=("detected", lambda x: x[df.loc[x.index, "true"]].sum()),
            median_saving=("saving", "median"),
        )
        .reset_index()
    )
    table(by, "exp016_by_kind")
    bm = (
        main.groupby("model")
        .agg(
            n=("saving", "size"),
            true=("true", "sum"),
            recall=("detected", lambda x: x[main.loc[x.index, "true"]].mean() if main.loc[x.index, "true"].any() else np.nan),
            natural_flagged=("n_natural_flagged", "mean"),
        )
        .reset_index()
    )
    table(bm, "exp016_by_model")
    if len(typ):
        table(pd.crosstab(typ.expected_type, typ.type).reset_index(), "exp016_type_confusion")
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, g in df.groupby("kind"):
        ax.scatter(g.saving, g.share_mean, label=k, alpha=0.7, s=14)
    lim = [min(df.saving.min(), 0), max(df.saving.max(), df.share_mean.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.axvline(TAU, color="0.6", lw=0.8)
    ax.set_xlabel("ablation saving (ground truth)")
    ax.set_ylabel("MMBD exclusive time share")
    ax.legend(fontsize=7)
    save(fig, "exp016_share_vs_saving")


# ------------------------------------------------------------------ EXP-017
def _confusion(d: pd.DataFrame) -> dict[str, float]:
    rec, eff = d.recommended.astype(bool), d.effective.astype(bool)
    tp, fp = int((rec & eff).sum()), int((rec & ~eff).sum())
    fn, tn = int((~rec & eff).sum()), int((~rec & ~eff).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": sens,
        "specificity": spec,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "balanced_accuracy": np.nanmean([sens, spec]),
    }


def exp017() -> None:
    r = run_dir("EXP-017")
    if not r:
        return
    df = pd.read_csv(r / "cells.csv")
    n_na = int(df.effective.isna().sum())
    d = df[df.effective.notna()].copy()
    d["effective"] = d.effective.astype(str).str.lower().eq("true")
    d["recommended"] = d.recommended.astype(str).str.lower().eq("true")
    rows = [{"family": f, "cells": len(g), **_confusion(g)} for f, g in d.groupby("family")]
    pooled = _confusion(d)
    rng = np.random.default_rng(0)
    idx = np.arange(len(d))
    bs = [_confusion(d.iloc[rng.choice(idx, len(idx))])["balanced_accuracy"] for _ in range(2000)]
    lo, hi = float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))
    plo, phi = clopper_pearson(pooled["tp"], pooled["tp"] + pooled["fp"])
    rows.append(
        {
            "family": "pooled",
            "cells": len(d),
            **pooled,
            "ba_ci_lo": lo,
            "ba_ci_hi": hi,
            "precision_cp_lo": plo,
            "precision_cp_hi": phi,
            "h7_supported": lo > 0.5,
            "h7b_supported": plo >= 0.7,
            "cells_without_verdict": n_na,
        }
    )
    table(pd.DataFrame(rows), "exp017_discrimination")
    table(d, "exp017_cells")


def exp012_posthoc_trial_vs_rule() -> None:
    """Exploratory: v2 EXP-012 P(effective | recommended) split by recommendation source."""
    r = run_dir("EXP-012")
    if not r:
        return
    df = pd.read_csv(r / "metrics.csv")
    df = df[df.recommended.astype(str).str.lower().eq("true") & df.verdict.isin(["effective", "ineffective", "harmful"])]
    df["source"] = np.where(df.intervention.isin(TRIAL_BACKED), "trial-backed", "rule-based")
    rows = []
    for s, g in df.groupby("source"):
        k = int((g.verdict == "effective").sum())
        lo, hi = clopper_pearson(k, len(g))
        rows.append(
            {
                "source": s,
                "effective": k,
                "recommended_cells": len(g),
                "rate": k / len(g),
                "cp_lo": lo,
                "cp_hi": hi,
                "interventions": ", ".join(sorted(g.intervention.unique())),
            }
        )
    table(pd.DataFrame(rows), "exp012_posthoc_trial_vs_rule")


def main() -> None:
    for fn in (exp015, exp011_posthoc_regime, exp016, exp017, exp012_posthoc_trial_vs_rule):
        try:
            fn()
        except Exception:
            LOG.append(f"[ERROR] {fn.__name__}: {traceback.format_exc(limit=3)}")
    (mr.OUT / "processed" / "make_results_v3.log").write_text("\n".join(LOG))
    print("\n".join(LOG))
    print(f"source={mr.SRC}  output={mr.OUT}")


if __name__ == "__main__":
    main()
