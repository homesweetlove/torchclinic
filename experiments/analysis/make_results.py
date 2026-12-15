"""Rebuild processed results, tables (CSV + Markdown) and figures (PNG + SVG + PDF)
from raw experiment data.  Final outputs use ``results/raw`` only (successful,
non-contended runs).  ``MD_ANALYSIS_SOURCE=exploratory`` writes to
``results/exploratory/derived`` instead and never touches final outputs."""

from __future__ import annotations

import json
import os
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.common.runner import ROOT, latest_run  # noqa: E402

EXPL = os.environ.get("MD_ANALYSIS_SOURCE", "raw") != "raw"
SRC = (
    Path(os.environ["MD_ANALYSIS_BASE"])
    if EXPL and os.environ.get("MD_ANALYSIS_BASE")
    else ROOT / "results" / ("exploratory" if EXPL else "raw")
)
OUT = ROOT / "results" / "exploratory" / "derived" if EXPL else ROOT / "results"
FIG, TAB, PROC = OUT / "figures", OUT / "tables", OUT / "processed"
for d in (FIG, TAB, PROC):
    d.mkdir(parents=True, exist_ok=True)

PAL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.prop_cycle": plt.cycler(color=PAL),
    }
)
LOG: list[str] = []


def save(fig: Any, name: str) -> None:
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    LOG.append(f"figure {name}")


def table(df: pd.DataFrame, name: str, floatfmt: str = ".4g") -> None:
    df.to_csv(TAB / f"{name}.csv", index=False)
    try:
        (TAB / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=floatfmt))
    except Exception:
        (TAB / f"{name}.md").write_text(df.to_string(index=False))
    LOG.append(f"table {name}")


def ci95(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 2:
        return float("nan")
    from scipy import stats

    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def run_dir(exp: str, tag: str = "") -> Path | None:
    if not EXPL:
        return latest_run(exp, tag=tag, base=SRC)
    # exploratory check: any state, tag optional (dev dry-runs carry no split tag)
    return latest_run(exp, success_only=False, tag=tag, base=SRC) or latest_run(exp, success_only=False, base=SRC)


# ------------------------------------------------------------------ sections
def exp001(
    exp: str = "EXP-001", pre: str = "exp001", layer_models: tuple[str, ...] = ("resnet18", "transformer", "unet")
) -> None:
    r = run_dir(exp)
    if not r:
        return
    d = pd.read_csv(r / "metrics.csv")
    d = d[d.ok == True]  # noqa: E712
    g = d.groupby("model")
    t = g.agg(
        params=("params", "first"),
        macs=("macs", "first"),
        latency_p50_ms=("latency_p50_ms", "mean"),
        latency_p50_ci=("latency_p50_ms", ci95),
        latency_p99_ms=("latency_p99_ms", "mean"),
        throughput=("throughput", "mean"),
        train_step_ms=("train_step_p50_ms", "mean"),
        inference_peak_MiB=("inference_peak_bytes", lambda s: s.mean() / 2**20),
        train_peak_MiB=("train_peak_bytes", lambda s: s.mean() / 2**20),
        inference_activation_MiB=("inference_activation_peak_bytes", lambda s: s.mean() / 2**20),
        train_above_base_MiB=("train_peak_above_base_bytes", lambda s: s.mean() / 2**20),
        latency_cv_across_seeds=("latency_p50_ms", lambda s: s.std() / s.mean()),
        flops_identical_across_seeds=("flops", lambda s: s.nunique() == 1),
        seeds=("seed", "count"),
    ).reset_index()
    table(t, f"{pre}_baseline_models")
    d.to_csv(PROC / f"{pre}_metrics.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    ax[0].bar(t.model, t.latency_p50_ms, yerr=t.latency_p50_ci, capsize=3)
    ax[0].set_ylabel("forward latency p50 [ms]")
    ax[1].bar(t.model, t.train_above_base_MiB, alpha=0.5, label="fwd+bwd above base")
    ax[1].bar(t.model, t.inference_activation_MiB, label="inference activations")
    ax[1].set_ylabel("model-attributable peak [MiB]")
    ax[1].legend()
    ax[2].bar(t.model, t.macs / 1e9)
    ax[2].set_ylabel("MACs [G] per batch")
    for a in ax:
        a.tick_params(axis="x", rotation=45)
    save(fig, f"{pre}_models_latency_memory_macs")
    lm = pd.read_csv(r / "layer_metrics.csv")
    for model in layer_models:
        x = (
            lm[(lm.model == model)]
            .groupby("layer")
            .agg(t=("fwd_exclusive_ms_mean", "mean"), sd=("fwd_exclusive_ms_mean", "std"), mem=("saved_activation_bytes", "mean"))
            .dropna(subset=["t"])
        )
        x = x[x.index != "(root)"].sort_values("t", ascending=False).head(15)[::-1]
        if len(x):
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            ax[0].barh(x.index, x.t, xerr=x.sd)
            ax[0].set_xlabel("exclusive forward time [ms] (mean ± sd over seeds)")
            ax[1].barh(x.index, x.mem / 2**20, color=PAL[1])
            ax[1].set_xlabel("saved activation memory [MiB]")
            ax[1].set_yticklabels([])
            fig.suptitle(f"{model}: top layers by exclusive time")
            save(fig, f"{pre}_layers_{model}")
    gm = pd.read_csv(r / "gradient_metrics.csv")
    fig, ax = plt.subplots(figsize=(7, 3))
    data = [np.log10(gm[gm.model == m].grad_norm_median.clip(lower=1e-12)) for m in t.model]
    ax.boxplot(data, tick_labels=list(t.model))
    ax.set_ylabel("log10 median grad-norm per parameter")
    ax.tick_params(axis="x", rotation=45)
    save(fig, f"{pre}_gradient_distribution")
    act = d[["model", "act_mean_sparsity", "removable_units"]].groupby("model").mean().reset_index()
    table(act, f"{pre}_activation_summary")
    u = pd.read_csv(r / "unsupported_ops.csv") if (r / "unsupported_ops.csv").stat().st_size > 10 else pd.DataFrame()
    if len(u):
        table(u.groupby(["model", "op"])["count"].first().reset_index(), f"{pre}_unsupported_flop_ops")


def exp002() -> None:
    r = run_dir("EXP-002")
    if not r:
        return
    d = pd.read_csv(r / "metrics.csv")
    d.to_csv(PROC / "exp002_metrics.csv", index=False)
    t = (
        d.groupby(["model", "tool"])
        .agg(
            ok=("ok", "all"),
            params=("params", "first"),
            macs=("macs", "first"),
            latency_ms=("latency_ms", "mean"),
            ref_latency_ms=("ref_latency_ms", "mean"),
            latency_rel_err=("latency_rel_err", "mean"),
            wall_s=("tool_wall_s", "mean"),
            error=("error", "first"),
        )
        .reset_index()
    )
    t["macs_rel_to_median"] = t.groupby("model").macs.transform(lambda s: s / s.median() - 1)
    for c in ("params", "macs", "latency_ms", "latency_rel_err", "macs_rel_to_median"):
        t[c] = t[c].astype(object).where(t[c].notna(), "N/A")
    table(t, "exp002_tool_comparison")
    table(pd.read_csv(r / "feature_matrix_documented.csv"), "exp002_feature_matrix_documented")
    w = d.groupby(["tool"]).tool_wall_s.median()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(w.index, w.values)
    ax.set_yscale("log")
    ax.set_ylabel("median tool wall time per model [s]")
    ax.tick_params(axis="x", rotation=30)
    save(fig, "exp002_tool_wall_time")


def exp003_006_007() -> None:
    r6 = run_dir("EXP-006")
    if r6:
        m = pd.read_csv(r6 / "mmbd_vs_baselines.csv")
        table(m, "exp006_mmbd_vs_baselines")
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        ax[0].bar(m.method, m.f1, yerr=[m.f1 - m.f1_ci_lo, m.f1_ci_hi - m.f1], capsize=3)
        ax[0].set_ylabel("F1 of flagged bottleneck set (95% bootstrap CI)")
        x = np.arange(len(m))
        ax[1].bar(x - 0.2, m.top1, 0.4, label="top-1")
        ax[1].bar(x + 0.2, m.topk_recall, 0.4, label="top-3 recall")
        ax[1].set_xticks(x, m.method)
        ax[1].legend()
        for a in ax:
            a.tick_params(axis="x", rotation=45)
        fig.suptitle("EXP-003 validation scenarios: bottleneck detection")
        save(fig, "exp006_mmbd_vs_baselines")
        tc = pd.read_csv(r6 / "type_classification.csv")
        if len(tc):
            cm = pd.crosstab(tc.expected, tc.got)
            table(cm.reset_index(), "exp006_type_confusion")
            fig, ax = plt.subplots(figsize=(4.5, 3.6))
            ax.imshow(cm.values, cmap="Blues")
            ax.set_xticks(range(cm.shape[1]), cm.columns, rotation=45)
            ax.set_yticks(range(cm.shape[0]), cm.index)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, cm.values[i, j], ha="center", va="center")
            ax.set_xlabel("MMBD type")
            ax.set_ylabel("injected type")
            ax.grid(False)
            save(fig, "exp006_type_confusion")
        lv = json.loads((r6 / "dce_by_level.json").read_text())
        table(pd.DataFrame([{"level": k, **v} for k, v in lv.items()]), "exp006_dce_precision_by_level")
        cal = json.loads((r6 / "dce_calibration.json").read_text())
        if cal["bins"]:
            b = pd.DataFrame(cal["bins"])
            fig, ax = plt.subplots(figsize=(3.6, 3.4))
            ax.plot([0, 1], [0, 1], "--", color="grey")
            ax.plot(b.mean_stability, b.accuracy, "o-")
            ax.set_xlabel("bootstrap stability")
            ax.set_ylabel("fraction truly bottleneck")
            ax.set_title(f"DCE reliability (ECE={cal['ece']:.3f})")
            save(fig, "exp006_dce_reliability")
        if (r6 / "mcnemar_top1.csv").exists():
            from experiments.common.evalbn import holm

            mc = pd.read_csv(r6 / "mcnemar_top1.csv")
            mc["p_holm"] = holm(mc.p_value.tolist())
            table(mc, "exp006_mcnemar_top1")
        for f, n in (("cea_vs_baselines.csv", "exp006_cea_vs_baselines"), ("opr_vs_baselines.csv", "exp006_opr_vs_baselines")):
            if (r6 / f).exists() and (r6 / f).stat().st_size > 5:
                table(pd.read_csv(r6 / f), n)
    r7 = run_dir("EXP-007")
    if r7:
        a = pd.read_csv(r7 / "mmbd_ablation.csv")
        table(a, "exp007_mmbd_ablation")
        v = a[a.f1.notna()]
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.bar(v.variant, v.f1)
        ax.set_ylabel("F1 (EXP-003 validation)")
        ax.tick_params(axis="x", rotation=30)
        save(fig, "exp007_ablation_f1")
        if (r7 / "opr_ablation.csv").exists() and (r7 / "opr_ablation.csv").stat().st_size > 5:
            table(pd.read_csv(r7 / "opr_ablation.csv"), "exp007_opr_ablation")
    r3 = run_dir("EXP-003", "validation")
    if r3:
        d = pd.read_csv(r3 / "metrics.csv")
        table(d, "exp003_validation_scenarios")
        ru = r3 / "resource_usage.csv"
        if ru.exists():
            u = pd.read_csv(ru, na_values=["N/A"])
            fig, ax = plt.subplots(figsize=(8, 2.8))
            ax.plot(u.t, u.gpu_util_pct, label="GPU util [%]")
            ax2 = ax.twinx()
            ax2.plot(u.t, u.torch_alloc / 2**20, color=PAL[1], label="torch allocated [MiB]")
            ax.set_xlabel("time [s]")
            ax.set_ylabel("GPU util [%]")
            ax2.set_ylabel("allocated [MiB]")
            fig.legend(loc="upper right")
            save(fig, "exp003_resource_trend")


def exp004() -> None:
    r = run_dir("EXP-004", "validation")
    if not r:
        return
    d = pd.read_csv(r / "metrics.csv")
    d.to_csv(PROC / "exp004_metrics.csv", index=False)
    n = d[d.condition == "n_samples"]
    t = (
        n.groupby(["arch", "act", "method", "value"])
        .agg(
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            f1_ci=("f1", ci95),
            fpr=("fpr", "mean"),
            fnr=("fnr", "mean"),
            decoy_fp=("decoy_fp", "mean"),
        )
        .reset_index()
    )
    table(t, "exp004_detection_by_samples")
    o = d[d.condition.isin(["input_shift", "input_order", "batch_size"])]
    table(
        o.groupby(["arch", "act", "condition", "value", "method"])[
            ["precision", "recall", "f1", "fpr", "design_effect", "effective_samples"]
        ]
        .mean()
        .reset_index(),
        "exp004_detection_by_condition",
    )
    c = d[d.condition == "consistency_halves"].groupby(["arch", "act"]).jaccard.agg(["mean", "min", "count"]).reset_index()
    table(c, "exp004_consistency")
    groups = list(t.groupby(["arch", "act"]))
    fig, ax = plt.subplots(1, len(groups), figsize=(3.2 * len(groups), 3), sharey=True)
    ax = np.atleast_1d(ax)
    for a, ((arch, act), g) in zip(ax, groups):
        for k, (meth, gg) in enumerate(g.groupby("method")):
            gg = gg.sort_values("value")
            a.errorbar(gg.value, gg.f1, yerr=gg.f1_ci, marker="o", label=meth, color=PAL[k], capsize=2)
        a.set_xscale("log")
        a.set_title(f"{arch}/{act}")
        a.set_xlabel("analysed samples")
    ax[0].set_ylabel("F1 (injected inactive units)")
    ax[-1].legend(fontsize=7)
    save(fig, "exp004_f1_vs_samples")
    fig, ax = plt.subplots(figsize=(6, 3))
    fp = n[n.value == n.value.max()].groupby(["act", "method"]).fpr.mean().unstack()
    fp.plot.bar(ax=ax)
    ax.set_ylabel("false-positive rate")
    save(fig, "exp004_fpr")
    if (r / "redundancy_metrics.csv").exists():
        rr = pd.read_csv(r / "redundancy_metrics.csv")
        table(
            rr.groupby(["arch", "act", "condition"])[["pairs_recall", "false_redundant"]].mean().reset_index(),
            "exp004_redundancy",
        )


def exp005() -> None:
    r = run_dir("EXP-005")
    if not r:
        return
    d = pd.read_csv(r / "metrics.csv")
    rows = []
    for det in ("fixed", "adaptive"):
        pos = d[~d.scenario.isin(["normal", "deep_normal"]) & d.occurred]
        neg = d[d.scenario.isin(["normal", "deep_normal"])]
        tp = int(pos[f"{det}_detected"].sum())
        fn = len(pos) - tp
        fp = int((neg[f"{det}_alarms_total"] > 0).sum())
        p = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / len(pos) if len(pos) else float("nan")
        rows.append(
            {
                "detector": det,
                "positives": len(pos),
                "negatives": len(neg),
                "tp": tp,
                "fn": fn,
                "fp_runs": fp,
                "precision": p,
                "recall": rec,
                "f1": 2 * p * rec / (p + rec) if p + rec else 0.0,
                "fpr": fp / len(neg) if len(neg) else float("nan"),
                "median_delay_steps": float(pos[f"{det}_delay"].median()),
                "pre_onset_alarm_runs": int((pos[f"{det}_pre_onset_alarms"] > 0).sum()),
            }
        )
    table(pd.DataFrame(rows), "exp005_detector_summary")
    s = (
        d.groupby("scenario")
        .agg(
            occurred=("occurred", "mean"),
            fixed=("fixed_detected", "mean"),
            adaptive=("adaptive_detected", "mean"),
            fixed_delay=("fixed_delay", "median"),
            adaptive_delay=("adaptive_delay", "median"),
            fixed_alarm_runs=("fixed_alarms_total", lambda x: (x > 0).mean()),
            adaptive_alarm_runs=("adaptive_alarms_total", lambda x: (x > 0).mean()),
            observe_ms=("observe_ms_mean", "mean"),
        )
        .reset_index()
    )
    table(s, "exp005_by_scenario")
    fig, ax = plt.subplots(figsize=(8, 3))
    x = np.arange(len(s))
    ax.bar(x - 0.2, s.fixed, 0.4, label="fixed thresholds")
    ax.bar(x + 0.2, s.adaptive, 0.4, label="adaptive (TorchClinic)")
    ax.set_xticks(x, s.scenario, rotation=30)
    ax.set_ylabel("fraction of runs detected / alarmed")
    ax.legend()
    save(fig, "exp005_detection_by_scenario")


def exp008(exp: str = "EXP-008", pre: str = "exp008") -> None:
    r = run_dir(exp)
    if not r:
        return
    d = pd.read_csv(r / "metrics.csv")
    t = (
        d.groupby(["model", "condition"])
        .agg(
            median_ms=("median_ms", "mean"),
            overhead=("overhead_ratio", "mean"),
            overhead_ci=("overhead_ratio", ci95),
            peak_MiB=("peak_bytes", lambda s: s.mean() / 2**20),
            sum_excl_over_root=("sum_exclusive_over_root", "mean"),
        )
        .reset_index()
    )
    table(t, f"{pre}_overhead")
    table(pd.read_csv(r / "analysis_cost.csv").groupby("model").mean(numeric_only=True).reset_index(), f"{pre}_analysis_cost")
    p = t[~t.condition.isin(["none", "train_none"])].pivot(index="model", columns="condition", values="overhead")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    p.plot.bar(ax=ax)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylabel("relative overhead vs uninstrumented")
    ax.legend(fontsize=7, ncol=2)
    save(fig, f"{pre}_overhead")


def exp009() -> None:
    r = run_dir("EXP-009")
    if not r:
        return
    d = pd.read_csv(r / "metrics.csv")
    t = (
        d.groupby(["model", "intervention", "metric"])
        .agg(
            recommended=("recommended", "mean"),
            gain=("gain", "mean"),
            gain_ci=("gain", ci95),
            acc_drop_pp=("acc_drop_pp", "mean"),
            verdicts=("verdict", lambda s: ",".join(sorted(set(s)))),
            n=("seed", "count"),
        )
        .reset_index()
    )
    table(t, "exp009_recommendation_validation")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    lab = t.model + ":" + t.intervention
    ax.bar(lab, t.gain, yerr=t.gain_ci, capsize=2, color=[PAL[0] if g >= 0.05 else PAL[3] for g in t.gain.fillna(0)])
    ax.axhline(0.05, ls="--", color="grey", lw=0.8)
    ax.set_ylabel("realised gain (relative)")
    ax.tick_params(axis="x", rotation=70)
    save(fig, "exp009_realised_gain")


def exp010() -> None:
    frames = []
    for tag in ("cpu", "cuda"):
        r = run_dir("EXP-010", tag)
        if r:
            frames.append(pd.read_csv(r / "metrics.csv"))
    if not frames:
        return
    d = pd.concat(frames)
    d.to_csv(PROC / "exp010_metrics.csv", index=False)
    t = d.groupby(["device", "model", "dtype"]).agg(runs=("ok", "count"), ok=("ok", "sum")).reset_index()
    table(t, "exp010_compatibility")
    s = d[(d.dtype == "float32") & (d.batch == 8) & (d.hw == 64)]
    rep = (
        s.groupby(["device", "model"])
        .agg(
            seeds=("seed", "nunique"),
            flops_unique=("flops", "nunique"),
            params_unique=("params", "nunique"),
            latency_cv_across_seeds=("latency_p50_ms", lambda x: x.std() / x.mean()),
        )
        .reset_index()
    )
    table(rep, "exp010_reproducibility")
    fails = d[d.ok != True][["device", "model", "dtype", "batch", "hw", "stage_errors"]]  # noqa: E712
    table(fails, "exp010_failures")


def main() -> None:
    for fn in (exp001, exp002, exp003_006_007, exp004, exp005, exp008, exp009, exp010):
        try:
            fn()
        except Exception:
            LOG.append(f"[ERROR] {fn.__name__}: {traceback.format_exc(limit=3)}")
    (OUT / "processed" / "make_results.log").write_text("\n".join(LOG))
    print("\n".join(LOG))
    print(f"source={SRC}  output={OUT}")


if __name__ == "__main__":
    main()
