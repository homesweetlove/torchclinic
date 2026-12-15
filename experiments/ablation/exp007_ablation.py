"""EXP-007: remove one MMBD / OPR component at a time and re-evaluate on the
same final data (paired bootstrap difference vs the full method)."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from experiments.common.evalbn import evaluate, load_scenarios, method_outputs, type_accuracy
from experiments.common.runner import RAW, Run, latest_run, load_config
from torchclinic.algorithms.priority import pareto_fronts

SRC = RAW if os.environ.get("MD_ANALYSIS_SOURCE", "raw") == "raw" else None
VARIANTS = {
    "full": "mmbd",
    "no_timing(FLOPs location)": "flops_only",
    "no_repeats(single iteration)": "time_single_iter",
    "no_confidence(mean>=tau)": "time_mean_no_ci",
    "no_timing_no_flops(params)": "params_only",
}


def paired_diff(per: dict, a: str, b: str, key: str, n_boot: int = 2000) -> list[float]:
    rng = np.random.default_rng(1)
    if key == "f1":

        def f1(rows: list, idx: np.ndarray) -> float:
            tp = sum(rows[i]["tp"] for i in idx)
            fp = sum(rows[i]["fp"] for i in idx)
            fn = sum(rows[i]["fn"] for i in idx)
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            return 2 * p * r / (p + r) if p + r else 0.0

        n = len(per[a])
        d = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            d.append(f1(per[b], idx) - f1(per[a], idx))
    else:
        x = np.array([r[key] for r in per[a]], float)
        y = np.array([r[key] for r in per[b]], float)
        ok = ~np.isnan(x) & ~np.isnan(y)
        x, y = x[ok], y[ok]
        d = [np.mean(y[i] - x[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(n_boot))]
    return [float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main() -> None:
    cfg = load_config("exp007_ablation.yaml")
    r3 = latest_run("EXP-003", tag="validation", base=SRC)
    r9 = latest_run("EXP-009", base=SRC)
    if r3 is None:
        raise SystemExit("EXP-003 validation run not found (final data required)")
    with Run("EXP-007", {**cfg, "inputs": {"EXP-003": str(r3), "EXP-009": str(r9)}}, gpu=False) as run:
        scs = load_scenarios(r3)
        outs = [method_outputs(sc) for sc in scs]
        ev = evaluate(scs, outputs=outs)
        per = ev.pop("_per_scenario")
        rows = []
        for name, m in VARIANTS.items():
            row = {
                "variant": name,
                "f1": ev[m]["f1"],
                "precision": ev[m]["precision"],
                "recall": ev[m]["recall"],
                "top1": ev[m]["top1"],
                "spearman": ev[m]["spearman_mean"],
            }
            if m != "mmbd":
                for key in ("f1", "top1", "spearman"):
                    d = paired_diff(per, "mmbd", m, key)
                    row[f"delta_{key}"] = d[0]
                    row[f"delta_{key}_ci"] = f"{d[1]:.3f}..{d[2]:.3f}"
            rows.append(row)
        for key, label in (("type_full", "full"), ("type_no_memory", "no_memory_metrics"), ("type_no_host", "no_host_time")):
            ta = type_accuracy(scs, key)
            rows.append({"variant": f"type:{label}", "type_accuracy": ta["accuracy"], "type_n": ta["n"]})
        run.write_csv("mmbd_ablation.csv", rows)
        if r9 is not None:
            import json

            opr = []
            for f in sorted(r9.glob("recs_*.json")):
                recs = json.loads(f.read_text())
                if len(recs) < 2:
                    continue
                full = [r["title"] for r in recs]
                no_ev = [dict(r, evidence="moderate") for r in recs]
                fr = pareto_fronts(no_ev)
                order_noev = [no_ev[i]["title"] for front in fr for i in sorted(front, key=lambda i: -no_ev[i]["benefit"])]
                order_benefit = [r["title"] for r in sorted(recs, key=lambda r: -r["benefit"])]
                opr.append(
                    {
                        "file": f.name,
                        "n": len(recs),
                        "changed_without_evidence": full != order_noev,
                        "changed_without_risk_effort": full != order_benefit,
                        "top1_full": full[0],
                        "top1_no_evidence": order_noev[0],
                        "top1_benefit_only": order_benefit[0],
                    }
                )
            run.write_csv("opr_ablation.csv", opr)
        print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
