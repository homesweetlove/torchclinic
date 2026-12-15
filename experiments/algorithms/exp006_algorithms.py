"""EXP-006: own algorithms vs baselines on identical (final) data.

* MMBD vs single-metric / fixed-threshold / simple-composite on EXP-003 validation scenarios
* CEA vs sparsity-only vs random unit selection on EXP-009 pruning
* DCE: precision by evidence level + calibration of stability on EXP-003 validation
* OPR vs benefit-only vs random ordering on EXP-009 realised gains
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

from experiments.common.evalbn import dce_analysis, evaluate, load_scenarios, mcnemar, method_outputs, type_accuracy
from experiments.common.runner import RAW, Run, latest_run, load_config
from torchclinic.algorithms.confidence import calibration_table

SRC = RAW if os.environ.get("MD_ANALYSIS_SOURCE", "raw") == "raw" else None


def main() -> None:
    cfg = load_config("exp006_algorithms.yaml")
    r3 = latest_run("EXP-003", tag="validation", base=SRC)
    r9 = latest_run("EXP-009", base=SRC)
    if r3 is None:
        raise SystemExit("EXP-003 validation run not found (final data required)")
    with Run("EXP-006", {**cfg, "inputs": {"EXP-003": str(r3), "EXP-009": str(r9)}}, gpu=False) as run:
        scs = load_scenarios(r3)
        outs = [method_outputs(sc) for sc in scs]
        ev = evaluate(scs, outputs=outs)
        per = ev.pop("_per_scenario")
        rows = []
        for m, d in ev.items():
            row: dict = {"method": m}
            for k, v in d.items():
                if isinstance(v, list):
                    row[f"{k}_lo"], row[f"{k}_hi"] = v[0], v[1]
                else:
                    row[k] = v
            rows.append(row)
        run.write_csv("mmbd_vs_baselines.csv", rows)
        tests = []
        for m in ev:
            if m != "mmbd":
                t = mcnemar([r["top1"] for r in per["mmbd"]], [r["top1"] for r in per[m]])
                tests.append({"comparison": f"mmbd vs {m}", **t})
        run.write_csv("mcnemar_top1.csv", tests)
        ta = type_accuracy(scs)
        run.write_csv("type_classification.csv", ta["rows"])
        dce = dce_analysis(scs, outs)
        run.write_json("dce_by_level.json", dce["by_level"])
        cal = calibration_table([r["stability"] for r in dce["records"]], [r["correct"] for r in dce["records"]])
        run.write_json("dce_calibration.json", cal)
        summary = {
            "mmbd": ev["mmbd"],
            "type_accuracy": ta["accuracy"],
            "type_n": ta["n"],
            "dce_by_level": dce["by_level"],
            "dce_ece": cal["ece"],
        }
        if r9 is not None:
            d9 = pd.read_csv(r9 / "metrics.csv")
            prune = d9[d9.intervention.str.startswith("prune")]
            run.write_csv(
                "cea_vs_baselines.csv",
                prune.groupby("intervention")[["acc_drop_pp", "gain", "removed"]]
                .agg(["mean", "std", "count"])
                .reset_index()
                .to_dict("records")
                if len(prune)
                else [],
            )
            rec = d9[d9.recommended & d9.gain.notna()]
            opr_rows = []
            rng = np.random.default_rng(0)
            for (seed, model), g in rec.groupby(["seed", "model"]):
                if len(g) < 2:
                    continue
                pr = stats.kendalltau(-g.rec_priority, g.gain).statistic
                bo = stats.kendalltau(g.rec_benefit, g.gain).statistic
                rnd = np.nanmean([stats.kendalltau(rng.permutation(len(g)), g.gain).statistic for _ in range(200)])
                opr_rows.append(
                    {
                        "seed": seed,
                        "model": model,
                        "n_recs": len(g),
                        "kendall_opr": pr,
                        "kendall_benefit_only": bo,
                        "kendall_random_mean": rnd,
                    }
                )
            run.write_csv("opr_vs_baselines.csv", opr_rows)
            summary["opr_groups"] = len(opr_rows)
        run.write_json("summary.json", summary)
        print(
            pd.DataFrame(rows)[
                ["method", "precision", "recall", "f1", "f1_ci_lo", "f1_ci_hi", "top1", "topk_recall", "spearman_mean"]
            ].to_string()
        )
        print(f"type accuracy {ta['accuracy']:.3f} (n={ta['n']}); DCE by level: {dce['by_level']}")


if __name__ == "__main__":
    main()
