"""EXP-010: reproducibility / compatibility grid.  Only hardware-supported
conditions are run; everything else is recorded as not-run with a reason.

``--device cpu`` can run while the GPU is busy (no CUDA context is created)."""

from __future__ import annotations

import argparse
import time

import torch

from experiments.common.models import build
from experiments.common.runner import Live, Run, load_config, quick_mode
from torchclinic import AnalysisConfig, Doctor

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
MODELS = ["mlp", "cnn", "resnet18", "transformer"]


def grid(device: str) -> list[dict]:
    g = []
    for m in MODELS:
        for dt in DTYPES:
            for b in (1, 8, 64):
                g.append({"model": m, "dtype": dt, "batch": b, "hw": 64, "seed": 0})
        if m in ("cnn", "resnet18"):
            for hw in (32, 128):
                g.append({"model": m, "dtype": "float32", "batch": 8, "hw": hw, "seed": 0})
        for s in (1, 2, 3, 4):
            g.append({"model": m, "dtype": "float32", "batch": 8, "hw": 64, "seed": s})
    for c in g:
        c["device"] = device
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    cfg = load_config("exp010_reproducibility.yaml")
    conds = grid(a.device)
    if quick_mode():
        conds = conds[:6]
    iters = 10 if a.device == "cpu" else 30
    with Run("EXP-010", {**cfg, "device_run": a.device}, tag=a.device, gpu=a.device == "cuda") as run:
        live = Live(run, total=len(conds))
        rows = []
        for c in conds:
            row = dict(c)
            torch.manual_seed(c["seed"])
            try:
                kw = {"hw": c["hw"]} if c["model"] in ("resnet18",) else {}
                m, mk = build(c["model"], **kw)
                if c["model"] == "cnn" and c["hw"] != 64:
                    pass
                m = m.to(a.device).to(DTYPES[c["dtype"]])
                x = mk(c["batch"], torch.Generator().manual_seed(c["seed"]), a.device)
                if c["model"] == "cnn":
                    x = torch.randn(c["batch"], 3, c["hw"], c["hw"], generator=torch.Generator().manual_seed(c["seed"])).to(
                        a.device
                    )
                if x.is_floating_point():
                    x = x.to(DTYPES[c["dtype"]])
                t0 = time.time()
                res = Doctor(m, AnalysisConfig(warmup=3, iterations=iters, bootstrap=200, seed=c["seed"])).analyze(
                    x, trials=False, extra_batches=[x.clone() for _ in range(2)]
                )
                bn = res.get("bottlenecks", {}).get("ranking", [])
                row.update(
                    ok=not res.get("errors"),
                    stage_errors=";".join(e["stage"] + ":" + e["error"][:120] for e in res.get("errors", [])),
                    params=res["structure"]["total_params"],
                    flops=(res.get("census") or {}).get("total", {}).get("flops"),
                    latency_p50_ms=res["latency"]["p50"],
                    latency_cv=res["latency"]["cv"],
                    top5=";".join(r["layer"] for r in bn[:5]),
                    seconds=time.time() - t0,
                )
            except Exception as exc:
                row.update(ok=False, stage_errors=f"{type(exc).__name__}: {str(exc)[:200]}")
            rows.append(row)
            live.step(force=True, model=c["model"], dtype=c["dtype"], batch=c["batch"], hw=c["hw"], seed=c["seed"], ok=row["ok"])
        run.write_csv("metrics.csv", rows)


if __name__ == "__main__":
    main()
