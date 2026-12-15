"""EXP-000: smoke test of every stage on CPU and CUDA."""

from __future__ import annotations

import time

import torch

from experiments.common.models import build
from experiments.common.runner import Live, Run, load_config
from torchclinic import AnalysisConfig, Doctor


def main() -> None:
    cfg = load_config("exp000_smoke.yaml")
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    with Run("EXP-000", cfg, gpu=True) as run:
        live = Live(run, total=len(devices) * 2)
        rows = []
        for dev in devices:
            for name in ("mlp", "cnn"):
                torch.manual_seed(0)
                model, mk = build(name)
                model = model.to(dev)
                g = torch.Generator().manual_seed(0)
                x = mk(32, g, dev)
                extra = [mk(32, g, dev) for _ in range(8)]
                nparams = sum(p.numel() for p in model.parameters())
                print(f"--> model={name} params={nparams:,} device={dev}")
                t0 = time.time()
                res = Doctor(model, AnalysisConfig(mode="detailed", warmup=5, iterations=30), name=name).analyze(
                    x, extra_batches=extra, batch_sizes=[8, 16, 32, 64]
                )
                res.summary()
                # a few monitored training steps
                doc = Doctor(model, name=name)
                opt = torch.optim.SGD(model.parameters(), lr=0.01)
                for _ in range(10):
                    loss = model(mk(32, g, dev)).float().pow(2).mean()
                    opt.zero_grad()
                    with doc.monitor_training(loss):
                        loss.backward()
                        opt.step()
                tr = doc.training_report()
                out = res.export_all(run.dir / f"report_{name}_{dev}")
                tr.export(run.dir / f"report_{name}_{dev}" / "training.json")
                errs = res.get("errors", [])
                rows.append(
                    {
                        "device": dev,
                        "model": name,
                        "params": nparams,
                        "seconds": time.time() - t0,
                        "stage_errors": len(errs),
                        "errors": ";".join(e["error"] for e in errs),
                        "latency_p50_ms": res["latency"]["p50"],
                        "throughput": res["throughput"]["samples_per_s"],
                        "train_peak": (res["memory"]["dynamic"].get("train_peak_allocated") or {}).get("value"),
                        "html_bytes": out["html"].stat().st_size,
                        "training_steps": tr["stability"]["steps"],
                        **{f"stage_{k}": v for k, v in res["stage_seconds"].items()},
                    }
                )
                live.step(force=True, model=name, device=dev, p50_ms=res["latency"]["p50"], stage_errors=len(errs))
                if errs:
                    print(f"[ERROR] stage errors: {errs}")
        run.write_csv("metrics.csv", rows)
        bad = [r for r in rows if r["stage_errors"]]
        if bad:
            raise RuntimeError(f"stage errors in {len(bad)} smoke runs")


if __name__ == "__main__":
    main()
