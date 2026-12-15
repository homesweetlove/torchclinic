"""EXP-001: baseline analysis of seven reference models (5 seeds, CUDA)."""

from __future__ import annotations

import gc
import time

import torch

from experiments.common.models import MODELS, build, model_spec
from experiments.common.runner import Live, Run, load_config, quick_mode
from torchclinic import AnalysisConfig, Doctor


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="exp001_baseline.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seeds = cfg["seeds"][:2] if quick_mode() else cfg["seeds"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cc = cfg["controlled_variables"]
    specs = cfg.get("models", MODELS)
    if quick_mode() and "quick_models" in cfg:
        specs = cfg["quick_models"]
    with Run(cfg.get("id", "EXP-001"), cfg, gpu=torch.cuda.is_available()) as run:
        live = Live(run, total=len(specs) * len(seeds))
        rows, layer_rows, grad_rows, unsupported = [], [], [], []
        for spec in specs:
            name, builder, bkw = model_spec(spec)
            bs = spec.get("batch", cc["batch_size"]) if isinstance(spec, dict) else cc["batch_size"]
            sizes = [b for b in cfg.get("batch_sizes", [8, 16, 32, 64]) if b <= 4 * bs]
            for seed in seeds:
                torch.manual_seed(seed)
                model, mk = build(builder, **bkw)
                model = model.to(dev)
                g = torch.Generator().manual_seed(seed)
                x = mk(bs, g, dev)
                extra = [mk(bs, g, dev) for _ in range(cfg.get("extra_batches", 15))]
                nparams = sum(p.numel() for p in model.parameters())
                t0 = time.time()
                try:
                    res = Doctor(
                        model,
                        AnalysisConfig(warmup=cc["warmup"], iterations=cc["iterations"], seed=seed, backward_timing=True),
                        name=name,
                    ).analyze(x, extra_batches=extra, batch_sizes=sizes)
                except Exception as exc:  # recorded, continue
                    rows.append({"model": name, "seed": seed, "ok": False, "error": repr(exc)})
                    live.step(force=True, model=name, seed=seed, status="FAILED")
                    continue
                # gradient statistics from real SGD steps on synthetic targets
                doc = Doctor(model, name=name)
                opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
                for _step in range(cc["train_steps_for_gradients"]):
                    out = model(mk(bs, g, dev))
                    loss = torch.nn.functional.cross_entropy(
                        out.flatten(2).mean(-1) if out.dim() > 2 else out,
                        torch.randint(0, out.shape[1], (out.shape[0],), generator=g).to(dev),
                    )
                    opt.zero_grad()
                    with doc.monitor_training(loss):
                        loss.backward()
                        opt.step()
                st = doc.training_report()["stability"]
                for lname, norms in st["grad_norms"].items():
                    vals = [v for v in norms if v is not None]
                    if vals:
                        grad_rows.append(
                            {
                                "model": name,
                                "seed": seed,
                                "param": lname,
                                "grad_norm_first": vals[0],
                                "grad_norm_last": vals[-1],
                                "grad_norm_median": float(torch.tensor(vals).median()),
                                "update_ratio_median": float(
                                    torch.tensor(
                                        [u for u in st["update_ratios"][lname] if u is not None] or [float("nan")]
                                    ).median()
                                ),
                            }
                        )
                cen = res.get("census") or {}
                tot = cen.get("total", {})
                mem = res.get("memory") or {}
                dyn = mem.get("dynamic") or {}
                lat = res["latency"]
                bn = res["bottlenecks"]["ranking"][0] if res.get("bottlenecks") else {}
                acts = res.get("activations", {}).get("layers", {})
                rows.append(
                    {
                        "model": name,
                        "seed": seed,
                        "ok": not res.get("errors"),
                        "params": nparams,
                        "flops": tot.get("flops"),
                        "macs": (tot.get("flops") or 0) / 2,
                        "flops_pointwise": tot.get("flops_pointwise"),
                        "saved_activation_bytes": tot.get("saved_bytes"),
                        "latency_p50_ms": lat["p50"],
                        "latency_p95_ms": lat["p95"],
                        "latency_p99_ms": lat["p99"],
                        "latency_mean_ms": lat["mean"],
                        "latency_std_ms": lat["std"],
                        "throughput": res["throughput"]["samples_per_s"],
                        "train_step_p50_ms": res.get("latency_train", {}).get("p50"),
                        "inference_peak_bytes": (dyn.get("inference_peak_allocated") or {}).get("value"),
                        "train_peak_bytes": (dyn.get("train_peak_allocated") or {}).get("value"),
                        "inference_activation_peak_bytes": (dyn.get("inference_activation_peak") or {}).get("value"),
                        "train_peak_above_base_bytes": (dyn.get("train_peak_above_base") or {}).get("value"),
                        "param_bytes": ((mem.get("static") or {}).get("parameters") or {}).get("value"),
                        "bytes_per_sample": ((mem.get("batch_scaling") or {}).get("fit") or {}).get("bytes_per_sample"),
                        "hook_overhead": (res.get("hook_overhead") or {}).get("overhead_ratio"),
                        "top_layer": bn.get("layer"),
                        "top_share": bn.get("share_mean"),
                        "top_type": bn.get("type"),
                        "n_flagged": len((res.get("bottlenecks") or {}).get("flagged", [])),
                        "act_layers": len(acts),
                        "act_mean_sparsity": (sum(a.get("sparsity", 0) for a in acts.values()) / len(acts)) if acts else None,
                        "removable_units": sum(len(a.get("removable_units", [])) for a in acts.values()),
                        "n_recommendations": len(res["recommendations"]),
                        "stage_errors": len(res.get("errors", [])),
                        "stage_error_detail": ";".join(e["stage"] + ":" + e["error"][:150] for e in res.get("errors", [])),
                        "analysis_s": time.time() - t0,
                        "grad_events": sum(sum(v.values()) for v in st["event_counts"].values()),
                    }
                )
                for k, v in cen.get("unsupported_ops", {}).items():
                    unsupported.append({"model": name, "seed": seed, "op": k, "count": v})
                for r in res.layer_table():
                    layer_rows.append({"model": name, "seed": seed, **r})
                if seed == seeds[0]:
                    res.export_all(run.dir / f"report_{name}")
                live.step(
                    force=True,
                    model=name,
                    seed=seed,
                    params=nparams,
                    p50_ms=lat["p50"],
                    throughput=res["throughput"]["samples_per_s"],
                    top=bn.get("layer"),
                )
                del model, res, doc, opt, x, extra, out, loss
                gc.collect()
                torch.cuda.empty_cache()
        run.write_csv("metrics.csv", rows)
        run.write_csv("layer_metrics.csv", layer_rows)
        run.write_csv("gradient_metrics.csv", grad_rows)
        run.write_csv("unsupported_ops.csv", unsupported)


if __name__ == "__main__":
    main()
