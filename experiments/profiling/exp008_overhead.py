"""EXP-008: runtime / memory overhead of each TorchClinic component and the
timing distortion caused by per-layer synchronisation."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch

from experiments.common.models import build, model_spec
from experiments.common.runner import Live, Run, load_config, quick_mode
from torchclinic import AnalysisConfig, Doctor
from torchclinic.analyzers.activation import ActivationAnalyzer
from torchclinic.analyzers.gradient import TrainingMonitor
from torchclinic.profilers.census import OpCensus, _Mode
from torchclinic.profilers.resource import ResourceMonitor
from torchclinic.profilers.timing import LayerTimer

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS = ["mlp", "resnet18", "mobilenet_v3_small", "transformer", "lstm"]


def _sync() -> None:
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def timed(fn: Any, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    _sync()
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def peak(fn: Any) -> int | None:
    if DEV.type != "cuda":
        return None
    _sync()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    _sync()
    return int(torch.cuda.max_memory_allocated() - base)


def conditions(m: torch.nn.Module, x: Any, warmup: int, iters: int) -> dict[str, dict[str, Any]]:
    res: dict[str, dict[str, Any]] = {}

    def fwd() -> None:
        with torch.inference_mode():
            m(x)

    res["none"] = {"times": timed(fwd, warmup, iters), "peak": peak(fwd)}
    for label, kw in (("layer_timer", {}), ("layer_timer_sync_each_layer", {"sync_each_layer": True})):
        t = LayerTimer(m, DEV, **kw)
        t.attach()
        try:
            times = []
            for i in range(warmup + iters):
                t.begin_iteration()
                t0 = time.perf_counter()
                fwd()
                t.end_iteration()  # includes the one synchronisation the method needs
                if i >= warmup:
                    times.append((time.perf_counter() - t0) * 1e3)
            names, inc = t.matrix("inclusive")
            _, exc = t.matrix("exclusive")
            root = inc[:, names.index("(root)")]
            res[label] = {
                "times": times,
                "peak": None,
                "root_event_ms": float(np.median(root[warmup:])),
                "sum_exclusive_over_root": float(np.median(exc[warmup:].sum(1) / root[warmup:])),
            }
        finally:
            t.detach()
    c = OpCensus(m)
    handles = []
    for _, mod in c.modules:
        handles.append(mod.register_forward_pre_hook(c._pre))
        handles.append(mod.register_forward_hook(c._post))

    def census_fwd() -> None:
        with _Mode(c), torch.no_grad():
            m(x)

    res["census"] = {"times": timed(census_fwd, 2, max(5, iters // 10)), "peak": None}
    for h in handles:
        h.remove()
    a = ActivationAnalyzer(m, AnalysisConfig(), DEV)
    t_act = []
    for i in range(warmup + iters // 2):
        t0 = time.perf_counter()
        a.observe([x])
        _sync()
        if i >= warmup:
            t_act.append((time.perf_counter() - t0) * 1e3)
    res["activation_hooks"] = {"times": t_act, "peak": None}
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if DEV.type == "cuda" else [])
    with profile(activities=acts):
        res["torch_profiler"] = {"times": timed(fwd, 3, max(10, iters // 4)), "peak": None}
    return res


def train_conditions(m: torch.nn.Module, x: Any, warmup: int, iters: int) -> dict[str, dict[str, Any]]:
    opt = torch.optim.SGD(m.parameters(), lr=1e-4)

    def loss_of() -> torch.Tensor:
        out = m(x)
        return out.float().pow(2).mean()

    def plain() -> None:
        loss = loss_of()
        opt.zero_grad()
        loss.backward()
        opt.step()

    res = {"train_none": {"times": timed(plain, warmup, iters), "peak": peak(plain)}}
    for every in (1, 10):
        mon = TrainingMonitor(m, update_every=every, track_histograms=False)

        def mstep(mon: TrainingMonitor = mon) -> None:
            loss = loss_of()
            opt.zero_grad()
            with mon.step(loss):
                loss.backward()
                opt.step()

        res[f"train_monitor_every{every}"] = {"times": timed(mstep, warmup, iters), "peak": peak(mstep)}
    return res


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="exp008_overhead.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seeds = cfg["seeds"][:1] if quick_mode() else cfg["seeds"]
    cc = cfg["controlled_variables"]
    iters = 20 if quick_mode() else cc["iterations"]
    specs = cfg.get("models", MODELS)
    if quick_mode() and "quick_models" in cfg:
        specs = cfg["quick_models"]
    with Run(cfg.get("id", "EXP-008"), cfg, gpu=DEV.type == "cuda") as run:
        live = Live(run, total=len(specs) * len(seeds))
        rows, misc = [], []
        for spec in specs:
            name, builder, bkw = model_spec(spec)
            bs = spec.get("batch", cc["batch"]) if isinstance(spec, dict) else cc["batch"]
            for seed in seeds:
                torch.manual_seed(seed)
                m, mk = build(builder, **bkw)
                m = m.to(DEV)
                x = mk(bs, torch.Generator().manual_seed(seed), DEV)
                m.eval()
                mon = ResourceMonitor(interval=0.2).start()
                res = conditions(m, x, cc["warmup"], iters)
                m.train()
                res.update(train_conditions(m, x, cc["warmup"], max(10, iters // 2)))
                samples = mon.stop()
                base_f = float(np.median(res["none"]["times"]))
                base_t = float(np.median(res["train_none"]["times"]))
                for cond, r in res.items():
                    med = float(np.median(r["times"]))
                    base = base_t if cond.startswith("train") else base_f
                    rows.append(
                        {
                            "model": name,
                            "seed": seed,
                            "condition": cond,
                            "median_ms": med,
                            "p95_ms": float(np.percentile(r["times"], 95)),
                            "n": len(r["times"]),
                            "overhead_ratio": med / base - 1,
                            "throughput": bs / (med / 1e3),
                            "peak_bytes": r.get("peak"),
                            "root_event_ms": r.get("root_event_ms"),
                            "sum_exclusive_over_root": r.get("sum_exclusive_over_root"),
                        }
                    )
                # full analysis wall time and report sizes
                m.eval()
                t0 = time.perf_counter()
                result = Doctor(m, AnalysisConfig(warmup=cc["warmup"], iterations=iters)).analyze(x)
                wall = time.perf_counter() - t0
                d = run.dir / "reports" / f"{name}_s{seed}"
                paths = result.export_all(d)
                summ = ResourceMonitor.summarize(samples)
                misc.append(
                    {
                        "model": name,
                        "seed": seed,
                        "full_analysis_s": wall,
                        **{f"stage_{k}_s": v for k, v in result["stage_seconds"].items()},
                        **{f"report_{k}_bytes": p.stat().st_size for k, p in paths.items()},
                        "proc_cpu_pct_mean": summ["proc_cpu_pct"]["mean"],
                        "gpu_util_mean": summ["gpu_util_pct"]["mean"],
                    }
                )
                live.step(
                    force=True,
                    model=name,
                    seed=seed,
                    fwd_ms=base_f,
                    timer_ovh=[r["overhead_ratio"] for r in rows if r["model"] == name and r["condition"] == "layer_timer"][-1],
                    full_s=wall,
                )
                del m
        run.write_csv("metrics.csv", rows)
        run.write_csv("analysis_cost.csv", misc)
        (run.dir / "notes.json").write_text(json.dumps({"timing": "host wall-clock with synchronisation after each iteration"}))


if __name__ == "__main__":
    main()
