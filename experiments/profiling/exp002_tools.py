"""EXP-002: shared-functionality comparison with existing tools under identical
conditions.  Unsupported features are recorded as N/A (never 0); tools that
crash are recorded as failed with the error message."""

from __future__ import annotations

import copy
import importlib.metadata as md
import time
from typing import Any

import numpy as np
import torch
import torch.utils.benchmark as tb

from experiments.common.models import MODELS, build
from experiments.common.runner import Live, Run, load_config, quick_mode
from torchclinic.profilers.census import OpCensus
from torchclinic.profilers.timing import measure_latency

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _ver(pkg: str) -> str:
    try:
        return md.version(pkg)
    except Exception:
        return "not installed"


def ref_latency(m: torch.nn.Module, x: Any) -> float:
    with torch.inference_mode():
        t = tb.Timer(stmt="m(x)", globals={"m": m, "x": x}).blocked_autorange(min_run_time=1.0)
    return float(t.median * 1e3)


def tool_torchclinic(m: torch.nn.Module, x: Any) -> dict[str, Any]:
    c = OpCensus(m)
    c.run(x, saved_activations=False)
    s = c.summary()
    lat = measure_latency(m, x, DEV, 10, 100)
    return {
        "params": sum(p.numel() for p in m.parameters()),
        "macs": s["total"]["flops"] / 2,
        "latency_ms": lat["p50"],
        "notes": f"unsupported FLOP ops: {sorted(s['unsupported_ops'])}",
    }


def tool_torch_profiler(m: torch.nn.Module, x: Any) -> dict[str, Any]:
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if DEV.type == "cuda" else [])
    with torch.inference_mode():
        for _ in range(5):
            m(x)
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        times = []
        with profile(activities=acts, with_flops=True) as prof:
            for _ in range(20):
                t0 = time.perf_counter()
                m(x)
                if DEV.type == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
    flops = sum(e.flops for e in prof.key_averages() if e.flops) / 20
    return {
        "params": None,
        "macs": flops / 2 if flops else None,
        "latency_ms": float(np.median(times)),
        "notes": "latency measured while profiling (includes profiler overhead); FLOPs only for ops with formulas",
    }


def tool_torchinfo(m: torch.nn.Module, x: Any) -> dict[str, Any]:
    from torchinfo import summary

    s = summary(m, input_data=[x], verbose=0, device=DEV)
    return {"params": s.total_params, "macs": s.total_mult_adds, "latency_ms": None, "notes": ""}


def tool_thop(m: torch.nn.Module, x: Any) -> dict[str, Any]:
    from thop import profile

    mc = copy.deepcopy(m)
    macs, params = profile(mc, inputs=(x,), verbose=False)
    return {"params": int(params), "macs": float(macs), "latency_ms": None, "notes": "run on a deep copy (thop adds buffers)"}


def tool_fvcore(m: torch.nn.Module, x: Any) -> dict[str, Any]:
    from fvcore.nn import FlopCountAnalysis, parameter_count

    f = FlopCountAnalysis(m, x)
    f.unsupported_ops_warnings(False)
    f.uncalled_modules_warnings(False)
    total = f.total()  # fvcore counts one fused multiply-add as one "flop"
    return {
        "params": int(parameter_count(m)[""]),
        "macs": float(total),
        "latency_ms": None,
        "notes": f"unsupported: {sorted(f.unsupported_ops())[:8]}",
    }


def tool_deepspeed(m: torch.nn.Module, x: Any) -> dict[str, Any]:
    from deepspeed.profiling.flops_profiler import get_model_profile

    flops, macs, params = get_model_profile(m, args=[x], print_profile=False, detailed=False, as_string=False, warm_up=2)
    return {"params": int(params), "macs": float(macs), "latency_ms": None, "notes": ""}


TOOLS = {
    "torchclinic": tool_torchclinic,
    "torch_profiler": tool_torch_profiler,
    "torchinfo": tool_torchinfo,
    "thop": tool_thop,
    "fvcore": tool_fvcore,
    "deepspeed": tool_deepspeed,
}
VERSIONS = {
    "torchclinic": "0.1.0",
    "torch_profiler": str(torch.__version__),
    "torchinfo": _ver("torchinfo"),
    "thop": _ver("thop"),
    "fvcore": _ver("fvcore"),
    "deepspeed": _ver("deepspeed"),
}

# Documented capabilities (from each project's documentation, see docs/related_work.md).
# "yes"/"partial"/"no" are documented capabilities, not measured in this run.
FEATURES = [
    "param_count",
    "flops_macs",
    "layer_latency",
    "exclusive_vs_inclusive",
    "memory_breakdown",
    "activation_utilisation",
    "gradient_stability",
    "auto_diagnosis",
    "recommendations",
    "html_report",
]
DOC_FEATURES = {
    "torchclinic": ["yes", "yes", "yes", "yes", "yes", "yes", "yes", "yes", "yes", "yes"],
    "torch_profiler": ["no", "partial", "yes", "yes", "yes", "no", "no", "no", "no", "partial"],
    "torchinfo": ["yes", "yes", "no", "no", "partial", "no", "no", "no", "no", "no"],
    "thop": ["yes", "yes", "no", "no", "no", "no", "no", "no", "no", "no"],
    "fvcore": ["yes", "yes", "no", "no", "no", "no", "no", "no", "no", "no"],
    "deepspeed": ["yes", "yes", "yes", "no", "no", "no", "no", "no", "no", "no"],
}


def main() -> None:
    cfg = load_config("exp002_tools.yaml")
    seeds = cfg["seeds"][:1] if quick_mode() else cfg["seeds"]
    models = MODELS[:3] if quick_mode() else MODELS
    with Run("EXP-002", {**cfg, "tool_versions": VERSIONS}, gpu=DEV.type == "cuda") as run:
        live = Live(run, total=len(models) * len(seeds))
        rows = []
        for name in models:
            for seed in seeds:
                torch.manual_seed(seed)
                m, mk = build(name)
                m = m.to(DEV).eval()
                x = mk(8, torch.Generator().manual_seed(seed), DEV)
                ref = ref_latency(m, x)
                for tool, fn in TOOLS.items():
                    t0 = time.perf_counter()
                    try:
                        r = fn(m, x)
                        ok, err = True, ""
                    except Exception as exc:
                        r, ok, err = (
                            {"params": None, "macs": None, "latency_ms": None, "notes": ""},
                            False,
                            f"{type(exc).__name__}: {str(exc)[:300]}",
                        )
                    wall = time.perf_counter() - t0
                    rows.append(
                        {
                            "model": name,
                            "seed": seed,
                            "tool": tool,
                            "version": VERSIONS[tool],
                            "ok": ok,
                            "error": err,
                            "params": r["params"],
                            "macs": r["macs"],
                            "latency_ms": r["latency_ms"],
                            "ref_latency_ms": ref,
                            "latency_rel_err": (r["latency_ms"] - ref) / ref if r["latency_ms"] else None,
                            "tool_wall_s": wall,
                            "notes": r["notes"],
                        }
                    )
                live.step(
                    force=True,
                    model=name,
                    seed=seed,
                    ref_ms=ref,
                    failed=",".join(r_["tool"] for r_ in rows[-len(TOOLS) :] if not r_["ok"]) or "-",
                )
                del m
        run.write_csv("metrics.csv", rows)
        run.write_csv(
            "feature_matrix_documented.csv",
            [{"tool": t, "version": VERSIONS[t], **dict(zip(FEATURES, v, strict=True))} for t, v in DOC_FEATURES.items()],
        )


if __name__ == "__main__":
    main()
