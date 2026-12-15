"""EXP-016: bottleneck detection in real architectures with injected, removable
anti-patterns (v3, pre-registered in docs/preregistration_v3.md).

Each scenario takes one real architecture (random initialisation, no downloads),
wraps 1-3 leaf modules that run exactly once per forward in an ``Inject`` module
that adds a realistic performance anti-pattern *after* the original module and
returns the original output unchanged.  Removing a wrapper restores the original
model exactly, so the ablation saving of every injection is measurable:

    s_j = (t(all injections) - t(all but j)) / t(all injections)

(hook-free end-to-end latency, median of ``ablation_reps`` x ``iterations`` runs).
The real modules of the architecture are not ablated (they cannot be removed
without changing shapes), so the analysis evaluates injections only.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from experiments.common.models import build, model_spec
from experiments.common.runner import Live, Run, load_config, quick_mode
from torchclinic.algorithms.bottleneck import detect
from torchclinic.profilers.census import OpCensus
from torchclinic.profilers.device import device_peaks
from torchclinic.profilers.timing import LayerTimer, measure_latency

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# kind -> (expected MMBD type or None, severity grid)
ANTIPATTERNS: dict[str, tuple[str | None, list[int]]] = {
    "host_sync": ("overhead", [1, 4, 16]),  # .item() inside forward
    "py_loop": ("overhead", [50, 200, 800]),  # Python loop of tiny kernels
    "layout_copy": ("copy", [1, 3, 8]),  # transpose().contiguous() round trips
    "unfused_elementwise": ("memory", [2, 8, 24]),  # chain of unfused full-tensor ops
    "host_roundtrip": ("transfer", [1, 2, 4]),  # .cpu().to(device)
    "redundant_compute": (None, [1, 3, 8]),  # module evaluated again, result discarded
}
MEMORY_MIN_BYTES = 8 * 2**20  # below this an element-wise chain is launch-bound: type not evaluated


class Inject(nn.Module):
    def __init__(self, inner: nn.Module, kind: str, sev: int) -> None:
        super().__init__()
        self.inner = inner
        self.kind, self.sev = kind, int(sev)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        y = self.inner(*args, **kwargs)
        k, n = self.kind, self.sev
        if k == "host_sync":
            for _ in range(n):
                float(y.reshape(-1)[0])
        elif k == "py_loop":
            s = y.reshape(-1)[:8]
            for _ in range(n):
                s = s * 1.0001 + 1e-4
        elif k == "layout_copy":
            for _ in range(n):
                y = y.transpose(-1, -2).contiguous().transpose(-1, -2).contiguous()
        elif k == "unfused_elementwise":
            for _ in range(n):
                y = y * 1.0
        elif k == "host_roundtrip":
            for _ in range(n):
                y = y.cpu().to(y.device)
        elif k == "redundant_compute":
            for _ in range(n):
                self.inner(*args, **kwargs)
        return y


def _parent(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    parts = name.split(".")
    p = model
    for q in parts[:-1]:
        p = getattr(p, q)
    return p, parts[-1]


@torch.inference_mode()
def candidate_sites(model: nn.Module, x: Any) -> dict[str, int]:
    """Leaf modules called exactly once per forward with a floating-point tensor output -> output bytes."""
    calls: dict[str, int] = {}
    out_bytes: dict[str, int] = {}
    hs = []
    for n, m in model.named_modules():
        if n and not any(True for _ in m.children()):

            def hook(mod: nn.Module, a: Any, out: Any, n: str = n) -> None:
                calls[n] = calls.get(n, 0) + 1
                if isinstance(out, torch.Tensor) and out.is_floating_point() and out.dim() >= 2:
                    out_bytes[n] = out.numel() * out.element_size()

            hs.append(m.register_forward_hook(hook))
    try:
        model(x)
    finally:
        for h in hs:
            h.remove()
    return {n: b for n, b in out_bytes.items() if calls.get(n) == 1}


def uses_fused_encoder(model: nn.Module) -> bool:
    """True if the model contains nn.TransformerEncoder/DecoderLayer.

    In eval mode those layers take a fused fast path that reads the weights of their
    child modules directly (so a wrapped child breaks it) and skips the children's
    forward calls (so hooks and wrappers never see them).  The fast path is switched
    off by torch whenever a hook is attached, i.e. the profiler always measures the
    unfused path; for these models the hook-free ablation latency is therefore also
    measured with the fast path off, so that profile and ground truth time the same
    code (amendment A1-v3)."""
    return any(isinstance(m, (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)) for m in model.modules())


def make_scenario(seed: int, label: str, sites: dict[str, int], cfg: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    kinds = [k for k in ANTIPATTERNS if DEV.type == "cuda" or k != "host_roundtrip"]
    names = sorted(sites)
    n_inj = int(rng.choice(cfg.get("n_injected", [1, 2, 2, 3])))
    picked = sorted(rng.choice(len(names), size=min(n_inj, len(names)), replace=False).tolist())
    inj = []
    for i in picked:
        k = str(rng.choice(kinds))
        inj.append({"site": names[i], "kind": k, "severity": int(rng.choice(ANTIPATTERNS[k][1])), "out_bytes": sites[names[i]]})
    return {"seed": seed, "model": label, "injections": inj}


def expected_type(inj: dict[str, Any]) -> str | None:
    t = ANTIPATTERNS[inj["kind"]][0]
    if inj["kind"] == "unfused_elementwise" and inj["out_bytes"] < MEMORY_MIN_BYTES:
        return None
    return t


def run_scenario(model: nn.Module, x: Any, sc: dict[str, Any], cfg: dict[str, Any], peaks: dict[str, float]) -> dict[str, Any]:
    cv = cfg["controlled_variables"]
    wrappers: dict[str, Inject] = {}
    for inj in sc["injections"]:
        p, a = _parent(model, inj["site"])
        w = Inject(getattr(p, a), inj["kind"], inj["severity"])
        setattr(p, a, w)
        wrappers[inj["site"]] = w

    def unwrap(site: str) -> None:
        p, a = _parent(model, site)
        setattr(p, a, wrappers[site].inner)

    def rewrap(site: str) -> None:
        p, a = _parent(model, site)
        setattr(p, a, wrappers[site])

    try:
        t0 = time.perf_counter()
        timer = LayerTimer(model, DEV)
        timer.run(x, cv["warmup"], cv["iterations"])
        names, exc = timer.matrix("exclusive")
        _, inc = timer.matrix("inclusive")
        root = inc[:, names.index("(root)")]
        shares = exc / root[:, None]
        census = OpCensus(model)
        census.run(x, saved_activations=False)
        cen = census.summary()
        lib = detect(timer.summary(), (names, shares), cen, peaks, tau=cv["tau"], k=cv["k"], reps=300)
        analysis_s = time.perf_counter() - t0
        rank = {r["layer"]: r for r in lib["ranking"]}
        ex = cen["exclusive"]

        def ranks(score: dict[str, float]) -> dict[str, int]:
            order = sorted(score, key=lambda n: -score[n])
            return {n: i + 1 for i, n in enumerate(order)}

        mean_share = {n: float(shares[:, j].mean()) for j, n in enumerate(names) if n != "(root)"}
        r_time = ranks(mean_share)
        r_flops = ranks({n: ex.get(n, {}).get("flops", 0.0) + ex.get(n, {}).get("flops_pointwise", 0.0) for n in mean_share})
        r_traffic = ranks({n: ex.get(n, {}).get("bytes_read", 0.0) + ex.get(n, {}).get("bytes_written", 0.0) for n in mean_share})
        mods = dict(model.named_modules())
        r_params = ranks({n: sum(p.numel() for p in mods[n].parameters(recurse=False)) if n in mods else 0 for n in mean_share})

        # ablation ground truth (hook-free)
        def lat() -> float:
            return float(
                np.median(
                    [
                        measure_latency(model, x, DEV, cv["ablation_warmup"], cv["iterations"])["p50"]
                        for _ in range(cfg["ablation_reps"])
                    ]
                )
            )

        base = lat()
        rows = []
        for inj in sc["injections"]:
            site = inj["site"]
            unwrap(site)
            t_wo = lat()
            rewrap(site)
            r = rank.get(site, {})
            sub_flag = [f for f in lib["flagged"] if f.startswith(site + ".")]
            hit = site in lib["flagged"] or (inj["kind"] == "redundant_compute" and bool(sub_flag))
            j = names.index(site) if site in names else None
            rows.append(
                {
                    **inj,
                    "expected_type": expected_type(inj),
                    "saving": (base - t_wo) / base,
                    "t_without_ms": t_wo,
                    "share_mean": r.get("share_mean"),
                    "share_ci_low": (r.get("share_ci") or [None])[0],
                    "flagged": bool(site in lib["flagged"]),
                    "detected": bool(hit),
                    "flagged_children": sub_flag,
                    "type": r.get("type"),
                    "explained": r.get("explained"),
                    "host_bound": r.get("host_bound"),
                    "time_mean_flag": bool(mean_share.get(site, 0.0) >= cv["tau"]),
                    "time_single_flag": bool(j is not None and shares[0, j] >= cv["tau"]),
                    "rank_time": r_time.get(site),
                    "rank_flops": r_flops.get(site),
                    "rank_traffic": r_traffic.get(site),
                    "rank_params": r_params.get(site),
                }
            )
        for site in wrappers:
            unwrap(site)
        clean = lat()
    finally:
        for site in wrappers:
            unwrap(site)
    natural = [f for f in lib["flagged"] if not any(f == s or f.startswith(s + ".") for s in wrappers)]
    return {
        "scenario": sc,
        "base_ms": base,
        "clean_ms": clean,
        "analysis_seconds": analysis_s,
        "injections": rows,
        "flagged": lib["flagged"],
        "natural_flagged": natural,
        "top5": [(r["layer"], r["share_mean"], r["type"]) for r in lib["ranking"][:5]],
        "census_unsupported": cen.get("unsupported_ops", {}),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="exp016_real_models.yaml")
    ap.add_argument("--only", default="", help="comma-separated model labels to run (resume, amendment A1-v3)")
    ap.add_argument("--resume-of", default="", help="run id of the stopped run whose scenarios are reused")
    args = ap.parse_args()
    cfg = load_config(args.config)
    entries = cfg["models"]
    n_per, base_seed = int(cfg["scenarios_per_model"]), int(cfg["seed_base"])
    if quick_mode():
        # code-path check: small inputs, seeds outside the final range
        entries = [dict(e, batch=2, **({"hw": 64} if "hw" in e else {}), **({"seq": 32} if "seq" in e else {})) for e in entries]
        n_per, base_seed = 1, 900000 + base_seed
        cfg = {
            **cfg,
            "ablation_reps": 1,
            "controlled_variables": {**cfg["controlled_variables"], "warmup": 2, "iterations": 6, "ablation_warmup": 1},
        }
    if args.only:
        # amendment A1-v3: resume a run that stopped early.  Only the listed models are run;
        # seeds keep their position in the full model list, so they equal the original plan.
        only = [x.strip() for x in args.only.split(",") if x.strip()]
        known = [model_spec(e)[0] for e in entries]
        bad = [x for x in only if x not in known]
        if bad:
            raise SystemExit(f"--only: unknown model label(s) {bad}; known: {known}")
        cfg = {**cfg, "resume": {"only": only, "resume_of": args.resume_of}}
    with Run(cfg.get("id", "EXP-016"), cfg, tag="resume" if args.only else "", gpu=DEV.type == "cuda") as run:
        peaks = device_peaks(str(DEV))
        run.write_json("device_peaks.json", peaks)
        only_set = set(cfg["resume"]["only"]) if args.only else None
        live = Live(run, total=n_per * (len(only_set) if only_set else len(entries)))
        (run.dir / "scenarios").mkdir(exist_ok=True)
        rows: list[dict[str, Any]] = []
        for mi, entry in enumerate(entries):
            label, name, kw = model_spec(entry)
            if only_set is not None and label not in only_set:
                continue
            for s in range(n_per):
                seed = base_seed + mi * 1000 + s
                torch.manual_seed(seed)
                model, make_x = build(name, **kw)
                model = model.to(DEV).eval()
                x = make_x(int(entry.get("batch", 8)), torch.Generator().manual_seed(seed), DEV)
                fused = uses_fused_encoder(model)
                prev_fast = torch.backends.mha.get_fastpath_enabled()
                if fused:
                    torch.backends.mha.set_fastpath_enabled(False)
                try:
                    sites = candidate_sites(model, x)
                    sc = make_scenario(seed, label, sites, cfg)
                    sc["mha_fastpath"] = bool(prev_fast and not fused)
                    r = run_scenario(model, x, sc, cfg, peaks)
                finally:
                    torch.backends.mha.set_fastpath_enabled(prev_fast)
                (run.dir / "scenarios" / f"scenario_{seed}.json").write_text(json.dumps(r))
                for row in r["injections"]:
                    rows.append(
                        {
                            "model": label,
                            "seed": seed,
                            "base_ms": r["base_ms"],
                            "clean_ms": r["clean_ms"],
                            "n_natural_flagged": len(r["natural_flagged"]),
                            **{k: v for k, v in row.items() if k != "flagged_children"},
                        }
                    )
                live.step(
                    force=True,
                    model=label,
                    seed=seed,
                    injected=len(sc["injections"]),
                    detected=sum(i["detected"] for i in r["injections"]),
                    max_saving=max(i["saving"] for i in r["injections"]),
                    base_ms=r["base_ms"],
                )
                del model, x
                if DEV.type == "cuda":
                    torch.cuda.empty_cache()
        run.write_csv("injections.csv", rows)


if __name__ == "__main__":
    main()
