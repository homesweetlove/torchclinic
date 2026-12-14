"""EXP-005: training-stability detectors (fixed thresholds vs adaptive) on
controlled anomalies with recorded onset and verified occurrence."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from experiments.common.data import load_tensors
from experiments.common.models import MLP, SmallCNN
from experiments.common.runner import Live, Run, load_config, quick_mode
from torchclinic.analyzers.gradient import TrainingMonitor

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STEPS = 300
EXPECTED = {
    "lr_spike": {"explosion", "large_update", "layer_anomaly", "nonfinite"},
    "high_lr": {"explosion", "large_update", "layer_anomaly", "nonfinite"},
    "nan_input": {"nonfinite"},
    "vanishing_deep_sigmoid": {"vanishing"},
    "stagnation_lr_drop": {"stagnation"},
    "layer_grad_scale": {"layer_anomaly", "explosion"},
}
NEGATIVE = {"normal", "deep_normal"}


def deep(act: type[nn.Module], init_std: float | None) -> nn.Module:
    layers: list[nn.Module] = [nn.Flatten(), nn.Linear(784, 128), act()]
    for _ in range(14):
        layers += [nn.Linear(128, 128), act()]
    layers.append(nn.Linear(128, 10))
    m = nn.Sequential(*layers)
    if init_std is not None:
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, 0, init_std)
                nn.init.zeros_(mod.bias)
    else:
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
                nn.init.zeros_(mod.bias)
    return m


def run_one(scn: str, seed: int, xtr: torch.Tensor, ytr: torch.Tensor, xc: torch.Tensor, yc: torch.Tensor) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    onset = int(rng.integers(120, 181)) if scn not in ("high_lr", "vanishing_deep_sigmoid", "normal", "deep_normal") else 0
    if scn == "vanishing_deep_sigmoid":
        model = deep(nn.Sigmoid, 0.05)
    elif scn == "deep_normal":
        model = deep(nn.ReLU, None)
    elif scn == "layer_grad_scale":
        model = SmallCNN(3, 10, 16)
    else:
        model = MLP(784, (256, 128), 10)
    model = model.to(DEV)
    x_all, y_all = (xc, yc) if scn == "layer_grad_scale" else (xtr, ytr)
    lr = 2.0 if scn == "high_lr" else 0.05
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    mon = TrainingMonitor(model, warmup_steps=20)
    g = torch.Generator().manual_seed(seed)
    hook = None
    observe_ms = []
    norms_total = []
    for step in range(STEPS):
        idx = torch.randint(0, len(x_all), (128,), generator=g).to(DEV)
        x, y = x_all[idx], y_all[idx]
        if scn == "lr_spike" and step == onset:
            for pg in opt.param_groups:
                pg["lr"] = 0.05 * 200
        if scn == "stagnation_lr_drop" and step == onset:
            for pg in opt.param_groups:
                pg["lr"] = 1e-8
        if scn == "nan_input" and step == onset:
            x = x.clone()
            x[0, 0, 0, 0] = float("nan")
        if scn == "layer_grad_scale" and step == onset:
            hook = model.features[4].weight.register_hook(lambda gr: gr * 1e3)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        snap = mon.step_idx % mon.update_every == 0
        if snap:
            mon._prev = {n: p.detach().clone() for n, p in mon.params.items()}
        loss.backward()
        opt.step()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        mon.observe(loss=loss, have_prev=snap)
        observe_ms.append((time.perf_counter() - t0) * 1e3)
        gn = math.sqrt(sum((v["g_norm"] or 0) ** 2 for v in mon.records[-1]["layers"].values()))
        norms_total.append(gn)
        if scn == "nan_input" and step == onset:
            # restore finite parameters so the run can continue (anomaly is the event itself)
            pass
    if hook is not None:
        hook.remove()
    # verify that the anomaly actually occurred (measured)
    losses = np.array(mon.losses)
    gnt = np.array(norms_total)
    occurred: bool
    pre = gnt[max(0, onset - 20) : onset] if onset else gnt[:20]
    if scn in ("lr_spike", "layer_grad_scale"):
        post = gnt[onset : onset + 10]
        occurred = bool(np.nanmax(post) > 10 * np.nanmedian(pre) or not np.all(np.isfinite(losses[onset:])))
    elif scn == "high_lr":
        occurred = bool(
            not np.all(np.isfinite(losses))
            or np.nanmax(losses[:50]) > 10 * losses[0]
            or np.nanmedian(losses[-50:]) > 0.9 * losses[0]
        )
    elif scn == "nan_input":
        occurred = bool(not math.isfinite(mon.losses[onset]))
    elif scn == "vanishing_deep_sigmoid":
        first = [mon.records[i]["layers"]["1.weight"]["g_norm"] for i in range(STEPS)]
        last = [mon.records[i]["layers"][f"{len(model) - 1}.weight"]["g_norm"] for i in range(STEPS)]
        occurred = bool(np.median(first) < 1e-4 * np.median(last))
    elif scn == "stagnation_lr_drop":
        ups = [
            np.median([v["update_ratio"] for v in mon.records[i]["layers"].values() if v.get("update_ratio") is not None])
            for i in range(onset + 1, STEPS)
        ]
        occurred = bool(len(ups) > 20 and np.median(ups) < 1e-6)
    else:
        occurred = False
    out = {
        "scenario": scn,
        "seed": seed,
        "onset": onset,
        "occurred": occurred,
        "steps": STEPS,
        "observe_ms_mean": float(np.mean(observe_ms)),
        "observe_ms_p95": float(np.percentile(observe_ms, 95)),
        "final_loss": float(losses[-1]) if math.isfinite(losses[-1]) else None,
    }
    for det in ("fixed", "adaptive"):
        evs = [e for e in mon.events if e.detector in (det, "both")]
        exp = EXPECTED.get(scn, set())
        hits = [e for e in evs if e.kind in exp and e.step >= onset]
        pre_alarm = [e for e in evs if e.step < onset and e.kind != "nonfinite"] if scn not in NEGATIVE else []
        any_alarm = [e for e in evs]
        out[f"{det}_detected"] = bool(hits)
        out[f"{det}_delay"] = (min(e.step for e in hits) - onset) if hits else None
        out[f"{det}_pre_onset_alarms"] = len(pre_alarm)
        out[f"{det}_alarms_total"] = len(any_alarm)
        out[f"{det}_kinds"] = ";".join(sorted({e.kind for e in any_alarm}))
    return out


def main() -> None:
    cfg = load_config("exp005_gradient.yaml")
    seeds = cfg["seeds"][:2] if quick_mode() else cfg["seeds"]
    scenarios = cfg["independent_variables"]["scenario"] + ["deep_normal"]
    with Run("EXP-005", cfg, gpu=DEV.type == "cuda") as run:  # GPU guard runs before any CUDA allocation
        xtr, ytr = load_tensors("MNIST", True, str(DEV))
        xc, yc = load_tensors("CIFAR10", True, str(DEV))
        live = Live(run, total=len(seeds) * len(scenarios))
        rows = []
        for scn in scenarios:
            for seed in seeds:
                r = run_one(scn, seed, xtr, ytr, xc, yc)
                rows.append(r)
                live.step(
                    force=True,
                    scenario=scn,
                    seed=seed,
                    occurred=r["occurred"],
                    fixed=r["fixed_detected"],
                    adaptive=r["adaptive_detected"],
                    delay_ad=r["adaptive_delay"],
                    fixed_alarms=r["fixed_alarms_total"],
                    adaptive_alarms=r["adaptive_alarms_total"],
                )
        run.write_csv("metrics.csv", rows)


if __name__ == "__main__":
    main()
