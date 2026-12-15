"""EXP-017: do rule-based recommendations discriminate? (v3, pre-registered in
docs/preregistration_v3.md)

EXP-012 measured P(effective | recommended) but almost every cell was
recommended, and the precision / layout / batch recommendations are built from
the analysis' own measured trials.  Here only *rule-based* recommendations are
tested, on configurations that span each rule's trigger region, and the
intervention is applied to every cell whether or not it was recommended:

* activation checkpointing (rule: saved activations > 2 x parameter bytes and > 64 MiB)
  on Transformer encoders of varying width / depth / batch / sequence length;
  target metric: total training peak memory (parameters, gradients, Adam state and
  activations) of one step;
* gradient clipping (rule: gradient-explosion events) on MLP-MNIST over a range of
  learning rates; target metric: test accuracy after a fixed step budget;
* removing a materialising copy / host round trip (rule: MMBD bottleneck of type
  copy/transfer, or the census data-movement rule) on block networks with one
  injected Copy / Transfer block of varying severity; target metric: latency.

Verdicts use the frozen v1 rule (effective = target improves >= 5 % and accuracy
drop <= 0.5 pp).
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from experiments.algorithms.exp009_recommendations import accuracy, checkpointed_transformer, lat, rec_lookup, verdict
from experiments.bottleneck.exp003_bottleneck import Copy, Net, Normal, Transfer
from experiments.common.data import load_tensors
from experiments.common.models import MLP, TinyTransformer
from experiments.common.runner import Live, Run, load_config, quick_mode
from torchclinic import AnalysisConfig, Doctor
from torchclinic.analyzers.gradient import TrainingMonitor
from torchclinic.recommendations.engine import build_recommendations

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sync() -> None:
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def train_step_total(m: nn.Module, tok: torch.Tensor) -> tuple[float, int | None]:
    """Median step time (ms) and total peak memory of one Adam training step above the
    memory allocated before the model existed (caller passes a fresh model)."""
    opt = torch.optim.Adam(m.parameters(), lr=1e-5)

    def step() -> None:
        loss = m(tok).float().pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(2):
        step()  # allocates gradients and optimiser state
    pk = None
    if DEV.type == "cuda":
        _sync()
        torch.cuda.reset_peak_memory_stats()
        step()
        _sync()
        pk = int(torch.cuda.max_memory_allocated())
    ts = []
    for _ in range(3 if quick_mode() else 8):
        t0 = time.perf_counter()
        step()
        _sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts)), pk


def _gain(before: float | None, after: float | None, higher_better: bool = False) -> float | None:
    if before is None or after is None or not before:
        return None
    return (after - before) / before if higher_better else (before - after) / before


def family_checkpointing(cfg: dict[str, Any], seeds: list[int], add: Any, live: Live) -> None:
    g = cfg["checkpointing"]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        while True:
            d, layers, b, seq = (int(rng.choice(g[k])) for k in ("d", "layers", "batch", "seq"))
            if b * seq <= g["max_tokens"]:
                break
        if quick_mode():
            d, layers, b, seq = 64, 2, 2, 16
        torch.manual_seed(seed)
        tok = torch.randint(0, 1000, (b, seq), generator=torch.Generator().manual_seed(seed)).to(DEV)
        heads = max(1, d // 64)

        def fresh() -> TinyTransformer:
            torch.manual_seed(seed)
            return TinyTransformer(d=d, heads=heads, layers=layers, max_len=max(512, seq)).to(DEV)

        m = fresh()
        res = Doctor(m, AnalysisConfig(warmup=3, iterations=10), name="ckpt").analyze(tok, trials=False)
        rec = rec_lookup(res["recommendations"], "memory", "activations")
        saved = (res.get("census") or {}).get("total", {}).get("saved_bytes")
        params_b = sum(p.numel() * p.element_size() for p in m.parameters())
        del m, res
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        out = {}
        for ck in (False, True):
            base0 = torch.cuda.memory_allocated() if DEV.type == "cuda" else 0
            mm = fresh()
            model = checkpointed_transformer(mm).train() if ck else mm.train()
            t, pk = train_step_total(model, tok)
            out[ck] = (t, None if pk is None else pk - base0)
            del mm, model
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
        add(
            "checkpointing",
            seed,
            rec,
            "train_total_peak_bytes",
            out[False][1],
            out[True][1],
            d=d,
            layers=layers,
            batch=b,
            seq=seq,
            saved_bytes=saved,
            param_bytes=params_b,
            step_ms_before=out[False][0],
            step_ms_after=out[True][0],
        )
        live.step(force=True, family="checkpointing", seed=seed, d=d, layers=layers, batch=b, seq=seq, rec=rec is not None)


def family_clipping(cfg: dict[str, Any], seeds: list[int], add: Any, live: Live, data: tuple[torch.Tensor, ...]) -> None:
    g = cfg["clipping"]
    xm, ym, xmt, ymt = data
    steps = 40 if quick_mode() else int(g["steps"])
    for seed in seeds:
        rng = np.random.default_rng(seed)
        lr = float(rng.choice(g["lr"]))
        hidden = tuple(int(h) for h in g["hidden"][int(rng.integers(len(g["hidden"])))])
        out = {}
        for clip in (False, True):
            torch.manual_seed(seed)
            m = MLP(784, hidden, 10).to(DEV)
            mon = TrainingMonitor(m, warmup_steps=20)
            opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
            gen = torch.Generator().manual_seed(seed)
            nonfinite = 0
            for _ in range(steps):
                idx = torch.randint(0, len(xm), (128,), generator=gen).to(DEV)
                loss = nn.functional.cross_entropy(m(xm[idx]), ym[idx])
                opt.zero_grad()
                with mon.step(loss):
                    loss.backward()
                    if clip:
                        torch.nn.utils.clip_grad_norm_(m.parameters(), float(g["max_norm"]))
                    opt.step()
                nonfinite += int(not torch.isfinite(loss))
            out[clip] = (accuracy(m.eval(), xmt, ymt), nonfinite, mon.summary())
        recs = build_recommendations({"stability": out[False][2], "latency": {}})
        rec = rec_lookup(recs, "stability", "explosion")
        add(
            "clipping",
            seed,
            rec,
            "accuracy",
            out[False][0],
            out[True][0],
            higher_better=True,
            lr=lr,
            hidden=str(hidden),
            nonfinite_before=out[False][1],
            nonfinite_after=out[True][1],
        )
        live.step(force=True, family="clipping", seed=seed, lr=lr, rec=rec is not None, acc=out[False][0], acc_clip=out[True][0])


def family_data_movement(cfg: dict[str, Any], seeds: list[int], add: Any, live: Live) -> None:
    g = cfg["data_movement"]
    kinds = ["copy", "transfer"] if DEV.type == "cuda" else ["copy"]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        kind = str(rng.choice(kinds))
        sev = int(rng.choice(g["severity"][kind]))
        d, b = int(rng.choice(g["d"])), int(rng.choice(g["batch"]))
        if quick_mode():
            d, b = 64, 8
        pos = int(rng.integers(1, g["blocks"] - 1))
        torch.manual_seed(seed)
        blocks: list[nn.Module] = [Normal(d) for _ in range(g["blocks"])]
        blocks[pos] = (Copy if kind == "copy" else Transfer)(d, sev)
        net = Net(blocks).to(DEV).eval()
        x = torch.randn(b, d, generator=torch.Generator().manual_seed(seed)).to(DEV)
        res = Doctor(net, AnalysisConfig(warmup=10, iterations=50), name="data_movement").analyze(x, trials=False)
        name = f"blocks.{pos}"
        rec = next(
            (
                r
                for r in res["recommendations"]
                if r["category"] in ("bottleneck", "data_movement")
                and any(layer == name or layer.startswith(name + ".") for layer in r.get("layers", []))
            ),
            None,
        )
        fixed = copy.deepcopy(net)
        nb = nn.Sequential()
        nb.add_module("lin", fixed.blocks[pos].lin)
        fixed.blocks[pos] = nb
        with torch.inference_mode():
            same = bool(torch.allclose(net(x), fixed(x), atol=1e-5))
        add(
            "data_movement",
            seed,
            rec,
            "latency_ms",
            lat(net, x),
            lat(fixed, x),
            kind=kind,
            severity=sev,
            d=d,
            batch=b,
            pos=pos,
            outputs_identical=same,
            rec_title=rec["title"] if rec else None,
        )
        live.step(force=True, family="data_movement", seed=seed, kind=kind, sev=sev, d=d, batch=b, rec=rec is not None)
        del net, fixed
        if DEV.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="exp017_rec_discrimination.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fams = {
        k: list(range(cfg[k]["seed_base"], cfg[k]["seed_base"] + cfg[k]["cells"]))
        for k in ("checkpointing", "clipping", "data_movement")
    }
    if quick_mode():
        fams = {k: [900000 + v[0]] for k, v in fams.items()}
    with Run(cfg.get("id", "EXP-017"), cfg, gpu=DEV.type == "cuda") as run:
        rows: list[dict[str, Any]] = []
        live = Live(run, total=sum(len(v) for v in fams.values()))

        def add(
            family: str,
            seed: int,
            rec: dict[str, Any] | None,
            metric: str,
            before: Any,
            after: Any,
            higher_better: bool = False,
            **extra: Any,
        ) -> None:
            gain = _gain(before, after, higher_better)
            v = verdict(gain, None)
            rows.append(
                {
                    "family": family,
                    "seed": seed,
                    "recommended": rec is not None,
                    "rec_evidence": rec.get("evidence") if rec else None,
                    "metric": metric,
                    "before": before,
                    "after": after,
                    "gain": gain,
                    "verdict": v,
                    "effective": None if v == "n/a" else v == "effective",
                    **extra,
                }
            )

        family_checkpointing(cfg, fams["checkpointing"], add, live)
        xm, ym = load_tensors("MNIST", True, str(DEV))
        xmt, ymt = load_tensors("MNIST", False, str(DEV))
        if quick_mode():
            xm, ym = xm[:4096], ym[:4096]
        family_clipping(cfg, fams["clipping"], add, live, (xm, ym, xmt, ymt))
        del xm, ym, xmt, ymt
        family_data_movement(cfg, fams["data_movement"], add, live)
        run.write_csv("cells.csv", rows)


if __name__ == "__main__":
    main()
