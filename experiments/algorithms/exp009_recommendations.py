"""EXP-009: apply TorchClinic recommendations to *copies* of trained models and
measure the realised effect.  The original models are never modified (checked
by state-dict checksum at the end of every model)."""

from __future__ import annotations

import copy
import hashlib
from typing import Any

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.checkpoint import checkpoint

from experiments.bottleneck.exp003_bottleneck import Copy, Net, Normal, Transfer
from experiments.common.data import load_tensors
from experiments.common.models import MLP, SmallCNN, TinyTransformer
from experiments.common.runner import Live, Run, load_config, quick_mode
from torchclinic import AnalysisConfig, Doctor
from torchclinic.analyzers.gradient import TrainingMonitor
from torchclinic.profilers.timing import measure_latency

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def digest(m: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(m: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int, lr: float, seed: int, bs: int = 128) -> nn.Module:
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    g = torch.Generator().manual_seed(seed)
    m.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g).to(DEV)
        for i in range(0, len(x), bs):
            idx = perm[i : i + bs]
            loss = nn.functional.cross_entropy(m(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


@torch.no_grad()
def accuracy(m: nn.Module, x: torch.Tensor, y: torch.Tensor, dtype: torch.dtype | None = None) -> float:
    correct = 0
    for i in range(0, len(x), 1024):
        if dtype is not None:
            with torch.autocast(DEV.type, dtype=dtype):
                out = m(x[i : i + 1024])
        else:
            out = m(x[i : i + 1024])
        correct += int((out.argmax(1) == y[i : i + 1024]).sum())
    return correct / len(x)


class AC(nn.Module):
    def __init__(self, m: nn.Module, dtype: torch.dtype) -> None:
        super().__init__()
        self.m, self.dtype = m, dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(DEV.type, dtype=self.dtype):
            return self.m(x)


def lat(m: nn.Module, x: torch.Tensor) -> float:
    return float(np.median([measure_latency(m, x, DEV, 10, 50)["p50"] for _ in range(3)]))


def peak_infer(m: nn.Module, x: torch.Tensor) -> int | None:
    if DEV.type != "cuda":
        return None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        m(x)
    torch.cuda.synchronize()
    return int(torch.cuda.max_memory_allocated() - base)


def verdict(gain: float | None, acc_drop_pp: float | None) -> str:
    if acc_drop_pp is not None and acc_drop_pp > 0.5:
        return "harmful"
    if gain is None:
        return "n/a"
    if gain >= 0.05:
        return "effective"
    if gain < -0.05:
        return "harmful"
    return "ineffective"


# ---------------------------------------------------------------- MLP pruning
@torch.no_grad()
def prune_mlp(m: MLP, remove: dict[int, list[int]], means: dict[int, np.ndarray] | None) -> MLP:
    """remove: {linear_index: unit ids}; units' mean output folded into the next bias when ``means`` given."""
    p = copy.deepcopy(m)
    net = p.net
    for k in sorted(remove):
        lin, nxt = net[k], net[k + 2]
        rm = sorted(set(remove[k]))
        keep = [u for u in range(lin.out_features) if u not in rm]
        if means is not None and rm:
            nxt.bias += nxt.weight[:, rm] @ torch.as_tensor(means[k][rm], dtype=nxt.weight.dtype, device=nxt.weight.device)
        new1 = nn.Linear(lin.in_features, len(keep)).to(lin.weight.device)
        new1.weight.copy_(lin.weight[keep])
        new1.bias.copy_(lin.bias[keep])
        new2 = nn.Linear(len(keep), nxt.out_features).to(nxt.weight.device)
        new2.weight.copy_(nxt.weight[:, keep])
        new2.bias.copy_(nxt.bias)
        net[k], net[k + 2] = new1, new2
    return p


def checkpointed_transformer(m: TinyTransformer) -> nn.Module:
    c = copy.deepcopy(m)
    layers = c.encoder.layers

    class CkptEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = layers

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                h = checkpoint(layer, h, use_reentrant=False)
            return h

    c.encoder = CkptEnc()
    return c


def train_step_cost(m: nn.Module, x: torch.Tensor) -> tuple[float, int | None]:
    opt = torch.optim.SGD(m.parameters(), lr=1e-5)

    def step() -> None:
        loss = m(x).float().pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    for _ in range(3):
        step()
    pk = None
    if DEV.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        step()
        torch.cuda.synchronize()
        pk = int(torch.cuda.max_memory_allocated() - base)
    import time

    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        step()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts)), pk


def rec_lookup(recs: list[dict[str, Any]], category: str, contains: str = "") -> dict[str, Any] | None:
    for r in recs:
        if r["category"] == category and contains in r["title"]:
            return r
    return None


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="exp009_recommendations.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seeds = cfg["seeds"][:1] if quick_mode() else cfg["seeds"]
    large = cfg.get("large_models") or {}
    large_seeds = (large.get("seeds") or [])[: 1 if quick_mode() else None]
    if quick_mode() and large:
        # v2 code-path checks use a seed outside the pre-registered seed list
        seeds, large_seeds = [900000 + seeds[0]], [900000 + large_seeds[0]] if large_seeds else []
    with Run(cfg.get("id", "EXP-009"), cfg, gpu=DEV.type == "cuda") as run:
        xm, ym = load_tensors("MNIST", True, str(DEV))
        xmt, ymt = load_tensors("MNIST", False, str(DEV))
        xc, yc = load_tensors("CIFAR10", True, str(DEV))
        xct, yct = load_tensors("CIFAR10", False, str(DEV))
        if quick_mode():
            xm, ym, xc, yc = xm[:4096], ym[:4096], xc[:4096], yc[:4096]
        rows: list[dict[str, Any]] = []
        live = Live(run, total=len(seeds) * 5 + len(large_seeds) * 2)

        def add(
            seed: int,
            model: str,
            intervention: str,
            rec: dict[str, Any] | None,
            metric: str,
            before: float | None,
            after: float | None,
            acc_b: float | None = None,
            acc_a: float | None = None,
            higher_better: bool = False,
            **extra: Any,
        ) -> None:
            gain = None
            if before is not None and after is not None and before:
                gain = (after - before) / before if higher_better else (before - after) / before
            drop = None if acc_b is None or acc_a is None else (acc_b - acc_a) * 100
            rows.append(
                {
                    "seed": seed,
                    "model": model,
                    "intervention": intervention,
                    "recommended": rec is not None,
                    "rec_priority": rec.get("priority") if rec else None,
                    "rec_benefit": rec.get("benefit") if rec else None,
                    "rec_evidence": rec.get("evidence") if rec else None,
                    "metric": metric,
                    "before": before,
                    "after": after,
                    "gain": gain,
                    "acc_before": acc_b,
                    "acc_after": acc_a,
                    "acc_drop_pp": drop,
                    "verdict": verdict(gain, drop),
                    **extra,
                }
            )

        for seed in seeds:
            torch.manual_seed(seed)
            # ---------------- MLP / MNIST (wide, high LR -> dead units occur naturally)
            mlp = train(MLP(784, (1024, 1024), 10).to(DEV), xm, ym, 1 if quick_mode() else 3, 0.1, seed)
            d0 = digest(mlp)
            acc0 = accuracy(mlp, xmt, ymt)
            xb = xmt[:256]
            res = Doctor(mlp, AnalysisConfig(warmup=10, iterations=50), name="mlp").analyze(
                xb, extra_batches=[xmt[i : i + 256] for i in range(256, 10000, 256)]
            )
            recs = res["recommendations"]
            run.write_json(f"recs_mlp_s{seed}.json", recs)
            acts = res["activations"]["layers"]
            remove = {k: acts[f"net.{k + 1}"]["removable_units"] for k in (1, 3)}
            means = {k: np.array(acts[f"net.{k + 1}"]["unit_mean"]) for k in (1, 3)}
            n_rm = {k: len(v) for k, v in remove.items()}
            base_lat = lat(mlp, xb)
            pr = prune_mlp(mlp, remove, means)
            prec = rec_lookup(recs, "pruning")
            add(
                seed,
                "mlp",
                "prune_cea",
                prec,
                "latency_ms",
                base_lat,
                lat(pr, xb),
                acc0,
                accuracy(pr, xmt, ymt),
                removed=sum(n_rm.values()),
                params_after=sum(p.numel() for p in pr.parameters()),
                params_before=sum(p.numel() for p in mlp.parameters()),
            )
            rng = np.random.default_rng(seed)
            rnd = {k: rng.choice(1024, n, replace=False).tolist() for k, n in n_rm.items()}
            pr_r = prune_mlp(mlp, rnd, None)
            add(
                seed,
                "mlp",
                "prune_random_control",
                None,
                "latency_ms",
                base_lat,
                lat(pr_r, xb),
                acc0,
                accuracy(pr_r, xmt, ymt),
                removed=sum(n_rm.values()),
            )
            low = {k: np.argsort(np.array(acts[f"net.{k + 1}"]["unit_activity_rate"]))[: n_rm[k]].tolist() for k in n_rm}
            pr_l = prune_mlp(mlp, low, None)
            add(
                seed,
                "mlp",
                "prune_lowest_activity_baseline",
                None,
                "latency_ms",
                base_lat,
                lat(pr_l, xb),
                acc0,
                accuracy(pr_l, xmt, ymt),
                removed=sum(n_rm.values()),
            )
            pr_nofold = prune_mlp(mlp, remove, None)
            add(
                seed,
                "mlp",
                "prune_cea_without_bias_folding",
                None,
                "latency_ms",
                base_lat,
                lat(pr_nofold, xb),
                acc0,
                accuracy(pr_nofold, xmt, ymt),
                removed=sum(n_rm.values()),
            )
            for dt, lab in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
                add(
                    seed,
                    "mlp",
                    f"amp_{lab}",
                    rec_lookup(recs, "precision"),
                    "latency_ms",
                    base_lat,
                    lat(AC(mlp, dt), xb),
                    acc0,
                    accuracy(mlp, xmt, ymt, dt),
                )
            add(
                seed,
                "mlp",
                "batch_x4",
                rec_lookup(recs, "batch", "throughput"),
                "throughput",
                256 / base_lat,
                1024 / lat(mlp, xmt[:1024]),
                higher_better=True,
            )
            assert digest(mlp) == d0, "original MLP modified"
            live.step(force=True, seed=seed, model="mlp", removed=sum(n_rm.values()), acc=acc0)

            # ---------------- SmallCNN / CIFAR-10
            cnn = train(SmallCNN(3, 10, 64).to(DEV), xc, yc, 1 if quick_mode() else 4, 0.05, seed)
            d0 = digest(cnn)
            acc0 = accuracy(cnn, xct, yct)
            xb = xct[:256]
            res = Doctor(cnn, AnalysisConfig(warmup=10, iterations=50), name="cnn").analyze(xb)
            recs = res["recommendations"]
            run.write_json(f"recs_cnn_s{seed}.json", recs)
            base_lat = lat(cnn, xb)
            for dt, lab in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
                add(
                    seed,
                    "cnn",
                    f"amp_{lab}",
                    rec_lookup(recs, "precision"),
                    "latency_ms",
                    base_lat,
                    lat(AC(cnn, dt), xb),
                    acc0,
                    accuracy(cnn, xct, yct, dt),
                )
            cl = copy.deepcopy(cnn).to(memory_format=torch.channels_last)
            xcl = xb.contiguous(memory_format=torch.channels_last)
            add(
                seed,
                "cnn",
                "channels_last",
                rec_lookup(recs, "layout"),
                "latency_ms",
                base_lat,
                lat(cl, xcl),
                acc0,
                accuracy(cl, xct.contiguous(memory_format=torch.channels_last), yct),
            )
            add(
                seed,
                "cnn",
                "batch_x4",
                rec_lookup(recs, "batch", "throughput"),
                "throughput",
                256 / base_lat,
                1024 / lat(cnn, xct[:1024]),
                higher_better=True,
            )
            assert digest(cnn) == d0, "original CNN modified"
            live.step(force=True, seed=seed, model="cnn", acc=acc0)

            # ---------------- Transformer: activation checkpointing (memory)
            tr = TinyTransformer(d=256, layers=6).to(DEV)
            tok = torch.randint(0, 1000, (32, 256), generator=torch.Generator().manual_seed(seed)).to(DEV)
            res = Doctor(tr, AnalysisConfig(warmup=5, iterations=30), name="transformer").analyze(tok, trials=False)
            recs = res["recommendations"]
            run.write_json(f"recs_transformer_s{seed}.json", recs)
            t0, p0 = train_step_cost(copy.deepcopy(tr), tok)
            t1, p1 = train_step_cost(checkpointed_transformer(tr), tok)
            add(
                seed,
                "transformer",
                "activation_checkpointing",
                rec_lookup(recs, "memory", "activations"),
                "train_peak_bytes",
                p0,
                p1,
                train_ms_before=t0,
                train_ms_after=t1,
            )
            live.step(force=True, seed=seed, model="transformer", peak_before=p0, peak_after=p1)

            # ---------------- gradient clipping on an unstable run
            out = {}
            for clip in (False, True):
                torch.manual_seed(seed)
                m = MLP(784, (512, 256), 10).to(DEV)
                mon = TrainingMonitor(m, warmup_steps=20)
                opt = torch.optim.SGD(m.parameters(), lr=0.8, momentum=0.9)
                g = torch.Generator().manual_seed(seed)
                nonfinite = 0
                for _ in range(300 if not quick_mode() else 60):
                    idx = torch.randint(0, len(xm), (128,), generator=g).to(DEV)
                    loss = nn.functional.cross_entropy(m(xm[idx]), ym[idx])
                    opt.zero_grad()
                    with mon.step(loss):
                        loss.backward()
                        if clip:
                            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                    nonfinite += int(not torch.isfinite(loss))
                out[clip] = (
                    accuracy(m.eval(), xmt, ymt),
                    nonfinite,
                    mon.summary(),
                    sum(v.get("adaptive", 0) + v.get("both", 0) for v in mon.summary()["event_counts"].values()),
                )
            data = {"stability": out[False][2], "latency": {}}
            from torchclinic.recommendations.engine import build_recommendations

            recs = build_recommendations(data)
            add(
                seed,
                "mlp_unstable",
                "gradient_clipping",
                rec_lookup(recs, "stability", "explosion"),
                "accuracy",
                out[False][0],
                out[True][0],
                higher_better=True,
                nonfinite_before=out[False][1],
                nonfinite_after=out[True][1],
                events_before=out[False][3],
                events_after=out[True][3],
            )
            live.step(force=True, seed=seed, model="mlp_unstable", acc_noclip=out[False][0], acc_clip=out[True][0])

            # ---------------- unnecessary copies / transfers (exact semantic-preserving fixes)
            torch.manual_seed(seed)
            D, B = 1024, 256
            blocks = [Normal(D) for _ in range(10)]
            blocks[3] = Copy(D, 16)
            if DEV.type == "cuda":
                blocks[7] = Transfer(D, 8)
            net = Net(blocks).to(DEV).eval()
            x = torch.randn(B, D, generator=torch.Generator().manual_seed(seed)).to(DEV)
            res = Doctor(net, AnalysisConfig(warmup=10, iterations=50), name="copy_transfer").analyze(x, trials=False)
            recs = res["recommendations"]
            run.write_json(f"recs_copy_transfer_s{seed}.json", recs)
            fixed = copy.deepcopy(net)
            for i, b in enumerate(fixed.blocks):
                if isinstance(b, (Copy, Transfer)):
                    nb = nn.Sequential()
                    nb.add_module("lin", b.lin)
                    fixed.blocks[i] = nb
            with torch.inference_mode():
                same = bool(torch.allclose(net(x), fixed(x), atol=1e-5))
            bl = lat(net, x)
            flagged = {r["layer"]: r["type"] for r in res["bottlenecks"]["ranking"] if r["flagged"]}
            add(
                seed,
                "copy_transfer",
                "remove_copies_transfers",
                rec_lookup(recs, "bottleneck"),
                "latency_ms",
                bl,
                lat(fixed, x),
                outputs_identical=same,
                flagged=str(flagged),
            )
            live.step(force=True, seed=seed, model="copy_transfer", flagged=len(flagged), identical=same)

        # ---------------- v2: larger models (EXP-012); absent from the v1 config
        for seed in large_seeds:
            torch.manual_seed(seed)
            ep = 1 if quick_mode() else int(large.get("resnet50_epochs", 2))
            rn = train(torchvision.models.resnet50(weights=None, num_classes=10).to(DEV), xc, yc, ep, 0.05, seed)
            d0 = digest(rn)
            acc0 = accuracy(rn, xct, yct)
            bsz = int(large.get("resnet50_batch", 128))
            xb = xct[:bsz]
            # trials must run: the precision / layout / batch recommendations are built from them (as for the v1 CNN)
            res = Doctor(rn, AnalysisConfig(warmup=10, iterations=50), name="resnet50").analyze(xb)
            recs = res["recommendations"]
            run.write_json(f"recs_resnet50_s{seed}.json", recs)
            base_lat = lat(rn, xb)
            for dt, lab in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
                add(
                    seed,
                    "resnet50",
                    f"amp_{lab}",
                    rec_lookup(recs, "precision"),
                    "latency_ms",
                    base_lat,
                    lat(AC(rn, dt), xb),
                    acc0,
                    accuracy(rn, xct, yct, dt),
                )
            cl = copy.deepcopy(rn).to(memory_format=torch.channels_last)
            add(
                seed,
                "resnet50",
                "channels_last",
                rec_lookup(recs, "layout"),
                "latency_ms",
                base_lat,
                lat(cl, xb.contiguous(memory_format=torch.channels_last)),
                acc0,
                accuracy(cl, xct.contiguous(memory_format=torch.channels_last), yct),
            )
            del cl
            add(
                seed,
                "resnet50",
                "batch_x4",
                rec_lookup(recs, "batch", "throughput"),
                "throughput",
                bsz / base_lat,
                4 * bsz / lat(rn, xct[: 4 * bsz]),
                higher_better=True,
            )
            assert digest(rn) == d0, "original ResNet-50 modified"
            live.step(force=True, seed=seed, model="resnet50", acc=acc0)
            del rn

            tr = TinyTransformer(d=768, heads=12, layers=12, max_len=512).to(DEV)
            seq = 32 if quick_mode() else int(large.get("transformer_seq", 512))
            tb = 2 if quick_mode() else int(large.get("transformer_batch", 16))
            tok = torch.randint(0, 1000, (tb, seq), generator=torch.Generator().manual_seed(seed))
            tok = tok.to(DEV)
            res = Doctor(tr, AnalysisConfig(warmup=5, iterations=20), name="transformer_base").analyze(tok, trials=False)
            recs = res["recommendations"]
            run.write_json(f"recs_transformer_base_s{seed}.json", recs)
            t0, p0 = train_step_cost(copy.deepcopy(tr), tok)
            t1, p1 = train_step_cost(checkpointed_transformer(tr), tok)
            add(
                seed,
                "transformer_base",
                "activation_checkpointing",
                rec_lookup(recs, "memory", "activations"),
                "train_peak_bytes",
                p0,
                p1,
                train_ms_before=t0,
                train_ms_after=t1,
            )
            live.step(force=True, seed=seed, model="transformer_base", peak_before=p0, peak_after=p1)
            del tr
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
        run.write_csv("metrics.csv", rows)


if __name__ == "__main__":
    main()
