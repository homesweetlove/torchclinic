"""EXP-004: controlled dead / constant / redundant unit detection on a trained MNIST MLP."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from experiments.common.data import load_tensors
from experiments.common.models import MLP, SmallCNN
from experiments.common.runner import Live, Run, load_config, quick_mode
from torchclinic import AnalysisConfig
from torchclinic.analyzers.activation import ActivationAnalyzer

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ACTS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
# Development split (exploratory): MNIST, MLP 784-256-256, first hidden layer, decoys active 0.5-2 %.
# Validation split (final): FashionMNIST MLP 784-512-512 second hidden layer (decoys 0.3-1 %), and
# CIFAR-10 SmallCNN conv channels (dead via BatchNorm gamma=0, beta=-1).  Thresholds frozen beforehand.
SPLITS = {
    "dev": [
        {
            "arch": "mlp",
            "data": "MNIST",
            "hidden": (256, 256),
            "prod": 1,
            "layer": "net.2",
            "acts": ["relu", "gelu", "tanh"],
            "q": (0.98, 0.995),
        }
    ],
    "validation": [
        {
            "arch": "mlp",
            "data": "FashionMNIST",
            "hidden": (512, 512),
            "prod": 3,
            "layer": "net.4",
            "acts": ["relu", "gelu", "tanh"],
            "q": (0.99, 0.997),
        },
        {"arch": "cnn", "data": "CIFAR10", "prod": 5, "layer": "features.6", "acts": ["relu"], "q": (0.99, 0.997)},
    ],
}
LAYER = "net.2"


def train(act: str, seed: int, xtr: torch.Tensor, ytr: torch.Tensor, epochs: int = 2, spec: dict | None = None) -> nn.Module:
    torch.manual_seed(seed)
    spec = spec or SPLITS["dev"][0]
    if spec["arch"] == "cnn":
        m = SmallCNN(3, 10, 32).to(DEV)
        epochs = 1 if quick_mode() else 3
    else:
        m = MLP(784, spec["hidden"], 10, ACTS[act]).to(DEV)
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(xtr), generator=g).to(DEV)
        for i in range(0, len(xtr), 128):
            idx = perm[i : i + 128]
            loss = nn.functional.cross_entropy(m(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


@torch.no_grad()
def accuracy(m: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return float(sum((m(x[i : i + 2048]).argmax(1) == y[i : i + 2048]).sum() for i in range(0, len(x), 2048)) / len(x))


def analyze(m: nn.Module, x: torch.Tensor, bs: int, layer: str = LAYER) -> dict[str, Any]:
    a = ActivationAnalyzer(m, AnalysisConfig(), DEV, include_producers=False, layers=[layer])
    a.observe([x[i : i + bs] for i in range(0, len(x), bs)])
    return a.results()["layers"][layer]


@torch.no_grad()
def inject(
    m: nn.Module, act: str, rate: float, natural: set[int], rng: np.random.Generator, xref: torch.Tensor, spec: dict | None = None
) -> tuple[nn.Module, dict[str, Any]]:
    spec = spec or SPLITS["dev"][0]
    m = copy.deepcopy(m)
    seq = m.features if spec["arch"] == "cnn" else m.net
    prod = seq[spec["prod"]]  # Linear (MLP) or BatchNorm2d (CNN)
    units = prod.out_features if isinstance(prod, nn.Linear) else prod.num_features
    pool = [u for u in range(units) if u not in natural]
    n_dead = int(round(rate * units))
    perm = rng.permutation(pool).tolist()
    dead, rest = perm[:n_dead], perm[n_dead:]
    decoys, rest = rest[: max(2, units // 25)], rest[max(2, units // 25) :]
    dups = rest[: int(round(0.05 * units))]
    srcs = rest[len(dups) : 2 * len(dups)]
    w = prod.weight
    for u in dead:
        w[u].zero_()
        prod.bias[u] = -1.0 if act == "relu" else float(rng.normal())
    pre = torch.cat([seq[: spec["prod"] + 1](xref[i : i + 1024]) for i in range(0, len(xref), 1024)])
    if pre.dim() == 4:
        pre = pre.amax(dim=(2, 3))  # a channel is active in a sample if any position is positive
    for u in decoys:
        if act == "relu":  # rarely active, not dead
            q = float(rng.uniform(*spec["q"]))
            prod.bias[u] -= torch.quantile(pre[:, u].float(), q)
        else:  # near-constant but varying (std ~1e-2 of typical)
            w[u] *= 0.01
    for d, s_ in zip(dups, srcs):  # exact duplicates
        w[d] = w[s_]
        prod.bias[d] = prod.bias[s_]
        if isinstance(prod, nn.BatchNorm2d):
            prod.running_mean[d] = prod.running_mean[s_]
            prod.running_var[d] = prod.running_var[s_]
            seq[spec["prod"] - 1].weight[d] = seq[spec["prod"] - 1].weight[s_]
            if seq[spec["prod"] - 1].bias is not None:
                seq[spec["prod"] - 1].bias[d] = seq[spec["prod"] - 1].bias[s_]
    return m, {"dead": set(dead), "decoys": set(decoys), "dups": set(dups), "srcs": set(srcs), "units": units}


def score(pred: set[int], pos: set[int], universe: set[int]) -> dict[str, float]:
    neg = universe - pos
    tp, fp, fn = len(pred & pos), len(pred & neg), len(pos - pred)
    tn = len(neg - pred)
    p = tp / (tp + fp) if tp + fp else (1.0 if not pos else 0.0)
    r = tp / (tp + fn) if pos else 1.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "fpr": fp / len(neg) if neg else 0.0,
        "fnr": fn / len(pos) if pos else 0.0,
    }


def methods(res: dict[str, Any], first: dict[str, Any], act: str) -> dict[str, set[int]]:
    rate = np.array(res["unit_activity_rate"])
    std = np.array(res["unit_std"])
    med = np.median(std[std > 0]) if np.any(std > 0) else 0.0
    fstd = np.array(first["unit_std"])
    fmed = np.median(fstd[fstd > 0]) if np.any(fstd > 0) else 0.0
    if act == "relu":
        return {
            "torchclinic": set(res["dead_units"]),
            "single_batch_zero": set(first["never_active_units"]),
            "fixed_freq_1pct": set(np.where(rate < 0.01)[0].tolist()),
        }
    return {
        "torchclinic": set(res["constant_units"]),
        "single_batch_zero": set(np.where(fstd <= 1e-3 * fmed)[0].tolist()),
        "fixed_freq_1pct": set(np.where(std < 0.01 * med)[0].tolist()),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "validation"], default="validation")
    args = ap.parse_args()
    cfg = load_config("exp004_activation.yaml")
    iv = cfg["independent_variables"]
    seeds = cfg["seeds"][:2] if quick_mode() else cfg["seeds"]
    if args.split == "validation":
        seeds = [s + 100 for s in seeds]  # disjoint training / injection seeds
    rates = iv["dead_rate"]
    if quick_mode():  # code-path check only (CPU, tiny): not a result
        rates = [0.0, 0.2]
        iv = {**iv, "analysis_samples": [256, 4096], "batch_size": [64]}
    specs = SPLITS[args.split]
    shift_data = {"MNIST": "FashionMNIST", "FashionMNIST": "MNIST", "CIFAR10": None}
    with Run("EXP-004", {**cfg, "split_run": args.split, "split_specs": specs}, tag=args.split, gpu=DEV.type == "cuda") as run:
        total = len(seeds) * sum(len(sp["acts"]) for sp in specs) * len(rates)
        live = Live(run, total=total)
        rows, red_rows, nat_rows = [], [], []
        for spec in specs:
            xtr, ytr = load_tensors(spec["data"], True, str(DEV))
            if quick_mode():
                xtr, ytr = xtr[:8192], ytr[:8192]
            xte, yte = load_tensors(spec["data"], False, str(DEV))
            xsh = load_tensors(shift_data[spec["data"]], False, str(DEV))[0] if shift_data[spec["data"]] else None
            layer = spec["layer"]
            for seed in seeds:
                for act in spec["acts"]:
                    t0 = time.time()
                    base = train(act, seed, xtr, ytr, spec=spec)
                    acc = accuracy(base, xte, yte)
                    full = analyze(base, xtr, 1024, layer)  # natural candidates on the full training set
                    # Ground truth follows the claim the method makes ("activity rate < dead_rate_bound"):
                    # units that are already (near-)inactive on the full training set are excluded from
                    # scoring, whether they never fired or fired below the bound.
                    natural = set(full["dead_units"] if act == "relu" else full["constant_units"])
                    near = set()
                    if act == "relu" and full.get("unit_activity_rate") is not None:
                        bound = AnalysisConfig().dead_rate_bound
                        near = {i for i, f in enumerate(full["unit_activity_rate"]) if f < bound} - natural
                    natural |= near
                    nat_rows.append(
                        {
                            "arch": spec["arch"],
                            "data": spec["data"],
                            "seed": seed,
                            "act": act,
                            "test_acc": acc,
                            "natural_candidates": len(natural),
                            "near_inactive_below_bound": len(near),
                            "natural_ids": ";".join(map(str, sorted(natural))),
                            "train_s": time.time() - t0,
                            "design_effect_train": full.get("design_effect"),
                        }
                    )
                    for rate in rates:
                        rng = np.random.default_rng(seed * 1000 + int(rate * 100))
                        m, gt = inject(base, act, rate, natural, rng, xtr[:20000], spec)
                        universe = set(range(gt["units"])) - natural
                        conds: list[tuple[str, Any, torch.Tensor, int]] = []
                        for n in iv["analysis_samples"]:
                            conds.append(("n_samples", n, xte[:n] if n <= len(xte) else xtr[:n], 64))
                        for bs in iv["batch_size"]:
                            conds.append(("batch_size", bs, xte[:4096], bs))
                        if xsh is not None:
                            conds.append(("input_shift", "other_dataset", xsh[:4096], 64))
                        gnoise = torch.randn((4096, *xte.shape[1:]), generator=torch.Generator().manual_seed(seed)).to(DEV)
                        conds.append(("input_shift", "noise", gnoise, 64))
                        conds.append(("input_shift", "subset_classes_0_1", xte[(yte <= 1)][:4096], 64))
                        conds.append(("input_order", "class_sorted", xte[torch.argsort(yte)][:4096], 64))
                        for kind, val, data, bs in conds:
                            res = analyze(m, data, bs, layer)
                            first = analyze(m, data[:bs], bs, layer)
                            for meth, pred in methods(res, first, act).items():
                                pred = pred - natural
                                sc = score(pred, gt["dead"], universe)
                                rows.append(
                                    {
                                        "arch": spec["arch"],
                                        "data": spec["data"],
                                        "seed": seed,
                                        "act": act,
                                        "dead_rate": rate,
                                        "condition": kind,
                                        "value": val,
                                        "samples": len(data),
                                        "method": meth,
                                        **sc,
                                        "decoy_fp": len(pred & gt["decoys"]),
                                        "decoys": len(gt["decoys"]),
                                        "evidence_sufficient": res["evidence_sufficient"],
                                        "fold_stability": res["fold_stability"],
                                        "effective_samples": res.get("effective_samples"),
                                        "design_effect": res.get("design_effect"),
                                    }
                                )
                            red = set(res["redundant_units"]) - natural
                            dup_hit = len(red & (gt["dups"] | gt["srcs"]))
                            red_rows.append(
                                {
                                    "arch": spec["arch"],
                                    "seed": seed,
                                    "act": act,
                                    "dead_rate": rate,
                                    "condition": kind,
                                    "value": val,
                                    "dups": len(gt["dups"]),
                                    "redundant_flagged": len(red),
                                    "flagged_in_dup_pairs": dup_hit,
                                    "pairs_recall": min(dup_hit, len(gt["dups"])) / max(len(gt["dups"]), 1),
                                    "false_redundant": len(red - gt["dups"] - gt["srcs"]),
                                }
                            )
                        a1 = analyze(m, xte[:5000], 64, layer)
                        a2 = analyze(m, xte[5000:10000], 64, layer)
                        k = "dead_units" if act == "relu" else "constant_units"
                        s1, s2 = set(a1[k]) - natural, set(a2[k]) - natural
                        jac = len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 1.0
                        rows.append(
                            {
                                "arch": spec["arch"],
                                "data": spec["data"],
                                "seed": seed,
                                "act": act,
                                "dead_rate": rate,
                                "condition": "consistency_halves",
                                "value": "5000x2",
                                "samples": 5000,
                                "method": "torchclinic",
                                "jaccard": jac,
                            }
                        )
                        live.step(
                            force=True,
                            arch=spec["arch"],
                            seed=seed,
                            act=act,
                            rate=rate,
                            jaccard=jac,
                            test_acc=acc,
                            natural=len(natural),
                        )
        run.write_csv("metrics.csv", rows)
        run.write_csv("redundancy_metrics.csv", red_rows)
        run.write_csv("natural_candidates.csv", nat_rows)


if __name__ == "__main__":
    main()
