"""EXP-003: controlled bottleneck detection with ablation-measured ground truth.

Every block maps (B, D) -> (B, D), so any block can be replaced by Identity.
Ground truth = blocks whose removal saves >= 10 % of the median end-to-end
latency (3 x ``iters`` hook-free runs).  Injected positions / types are fixed
from the scenario seed before anything is measured.
"""

from __future__ import annotations

import copy
import json
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from experiments.common.runner import Live, Run, load_config, quick_mode
from torchclinic.algorithms.bottleneck import classify, detect
from torchclinic.profilers.census import OpCensus
from torchclinic.profilers.device import device_peaks
from torchclinic.profilers.timing import LayerTimer, measure_latency

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Normal(nn.Module):
    kind = "normal"

    def __init__(self, d: int, sev: int = 0) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.lin(x))


class NormalLN(nn.Module):
    """Validation-only normal block (different from the development block)."""

    kind = "normal"

    def __init__(self, d: int, sev: int = 0) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.lin(x)))


class NormalRMS(nn.Module):
    """Confirmatory-split normal block (EXP-011, v2): differs from both earlier splits."""

    kind = "normal"

    def __init__(self, d: int, sev: int = 0) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.norm = nn.RMSNorm(d)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.lin(x)))


NORMALS = {"linear_relu": Normal, "linear_layernorm_gelu": NormalLN, "linear_rmsnorm_silu": NormalRMS}


class Compute(nn.Module):
    kind = "compute"

    def __init__(self, d: int, sev: int) -> None:
        super().__init__()
        self.up = nn.Linear(d, sev * d)
        self.act = nn.ReLU()
        self.down = nn.Linear(sev * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.act(self.up(x)))


class Copy(nn.Module):
    kind = "copy"

    def __init__(self, d: int, sev: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.m = sev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.lin(x)
        z = y.unsqueeze(1).expand(-1, self.m, -1).contiguous()  # materialising copy
        z = z.transpose(1, 2).contiguous().transpose(1, 2)  # layout copy
        z = z.clone()
        return z[:, 0]


class Loop(nn.Module):
    kind = "overhead"

    def __init__(self, d: int, sev: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.n = sev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.lin(x)
        s = y[:, :8]
        for _ in range(self.n):  # many tiny kernels on a (B, 8) slice: launch / Python overhead
            s = s * 1.0001 + 1e-4
        return y + s.mean(1, keepdim=True)


class Memory(nn.Module):
    kind = "memory"

    def __init__(self, d: int, sev: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.w = nn.Parameter(torch.randn(1, sev, d) * 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.lin(x).unsqueeze(1) * self.w  # (B, m, D) element-wise, low arithmetic intensity
        z = torch.tanh(z) * z + z
        z = torch.sigmoid(z) + z * 0.5
        return z.mean(1)


class Transfer(nn.Module):
    kind = "transfer"

    def __init__(self, d: int, sev: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.m = sev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.lin(x)
        z = y.unsqueeze(1).expand(-1, self.m, -1).cpu()  # device -> host
        return z.to(y.device).mean(1)  # host -> device


KINDS = {
    "compute": (Compute, [2, 4, 8, 16]),
    "copy": (Copy, [4, 8, 16, 32]),
    "loop": (Loop, [20, 60, 120, 240]),
    "memory": (Memory, [4, 8, 16, 32]),
    "transfer": (Transfer, [2, 4, 8, 16]),
}
EXPECTED_TYPE = {"compute": "compute", "copy": "copy", "loop": "overhead", "memory": "memory", "transfer": "transfer"}


class Net(nn.Module):
    def __init__(self, blocks: list[nn.Module]) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


# Development split: used while building/tuning MMBD (generator seeds 0-19; all
# developer dry-runs used seeds from this split or 1000-1003, which are excluded
# from validation).  Validation split: disjoint seeds AND different conditions
# (widths, depths, batch sizes, severities, normal-block type).  All MMBD
# thresholds were frozen before the validation split was generated.
SPLITS = {
    "dev": {
        "L": [12, 16],
        "D": [512, 1024, 2048],
        "B": [64, 256],
        "normal": "linear_relu",
        "sev": {
            "compute": [2, 4, 8, 16],
            "copy": [4, 8, 16, 32],
            "loop": [20, 60, 120, 240],
            "memory": [4, 8, 16, 32],
            "transfer": [2, 4, 8, 16],
        },
    },
    "validation": {
        "L": [10, 14, 20],
        "D": [768, 1536, 3072],
        "B": [32, 128, 512],
        "normal": "linear_layernorm_gelu",
        "sev": {"compute": [3, 6, 12], "copy": [6, 12, 24], "loop": [40, 90, 180], "memory": [6, 12, 24], "transfer": [3, 6, 12]},
    },
}


def make_scenario(seed: int, split: str = "dev", splits: dict[str, Any] | None = None) -> dict[str, Any]:
    sp = (splits or SPLITS)[split]
    rng = np.random.default_rng(seed)
    L = int(rng.choice(sp["L"]))
    D = int(rng.choice(sp["D"]))
    B = int(rng.choice(sp["B"]))
    n_inj = int(rng.choice(sp.get("n_injected", [0, 1, 1, 2, 2])))
    kinds = list(KINDS) if DEV.type == "cuda" else [k for k in KINDS if k != "transfer"]
    pos = sorted(rng.choice(L, size=n_inj, replace=False).tolist())
    inj = []
    for p in pos:
        k = str(rng.choice(kinds))
        sev = int(rng.choice(sp["sev"][k]))
        inj.append({"pos": int(p), "kind": k, "severity": sev})
    return {"seed": seed, "split": split, "L": L, "D": D, "B": B, "normal": sp["normal"], "injections": inj}


def build_net(sc: dict[str, Any]) -> Net:
    torch.manual_seed(sc["seed"])
    inj = {i["pos"]: i for i in sc["injections"]}
    blocks = []
    for i in range(sc["L"]):
        if i in inj:
            cls, _ = KINDS[inj[i]["kind"]]
            blocks.append(cls(sc["D"], inj[i]["severity"]))
        else:
            blocks.append(NORMALS[sc.get("normal", "linear_relu")](sc["D"]))
    return Net(blocks).to(DEV).eval()


def ablation_truth(net: Net, x: torch.Tensor, iters: int, reps: int = 3, blocks: list[int] | None = None) -> dict[str, Any]:
    """Relative latency saving of replacing each block by identity.  ``blocks``
    restricts the ablation to those positions (the others are reported as NaN)."""

    def lat(m: nn.Module) -> float:
        return float(np.median([measure_latency(m, x, DEV, 5, iters)["p50"] for _ in range(reps)]))

    base = lat(net)
    savings = []
    for i in range(len(net.blocks)):
        if blocks is not None and i not in blocks:
            savings.append(float("nan"))
            continue
        abl = copy.deepcopy(net)
        abl.blocks[i] = nn.Identity()
        savings.append((base - lat(abl)) / base)
        del abl
    return {"base_ms": base, "savings": savings, "ablated": sorted(blocks) if blocks is not None else None}


def ablation_positions(sc: dict[str, Any], n_normal: int) -> list[int] | None:
    """Injected blocks plus ``n_normal`` reference normal blocks (chosen from the seed); None = all blocks.
    Normal blocks of one network are identical, so a few of them estimate the median saving."""
    if n_normal <= 0:
        return None
    inj = [i["pos"] for i in sc["injections"]]
    normals = [i for i in range(sc["L"]) if i not in inj]
    rng = np.random.default_rng(sc["seed"] + 1)
    ref = rng.choice(normals, size=min(n_normal, len(normals)), replace=False).tolist()
    return sorted(set(inj) | {int(r) for r in ref})


def block_of(name: str) -> int | None:
    parts = name.split(".")
    if len(parts) >= 2 and parts[0] == "blocks" and parts[1].isdigit():
        return int(parts[1])
    return None


def run_scenario(sc: dict[str, Any], cfg: dict[str, Any], peaks: dict[str, float]) -> dict[str, Any]:
    net = build_net(sc)
    g = torch.Generator().manual_seed(sc["seed"])
    x = torch.randn(sc["B"], sc["D"], generator=g).to(DEV)
    iters = cfg["controlled_variables"]["iterations"]
    t0 = time.perf_counter()
    timer = LayerTimer(net, DEV)
    timer.run(x, cfg["controlled_variables"]["warmup"], iters)
    names, exc = timer.matrix("exclusive")
    _, inc = timer.matrix("inclusive")
    _, hexc = timer.matrix("host_exclusive")
    root = inc[:, names.index("(root)")]
    shares = exc / root[:, None]
    census = OpCensus(net)
    census.run(x, saved_activations=False)
    cen = census.summary()
    summ = timer.summary()
    lib = detect(
        summ, (names, shares), cen, peaks, tau=cfg["controlled_variables"]["tau"], k=cfg["controlled_variables"]["k"], reps=300
    )
    analysis_s = time.perf_counter() - t0
    # aggregate to block level
    L = sc["L"]
    bsh = np.zeros((shares.shape[0], L))
    bhost = np.zeros((shares.shape[0], L))
    for j, n in enumerate(names):
        b = block_of(n)
        if b is not None:
            bsh[:, b] += shares[:, j]
            bhost[:, b] += hexc[:, j]
    single = bsh[0]
    incl = cen["inclusive"]
    per_block = []
    for b in range(L):
        ex = incl.get(f"blocks.{b}", {})
        t_ms = float(np.mean(bsh[:, b] * root))
        h_ms = float(np.mean(bhost[:, b]))
        per_block.append(
            {
                "host_ms": h_ms,
                "flops": ex.get("flops", 0.0) + ex.get("flops_pointwise", 0.0),
                "bytes": ex.get("bytes_read", 0.0) + ex.get("bytes_written", 0.0),
                "params": sum(p.numel() for p in net.blocks[b].parameters()),
                "census": ex,
                "t_ms": t_ms,
                "type_full": classify(t_ms, ex, peaks, host_ms=h_ms)["type"],
                "type_no_host": classify(t_ms, ex, peaks, host_ms=h_ms, use_host=False)["type"],
                "type_no_memory": classify(
                    t_ms, {"flops": ex.get("flops", 0.0) + ex.get("flops_pointwise", 0.0)}, peaks, host_ms=h_ms
                )["type"],
            }
        )
    truth = ablation_truth(
        net, x, iters, reps=cfg.get("ablation_reps", 3), blocks=ablation_positions(sc, int(cfg.get("ablation_normal_blocks", 0)))
    )
    out = {
        "scenario": sc,
        "block_shares": bsh.tolist(),
        "root_ms": root.tolist(),
        "single_iter_block_shares": single.tolist(),
        "per_block": per_block,
        "truth": truth,
        "analysis_seconds": analysis_s,
        "module_level_flagged": lib["flagged"],
        "module_level_top": [r["layer"] for r in lib["ranking"][:5]],
        "module_level_types": {r["layer"]: r["type"] for r in lib["ranking"][:10]},
    }
    del net
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "validation", "confirm", "typing"], default="validation")
    ap.add_argument("--config", default="exp003_bottleneck.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    splits = {**SPLITS, **cfg.get("splits_override", {})}
    if args.split not in cfg["scenarios"] or args.split not in splits:
        raise SystemExit(f"split {args.split!r} is not defined in {args.config}")
    n = cfg["scenarios"][args.split]
    base = cfg["seed_base"][args.split]
    if quick_mode():
        # code-path checks use seeds outside every split so they never touch final scenarios
        n, base = 3, 900000 + base
        cfg = {**cfg, "ablation_reps": 1, "controlled_variables": {**cfg["controlled_variables"], "warmup": 2, "iterations": 8}}
    seeds = [(args.split, base + s) for s in range(n)]
    cfg = {**cfg, "split_run": args.split}
    rel = cfg.get("relative_truth_factor")
    with Run(cfg.get("id", "EXP-003"), cfg, tag=args.split, gpu=DEV.type == "cuda") as run:
        peaks = device_peaks(str(DEV))
        run.write_json("device_peaks.json", peaks)
        live = Live(run, total=len(seeds))
        rows = []
        for split, s in seeds:
            sc = make_scenario(s, split, splits)
            r = run_scenario(sc, cfg, peaks)
            r["split"] = split
            (run.dir / "scenarios").mkdir(exist_ok=True)
            (run.dir / "scenarios" / f"scenario_{s:05d}.json").write_text(json.dumps(r))
            sav = np.array(r["truth"]["savings"], dtype=float)
            ok = np.isfinite(sav)
            truth = set(np.where(ok & (sav >= 0.10))[0].tolist())
            inj_pos = {i["pos"] for i in sc["injections"]}
            # partial ablation: the reference median comes from the ablated normal blocks only
            ref = sav[[i for i in range(len(sav)) if ok[i] and i not in inj_pos]] if r["truth"].get("ablated") else sav
            med = float(np.median(ref)) if len(ref) else 0.0
            truth_rel = set(np.where(ok & (sav >= 0.10) & (sav >= (rel or 0) * med))[0].tolist())
            mm = np.array(r["block_shares"]).mean(0)
            rows.append(
                {
                    "split": split,
                    "seed": s,
                    "L": sc["L"],
                    "D": sc["D"],
                    "B": sc["B"],
                    "injected": ";".join(f"{i['pos']}:{i['kind']}:{i['severity']}" for i in sc["injections"]),
                    "true_bottlenecks": ";".join(map(str, sorted(truth))),
                    **({"true_bottlenecks_relative": ";".join(map(str, sorted(truth_rel)))} if rel else {}),
                    "base_ms": r["truth"]["base_ms"],
                    "top_block_by_time": int(mm.argmax()),
                    "top_block_by_saving": int(np.nanargmax(sav)),
                    "max_saving": float(np.nanmax(sav)),
                    "analysis_s": r["analysis_seconds"],
                }
            )
            live.step(
                force=True,
                split=split,
                seed=s,
                L=sc["L"],
                D=sc["D"],
                injected=len(sc["injections"]),
                true_bn=len(truth),
                top_ok=int(mm.argmax()) == int(np.nanargmax(sav)),
                base_ms=r["truth"]["base_ms"],
            )
        run.write_csv("metrics.csv", rows)


if __name__ == "__main__":
    main()
