"""CPU mode comparison. Run from a checkout with the editable package installed."""

import argparse
import gzip
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

MODES = ("standard", "fast", "adaptive")
ORDERS = list(itertools.permutations(MODES))
ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    "MLP",
    "CNN",
    "LSTM",
    "UNet",
    "TransformerEncoder",
    "resnet18",
    "resnet50",
    "mobilenet_v3_large",
    "efficientnet_b0",
    "vit_b_16",
]


def worker(name, i, output):
    import numpy as np
    import torch
    import torchvision
    from run import Delay, make
    from torch import nn

    import torchclinic as tc

    if ROOT / "src" not in Path(tc.__file__).resolve().parents:
        raise RuntimeError("Run python -m pip install -e . in this checkout first.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tc.diagnose(nn.Sequential(nn.Linear(4, 4)), torch.ones(1, 4), fast=True)
    seed = (20261300 if name == "synthetic" else 20261227) + i
    torch.manual_seed(seed)
    np.random.seed(seed)
    truth = []
    if name == "synthetic":
        truth = [str(i % 6)] if i < 20 else []
        model = nn.Sequential(*(Delay(1000 if str(j) in truth else 0) for j in range(6)))
        x = torch.ones(1, 32)
    elif name == "mobilenet_v3_large":
        model = torchvision.models.mobilenet_v3_large(weights=None)
        x = torch.randn(1, 3, 224, 224)
    else:
        model, x = make(name)
        x = x[:1]
    model.eval()
    rows = {}
    for mode in ORDERS[i % 6]:
        state = torch.get_rng_state()
        start = time.perf_counter()
        report = tc.diagnose(model, x, fast=mode == "fast", adaptive=mode == "adaptive")
        seconds = time.perf_counter() - start
        if report.get("errors") or not torch.equal(state, torch.get_rng_state()) or model.training:
            raise RuntimeError(f"{name} {mode} failed stage or state check: {report.get('errors')}")
        b = report["bottlenecks"]
        top = [r["layer"] for r in b["ranking"] if r["layer"] != "(root)"][:3]
        if not top:
            raise RuntimeError("No child modules measured")
        rows[mode] = dict(seconds=seconds, top=top, report=report.to_dict())
    data = dict(
        name=name,
        seed=seed,
        shape=list(x.shape),
        truth=truth,
        order=list(rows),
        modes=rows,
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        numpy=np.__version__,
    )
    with gzip.open(output, "xt", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False)


def summarize(paths):
    real = []
    scores = {mode: dict(tp=0, fp=0, fn=0, tn=0) for mode in MODES}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf8") as f:
            data = json.load(f)
        base = data["modes"]["standard"]
        for mode, row in data["modes"].items():
            b = row["report"]["bottlenecks"]
            if data["name"] == "synthetic":
                predicted = set(b["flagged"])
                for key in [str(j) for j in range(6)] + ["(root)"]:
                    actual = key in data["truth"]
                    scores[mode][("t" if actual == (key in predicted) else "f") + ("p" if key in predicted else "n")] += 1
                continue
            real.append(
                dict(
                    model=data["name"],
                    mode=mode,
                    seconds=row["seconds"],
                    reduction=1 - row["seconds"] / base["seconds"],
                    top1=row["top"][0] == base["top"][0],
                    overlap=len(set(row["top"]) & set(base["top"])) / len(base["top"]),
                    extended=bool(row["report"].get("adaptive", {}).get("extended")),
                    candidates=len(b["rank_candidates"]),
                )
            )

    def ratio(a, b):
        return a / b if b else None

    for s in scores.values():
        tp, fp, fn, tn = (s[k] for k in ("tp", "fp", "fn", "tn"))
        s.update(
            precision=ratio(tp, tp + fp),
            recall=ratio(tp, tp + fn),
            f1=ratio(2 * tp, 2 * tp + fp + fn),
            fpr=ratio(fp, fp + tn),
            fnr=ratio(fn, fn + tp),
        )
    result = []
    for model in ["all", *MODELS]:
        for mode in MODES:
            group = [r for r in real if r["mode"] == mode and model in ("all", r["model"])]
            if group:
                result.append(
                    dict(
                        model=model,
                        mode=mode,
                        n=len(group),
                        median_seconds=median(r["seconds"] for r in group),
                        median_reduction=median(r["reduction"] for r in group),
                        top1_matches=sum(r["top1"] for r in group),
                        median_top3_overlap=median(r["overlap"] for r in group),
                        extensions=sum(r["extended"] for r in group),
                        median_candidates=median(r["candidates"] for r in group),
                    )
                )
    return dict(real=result, synthetic=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        name, index, path = args.worker
        worker(name, int(index), path)
        return
    out = args.out or ROOT / "reports" / time.strftime("EXP-025-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    jobs = (
        [("MLP", 0), ("synthetic", 0), ("synthetic", 20)]
        if args.smoke
        else [(name, i) for name in MODELS for i in range(6)] + [("synthetic", i) for i in range(30)]
    )

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    meta = dict(
        commit=git("rev-parse", "HEAD"),
        changes=git("status", "--short"),
        python=sys.version,
        platform=platform.platform(),
        smoke=args.smoke,
        jobs=jobs,
        orders=ORDERS,
    )
    (out / "environment.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    (out / "protocol.md").write_bytes(Path(__file__).with_suffix(".md").read_bytes())
    print(out, flush=True)
    paths = []
    for j, (name, i) in enumerate(jobs, 1):
        print(f"[{j}/{len(jobs)}] {name} {i}", flush=True)
        path = out / f"{name}-{i}.json.gz"
        with (out / "stderr.log").open("a") as log:
            subprocess.run(
                [sys.executable, __file__, "--worker", name, str(i), str(path)],
                check=True,
                stderr=log,
                env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=""),
            )
        paths.append(path)
    summary = summarize(paths)
    summary["smoke"] = args.smoke
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(out / "summary.json")


if __name__ == "__main__":
    main()
