"""Run the frozen protocol. Use a new directory to retain independent runs."""

import argparse
import gzip
import json
import random
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torchvision
from torch import nn
from torchvision import models

import torchclinic as tc


class Delay(nn.Module):
    def __init__(self, us):
        super().__init__()
        self.us = us

    def forward(self, x):
        if self.us:
            time.sleep(self.us / 1e6)
        return x + 1


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU())
        self.mid = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.ConvTranspose2d(32, 16, 2, 2))
        self.dec = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 2, 1))

    def forward(self, x):
        skip = self.enc(x)
        return self.dec(torch.cat([skip, self.mid(skip)], 1))


VISION = ["resnet18", "resnet50", "mobilenet_v3_small", "efficientnet_b0", "vit_b_16"]
NAMES = VISION + ["TransformerEncoder", "UNet", "MLP", "CNN", "LSTM"]


def make(name):
    if name in VISION:
        return getattr(models, name)(weights=None), torch.randn(1, 3, 224, 224)
    if name == "TransformerEncoder":
        return nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 4, 512, batch_first=True), 3), torch.randn(2, 64, 128)
    if name == "UNet":
        return UNet(), torch.randn(1, 3, 128, 128)
    if name == "MLP":
        return nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 10)), torch.randn(32, 128)
    if name == "CNN":
        return nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.Conv2d(16, 32, 3), nn.AdaptiveAvgPool2d(1)), torch.randn(
            2, 3, 64, 64
        )
    return nn.LSTM(32, 64, 2, batch_first=True), torch.randn(8, 32, 32)


def run(name, seed, mode, width=0, delay=0):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    truth = []
    if width:
        index = random.randrange(width)
        truth = [str(index)] if delay else []
        model = nn.Sequential(*(Delay(delay if i == index else 0) for i in range(width)))
        x = torch.randn(1, 32)
    else:
        model, x = make(name)
    model.eval()
    process = psutil.Process()
    rss = [process.memory_info().rss]
    stop = threading.Event()

    def poll():
        while not stop.wait(0.005):
            rss.append(process.memory_info().rss)

    sampler = threading.Thread(target=poll)
    sampler.start()
    t = time.perf_counter()
    try:
        analyze = tc.Doctor(model).analyze if mode == "old" else lambda x, **kwargs: tc.diagnose(model, x, **kwargs)
        report = analyze(x, warmup=2, iterations=12)
    finally:
        elapsed = time.perf_counter() - t
        stop.set()
        sampler.join()
    rss.append(process.memory_info().rss)
    result = {
        k: report.get(k)
        for k in (
            "environment",
            "config",
            "latency",
            "hook_overhead",
            "bottlenecks",
            "errors",
            "stage_seconds",
            "warmup",
            "iterations",
        )
    }
    result.update(
        name=name,
        seed=seed,
        mode=mode,
        width=width,
        delay=delay,
        truth=truth,
        shape=list(x.shape),
        torch_threads=torch.get_num_threads(),
        torchvision=torchvision.__version__,
        numpy=np.__version__,
        rss=rss,
        wall_s=elapsed,
        shares={n: v["share_samples"] for n, v in report["timing"].items()},
    )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("mode", choices=["old", "new", "suite"])
    args = ap.parse_args()
    torch.set_num_threads(2)
    with gzip.open(args.out, "xt", encoding="utf-8") as stream:
        for seed in [31, 32, 33]:
            jobs = (
                [(n, 0, 0) for n in NAMES] + [("synthetic", w, d) for w in (4, 8, 16) for d in (0, 20, 1000)]
                if args.mode == "suite"
                else [("MLP", 0, 0)]
            )
            for name, width, delay in jobs:
                print(seed, name, width, delay, flush=True)
                row = run(name, seed, args.mode, width, delay)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()


if __name__ == "__main__":
    main()
