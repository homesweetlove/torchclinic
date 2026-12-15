import math

import torch
from torch import nn

from torchclinic.analyzers.gradient import TrainingMonitor


def train(monitor, model, opt, steps, lr_jump_at=None, nan_at=None):
    torch.manual_seed(0)
    for s in range(steps):
        x = torch.randn(32, 8)
        y = torch.randn(32, 1)
        if lr_jump_at is not None and s == lr_jump_at:
            for g in opt.param_groups:
                g["lr"] = 50.0
        loss = ((model(x) - y) ** 2).mean()
        if nan_at is not None and s == nan_at:
            loss = loss * float("nan")
        opt.zero_grad()
        with monitor.step(loss):
            loss.backward()
            opt.step()


def test_nonfinite_detected_immediately():
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))
    mon = TrainingMonitor(m)
    train(mon, m, torch.optim.SGD(m.parameters(), lr=0.01), 10, nan_at=6)
    assert mon.first_detection[("nonfinite", "both")] == 6


def test_adaptive_detects_explosion_after_lr_jump():
    m = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 1))
    mon = TrainingMonitor(m, warmup_steps=15)
    train(mon, m, torch.optim.SGD(m.parameters(), lr=0.01), 60, lr_jump_at=30)
    kinds = {(e.kind, e.detector) for e in mon.events if e.step >= 30}
    assert any(k[1] == "adaptive" for k in kinds)
    assert not any(e.detector == "adaptive" and e.step < 30 for e in mon.events)
    s = mon.summary()
    assert s["steps"] == 60 and len(s["losses"]) == 60
    assert all(math.isfinite(v) or v is None for v in s["update_ratios"]["0.weight"][1:3])
