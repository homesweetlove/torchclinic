"""Monitor gradient / update statistics during training (fixed + adaptive detectors)."""

import torch
from torch import nn

from torchclinic import Doctor

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.05)
doctor = Doctor(model, device="cpu")
for _step in range(200):
    x, y = torch.randn(64, 32), torch.randint(0, 10, (64,))
    loss = nn.functional.cross_entropy(model(x), y)
    opt.zero_grad()
    with doctor.monitor_training(loss):
        loss.backward()
        opt.step()
report = doctor.training_report()
print(report["stability"]["events"][:5] if report["stability"].get("events") else "no stability events")
report.recommendations()
