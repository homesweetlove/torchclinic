"""Analyse a torchvision ResNet-18 and write JSON / CSV / HTML reports.

python examples/quickstart.py --device cpu --out reports/resnet18
"""

import argparse

import torch
import torchvision

from torchclinic import AnalysisConfig, Doctor

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out", default="reports/resnet18")
a = ap.parse_args()

model = torchvision.models.resnet18(weights=None)
x = torch.randn(8, 3, 224, 224)
doctor = Doctor(model, AnalysisConfig(mode="standard", warmup=5, iterations=30), device=a.device, name="resnet18")
result = doctor.analyze(x, extra_batches=[torch.randn(8, 3, 224, 224) for _ in range(8)])
result.summary()
result.recommendations()
print(result.export_all(a.out))
