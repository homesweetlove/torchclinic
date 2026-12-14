"""Regression values that must not change silently (exact, deterministic)."""

import torch
import torchvision

from torchclinic.analyzers.structure import analyze_structure
from torchclinic.profilers.census import OpCensus


def test_resnet18_param_and_flop_counts():
    m = torchvision.models.resnet18(weights=None).eval()
    s = analyze_structure(m, torch.randn(1, 3, 224, 224))
    assert s["total_params"] == 11689512
    c = OpCensus(m)
    c.run(torch.randn(1, 3, 224, 224), saved_activations=False)
    flops = c.summary()["total"]["flops"]
    # PyTorch flop_counter convention: 2 FLOPs per MAC; ResNet-18 ~1.81 GMACs (conv + fc)
    assert abs(flops / 2 - 1.814e9) / 1.814e9 < 0.01


def test_mobilenet_v3_small_params():
    m = torchvision.models.mobilenet_v3_small(weights=None).eval()
    assert analyze_structure(m, torch.randn(1, 3, 224, 224))["total_params"] == 2542856
