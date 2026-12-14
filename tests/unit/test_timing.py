import numpy as np
import torch

from torchclinic.profilers.timing import LayerTimer, measure_latency


def test_inclusive_exclusive_consistency(nested):
    x = torch.randn(32, 8)
    t = LayerTimer(nested, torch.device("cpu"))
    t.run(x, warmup=2, iterations=10)
    s = t.summary()
    root_inc = s["(root)"]["inclusive_ms"]["mean"]
    excl_sum = sum(v["exclusive_ms"]["mean"] for v in s.values() if "exclusive_ms" in v)
    # exclusive times partition the root inclusive time (no double counting)
    assert abs(excl_sum - root_inc) / root_inc < 0.05
    assert s["b1"]["inclusive_ms"]["mean"] >= s["b1.fc"]["inclusive_ms"]["mean"]
    assert all(v["calls_per_iter"] == 1 for k, v in s.items() if "calls_per_iter" in v)
    assert not t.handles
    assert not nested.b1.fc._forward_hooks and not nested.b1.fc._forward_pre_hooks


def test_shared_module_calls_aggregated():
    class Shared(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l = torch.nn.Linear(4, 4)

        def forward(self, x):
            return self.l(self.l(x))

    t = LayerTimer(Shared(), torch.device("cpu"))
    t.run(torch.randn(2, 4), 1, 3)
    assert t.summary()["l"]["calls_per_iter"] == 2


def test_latency_stats(nested):
    r = measure_latency(nested, torch.randn(4, 8), torch.device("cpu"), 2, 20)
    assert r["n"] == 20 and r["p50"] <= r["p95"] <= r["p99"] <= r["max"]
    assert np.isfinite(r["cv"])


def test_backward_timing_cpu(nested):
    t = LayerTimer(nested, torch.device("cpu"), leaf_only=True, backward=True)
    t.run(torch.randn(16, 8), 1, 3)
    s = t.summary()
    assert any("backward_ms" in v for v in s.values())
    assert all(p.grad is None for p in nested.parameters())
