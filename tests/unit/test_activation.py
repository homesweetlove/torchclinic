import torch
from torch import nn

from torchclinic import AnalysisConfig
from torchclinic.analyzers.activation import ActivationAnalyzer


def dead_mlp(dead=(0, 3, 5), dup=(7, 8), const=10):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    with torch.no_grad():
        for i in dead:
            m[0].weight[i].zero_()
            m[0].bias[i] = -1.0
        m[0].weight[dup[1]] = m[0].weight[dup[0]]
        m[0].bias[dup[1]] = m[0].bias[dup[0]]
        m[0].weight[const].zero_()
        m[0].bias[const] = 0.5
    return m


def batches(n, bs=64):
    g = torch.Generator().manual_seed(1)
    return [torch.randn(bs, 16, generator=g) for _ in range(n)]


def test_dead_constant_redundant_detected():
    m = dead_mlp()
    a = ActivationAnalyzer(m, AnalysisConfig(), torch.device("cpu"))
    a.observe(batches(50))  # 3200 samples -> 3/n < 1e-3
    r = a.results()["layers"]["1"]
    assert set(r["dead_units"]) == {0, 3, 5}
    assert 10 in r["constant_units"]
    assert 8 in r["redundant_units"] or 7 in r["redundant_units"]
    assert r["evidence_sufficient"]
    assert r["fold_stability"] == 1.0


def test_single_batch_never_dead():
    m = dead_mlp()
    a = ActivationAnalyzer(m, AnalysisConfig(), torch.device("cpu"))
    a.observe(batches(1))
    r = a.results()["layers"]["1"]
    assert r["dead_units"] == []
    assert set(r["never_active_units"]) >= {0, 3, 5}
    assert not r["evidence_sufficient"]


def test_hooks_removed():
    m = dead_mlp()
    a = ActivationAnalyzer(m, AnalysisConfig(), torch.device("cpu"))
    a.observe(batches(2))
    assert not m[1]._forward_hooks


def test_design_effect_penalises_clustered_order():
    """Class-sorted (clustered) batches must reduce the effective sample size."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 32), nn.ReLU())
    g = torch.Generator().manual_seed(3)
    centers = torch.randn(10, 16, generator=g) * 3
    iid = [centers[torch.randint(0, 10, (64,), generator=g)] + torch.randn(64, 16, generator=g) for _ in range(40)]
    clustered = [centers[i % 10].expand(64, 16) + torch.randn(64, 16, generator=g) for i in range(40)]
    res = {}
    for name, bs in (("iid", iid), ("clustered", clustered)):
        a = ActivationAnalyzer(m, AnalysisConfig(), torch.device("cpu"))
        a.observe(bs)
        res[name] = a.results()["layers"]["1"]
    assert res["iid"]["design_effect"] < 2.0
    assert res["clustered"]["design_effect"] > 5.0
    assert res["clustered"]["effective_samples"] < res["iid"]["effective_samples"]


def test_histogram_tiny_float32_range() -> None:
    """Regression (EXP-001, MobileNetV3): float32 activations with a range of a few ULPs."""
    import torch
    from torch import nn

    from torchclinic import AnalysisConfig
    from torchclinic.analyzers.activation import ActivationAnalyzer

    class Const(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.full((x.shape[0], 4), 1e8, dtype=torch.float32)
            out[0, 0] = torch.nextafter(torch.tensor(1e8), torch.tensor(2e8))
            return out

    m = nn.Sequential(nn.Linear(3, 3), Const(), nn.ReLU())
    a = ActivationAnalyzer(m, AnalysisConfig(), torch.device("cpu"))
    a.observe([torch.randn(8, 3) for _ in range(3)])
    assert a.results()["layers"]
