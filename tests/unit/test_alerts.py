import numpy as np
import torch
from torch import nn

from torchclinic.algorithms.bottleneck import detect, qualify_alerts
from torchclinic.algorithms.confidence import block_bootstrap_indices, bootstrap_shares
from torchclinic.core.utils import ModelStateGuard


def test_qualify():
    names = ["(root)", "a", "b", "c", "d"]
    values = [0.11, 0.47, 0.14, 0.14, 0.14]
    b = detect({k: {"exclusive_ms": {"mean": v}} for k, v in zip(names, values)}, (names, np.tile(values, (30, 1))), None, None)
    qualify_alerts(b, {"hooked_root_ms_p50": 1, "unhooked_ms_p50": 0.9})
    assert set(b["raw_flagged"]) == set(names)
    assert b["flagged"] == ["a"]
    assert b["alert_threshold"] == 0.375


def test_chunked_identical():
    x = np.random.default_rng(13).normal(size=(128, 800))
    idx = block_bootstrap_indices(128, 25, 5, np.random.default_rng(0))
    np.testing.assert_array_equal(bootstrap_shares(x, reps=25), x[idx].mean(axis=1))


def test_backward_preserves_gradient_alias():
    m = nn.Linear(2, 1)
    grad = m.weight.grad = torch.ones_like(m.weight)
    with ModelStateGuard(m):
        m(torch.ones(2, 2)).sum().backward()
    assert m.weight.grad is grad and torch.equal(grad, torch.ones_like(grad))
