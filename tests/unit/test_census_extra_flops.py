"""FLOP accounting for ops outside PyTorch's flop_counter registry."""

from __future__ import annotations

import torch
from torch import nn

from torchclinic.profilers.census import OpCensus


def _totals(model: nn.Module, inputs: object) -> dict:
    c = OpCensus(model)
    c.run(inputs)
    s = c.summary()
    return {**s["total"], "unsupported": s["unsupported_ops"]}


def test_fused_mha_matches_decomposed_path() -> None:
    torch.manual_seed(0)
    mha = nn.MultiheadAttention(64, 4, batch_first=True)
    x = torch.randn(2, 16, 64)
    mha.eval()
    with torch.no_grad():
        fused = _totals(mha, (x, x, x))
    mha.train()  # training mode takes the decomposed (matmul) path
    decomposed = _totals(mha, (x, x, x))
    assert fused["flops"] > 0
    assert fused["flops"] == decomposed["flops"]
    assert not fused["unsupported"]


def test_cross_attention_lengths() -> None:
    mha = nn.MultiheadAttention(32, 2, batch_first=True).eval()
    q, kv = torch.randn(3, 5, 32), torch.randn(3, 11, 32)
    with torch.no_grad():
        fused = _totals(mha, (q, kv, kv))
    mha.train()
    assert fused["flops"] == _totals(mha, (q, kv, kv))["flops"]


def test_norm_pool_and_data_movement_are_not_unsupported() -> None:
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(10, 8)
            self.ln = nn.LayerNorm(8)
            self.bn = nn.BatchNorm2d(3)
            self.pool = nn.MaxPool2d(2)

        def forward(self, idx: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
            a = self.ln(self.emb(idx)).mean()
            b = self.pool(self.bn(img))
            return torch.cat([b.flatten(), a.reshape(1)]).softmax(0)

    net = Net().eval()
    img = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        t = _totals(net, (torch.tensor([[1, 2, 3]]), img))
    assert not t["unsupported"]
    # layer norm (24) + mean (24) + batch norm (192) + pool (192) + softmax (49) input elements
    assert t["flops_pointwise"] >= 24 + 24 + 192 + 192 + 49
