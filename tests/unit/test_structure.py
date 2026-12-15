import torch
from torch import nn

from torchclinic.analyzers.structure import analyze_structure


class Weird(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(8, 16)
        self.conv = nn.Conv1d(16, 16, 1, bias=True)
        self.bn = nn.BatchNorm1d(16)
        self.l1 = nn.Linear(16, 16)
        self.l2 = nn.Linear(16, 16)
        self.unused = nn.Linear(100, 100)
        self.head = nn.Linear(16, 8)
        self.head.weight = self.emb.weight.T.contiguous().T if False else self.head.weight
        self.tied = nn.Linear(16, 8)
        self.tied.weight = self.head.weight

    def forward(self, x):
        h = self.emb(x).unsqueeze(-1)
        h = self.bn(self.conv(h)).squeeze(-1)
        h = self.l2(self.l1(h))
        return self.head(h) + self.tied(h)


def test_structure_rules():
    s = analyze_structure(Weird().eval(), torch.randn(4, 8))
    rules = {(c["rule"], c["layer"]) for c in s["inefficiency_candidates"]}
    assert ("unused_module", "unused") in rules
    assert ("bias_before_batchnorm", "conv") in rules
    assert ("consecutive_linear", "l1") in rules
    assert "head.weight" in s["shared_parameters"]
    m = Weird()
    uniq = sum(p.numel() for p in m.parameters())
    assert s["total_params"] == uniq
    assert s["layers"]["l1"]["output_shape"][0] == [4, 16]


def test_repeated_blocks(nested):
    s = analyze_structure(nested, torch.randn(2, 8))
    assert any(r["count"] == 2 and r["type"] == "Block" for r in s["repeated_blocks"])


class _Enc(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.TransformerEncoderLayer(16, 2, 32, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.attn = nn.MultiheadAttention(16, 2, batch_first=True)
        self.blocks = nn.ModuleList([nn.Linear(16, 16), nn.Linear(16, 16)])
        self.spare = nn.ModuleList([nn.Linear(16, 16)])

    def forward(self, x):
        h = self.encoder(x)
        h = self.attn(h, h, h, need_weights=False)[0]
        for b in self.blocks:
            h = b(h)
        return h


def test_unused_module_ignores_containers_and_fused_builtins():
    m = _Enc().eval()
    with torch.no_grad():
        s = analyze_structure(m, torch.randn(2, 5, 16))
    flagged = {c["layer"] for c in s["inefficiency_candidates"] if c["rule"] == "unused_module"}
    # ModuleList that ran through its children, MHA.out_proj and Transformer fast-path
    # internals are not unused; the never-called ModuleList is.
    assert flagged == {"spare"}
