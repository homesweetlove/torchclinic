import json
import random

import numpy as np
import pytest
import torch
from torch import nn

import torchclinic as tc


def test_quick(tmp_path, capsys):
    model = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Linear(5, 2))
    model[1].eval()
    grad = model[0].weight.grad = torch.ones_like(model[0].weight)
    sample = torch.randn(4, 3, requires_grad=True)
    report = tc.diagnose(model, sample, iterations=4, warmup=1)
    assert not report.get("errors")
    assert report["latency"]["n"] == 4 and report["memory"]["dynamic"]["inference_peak_allocated"]["value"] is None
    assert report["activations"]["total_units"] > 0
    assert not any(a.get("correlation_measured") for a in report["activations"]["layers"].values())
    assert "latency_train" not in report.data and "trials" not in report.data
    assert model.training and not model[1].training and model[0].weight.grad is grad and sample.grad is None
    report.show()
    assert "p50" in capsys.readouterr().out
    assert json.loads(report.save(tmp_path / "x.json").read_text())["iterations"] == 4
    assert report.save(tmp_path / "x.html").is_file()


class Stateful(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.ReLU()
        self.register_buffer("counter", torch.zeros(()))

    def forward(self, x, y, fail=False):
        random.random()
        np.random.rand()
        self.counter.add_(1)
        z = self.block(self.block(x + y)) + torch.rand_like(x)
        if fail:
            raise ValueError("bad input")
        return z


@pytest.mark.parametrize("kind", ["tuple", "dict", "fail"])
def test_state(kind):
    m = Stateful()
    x = torch.ones(2, 3)
    rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
    if kind == "fail":
        with pytest.raises(ValueError, match="sample_input"):
            tc.diagnose(m, dict(x=x, y=x, fail=True))
    else:
        r = tc.diagnose(m, (x, x) if kind == "tuple" else dict(x=x, y=x), iterations=3)
        assert r["timing"]["block"]["calls_per_iter"] == 2
    assert not m.counter.item() and m.training
    assert all(not b._forward_hooks and not b._forward_pre_hooks for b in m.modules())
    assert torch.equal(rng[0], torch.get_rng_state()) and rng[1] == random.getstate()
    assert np.array_equal(rng[2][1], np.random.get_state()[1]) and rng[2][2:] == np.random.get_state()[2:]


def test_boundaries():
    with pytest.raises(ValueError, match="warmup"):
        tc.diagnose(nn.Identity(), torch.ones(1), warmup=-1)
    with pytest.raises(ValueError, match="tensor"):
        tc.diagnose(nn.Identity(), {})
    with pytest.raises(TypeError, match="Module"):
        tc.diagnose(None, torch.ones(1))


def test_safe_render(tmp_path):
    model = nn.Sequential()
    model.add_module("<script>alert(1)</script>", nn.ReLU())
    r = tc.diagnose(model, torch.ones(1, 3), iterations=2, warmup=0)
    html = r.save(tmp_path / "report.html").read_text(encoding="utf-8")
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    assert "Latency distribution" in html and "CUDA inference peak" in html
    assert "process_rss" in html and "N/A" in html
    assert all(x["category"] != "pruning" and "tensor cores" not in x["action"] for x in r["recommendations"])
    assert all(x["effect_kind"] == "unverified" for x in r["recommendations"])
    assert all(x["saved_activation_bytes"] is None for x in r.layer_table())
    with pytest.raises(ValueError, match="unsupported export"):
        r.save(tmp_path / "x.bin")


def test_legacy_console(monkeypatch):
    import io
    import sys

    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    r = tc.AnalysisResult({"model_name": "신경망", "notes": ["CI ≥ 10%"]})
    r.show()
    stream.flush()
    assert b"CI " in stream.buffer.getvalue() and b"10%" in stream.buffer.getvalue()
    assert r.to_dict()["model_name"] == "신경망"


def test_json_keeps_private_module_names():
    m = nn.Sequential()
    m.add_module("_hidden", nn.Linear(3, 3))
    r = tc.diagnose(m, torch.ones(2, 3), iterations=3)
    data = r.to_dict()
    assert "_hidden" in data["timing"]
    assert "_single_iter" not in data and "_share_matrix" not in data
