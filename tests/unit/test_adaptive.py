import json

import numpy as np
import pytest
import torch
from torch import nn

from torchclinic import diagnose
from torchclinic.algorithms.confidence import hook_interval, rank_candidates
from torchclinic.cli.main import main
from torchclinic.core import doctor
from torchclinic.visualization.html import render_html


def test_candidates():
    x = np.tile([0.7, 0.1, 0.098, 0.01], (10, 1))
    names = ["(root)", "a", "b", "c"]
    assert rank_candidates(names, x, x) == ["a", "b"]
    x[:, 2] = 0.05
    assert rank_candidates(names, x, x) == ["a"]
    x[0, 2] = 0.15
    assert rank_candidates(names, x, x) == ["a", "b"]


@pytest.mark.parametrize("extend", [True, False])
def test_budget(monkeypatch, extend):
    m = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
    if extend:
        monkeypatch.setattr(doctor, "rank_candidates", lambda *args: ["0", "1"])
    else:
        m = nn.Sequential(nn.Linear(4, 4))
    r = diagnose(m, torch.ones(2, 4), adaptive=True)
    assert not r.get("errors")
    n = 30 if extend else 10
    assert r["adaptive"]["extended"] is extend
    assert r["latency"]["n"] == 10
    assert r["bottlenecks"]["iterations"] == r["adaptive"]["module_passes"] == n
    assert len(r["hook_overhead"]["hooked_root_times_ms"]) == n
    assert r["timing"]["0"]["calls_per_iter"] == 1
    assert "Adaptive mode" in r.summary(False) and "Adaptive mode" in render_html(r)
    assert all(not module._forward_hooks for module in m.modules())


def test_cli(tmp_path):
    args = [
        "analyze",
        "--model",
        "torch.nn:ReLU",
        "--input-shape",
        "2,4",
        "--device",
        "cpu",
        "--adaptive",
        "--out",
        str(tmp_path),
    ]
    assert main(args) == 0
    assert json.loads((tmp_path / "report.json").read_text())["adaptive"]["module_passes"] == 10
    for extra in (["--fast"], ["--iterations", "20"]):
        with pytest.raises(SystemExit):
            main(args + extra)


def test_hook_lists_and_warning(monkeypatch):
    assert hook_interval([2.0] * 10, [1.0] * 10, 200, 0) == [1.0, 1.0]
    assert hook_interval(np.ones((10, 1)), [1.0] * 10, 200, 0) is None
    monkeypatch.setattr(doctor, "hook_interval", lambda *args: [-0.3, 0.4])
    r = diagnose(nn.ReLU(), torch.ones(2, 4), fast=True)
    assert "Wide hook interval" in " ".join(r["notes"])
    assert "Wide interval" in render_html(r)


def test_initial_oom():
    class Failing(nn.Module):
        def forward(self, x):
            raise MemoryError("injected")

    with pytest.raises(MemoryError, match="initial forward.*batch size.*injected"):
        diagnose(Failing(), torch.ones(1))


def test_stage_oom(monkeypatch):
    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("injected")

    monkeypatch.setattr(doctor, "measure_latency", fail)
    m = nn.ReLU()
    with pytest.raises(torch.cuda.OutOfMemoryError, match="latency.*batch size.*injected"):
        diagnose(m, torch.ones(1))
    assert m.training and not m._forward_hooks
