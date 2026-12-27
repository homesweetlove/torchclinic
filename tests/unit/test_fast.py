import json

import numpy as np
import pytest
import torch
from torch import nn

from torchclinic import diagnose
from torchclinic.algorithms.confidence import hook_interval
from torchclinic.cli.main import main
from torchclinic.core.result import AnalysisResult
from torchclinic.visualization.html import render_html


def test_ratio_interval():
    assert hook_interval(np.ones(30), [2.0] * 30, 500, 42) == [-0.5, -0.5]
    x = np.arange(1.0, 31.0)
    ci = hook_interval(x, x.tolist(), 500, 42)
    assert ci == hook_interval(x, x.tolist(), 500, 42)
    assert ci[0] < 0 < ci[1]
    assert hook_interval(x, [1.0] * 9, 500, 42) is None
    assert hook_interval(x, [0.0] * 30, 500, 42) is None
    assert hook_interval(x, x.tolist(), 99, 42) is None


@pytest.mark.parametrize("options,n", [({}, 30), ({"fast": True}, 10), ({"fast": True, "iterations": 4}, 4)])
def test_measurement_budget(options, n):
    r = diagnose(nn.Sequential(nn.Linear(8, 8), nn.ReLU()), torch.ones(1, 8), **options)
    assert not r.get("errors")
    assert r["latency"]["n"] == r["bottlenecks"]["iterations"] == n
    assert r["warmup"] == 3
    ho = r["hook_overhead"]
    assert len(ho["hooked_root_times_ms"]) == n
    assert (ho["overhead_ratio_ci95"] is None) == (n < 10)
    assert ho["overhead_ratio"] == pytest.approx(ho["hooked_root_ms_p50"] / r["latency"]["p50"] - 1)
    assert ("Fast mode" in render_html(r)) == options.get("fast", False)
    assert "within-run 95% CI" in r.summary(False)
    assert "Within-run 95% CI" in render_html(r)


def test_json_evidence(tmp_path):
    layers = {
        "low": {"removable_fraction": 1.0, "removable_units": [0], "evidence_sufficient": False},
        "ok": {"removable_fraction": 0.5, "removable_units": [1], "evidence_sufficient": True},
    }
    groups = [{"evidence": "insufficient", "removable_fraction": 1.0}, {"evidence": "moderate", "removable_fraction": 0.5}]
    r = AnalysisResult({"activations": {"layers": layers}, "efficiency": {"groups": groups}})
    path = r.save(tmp_path / "out.json")
    out = json.loads(path.read_text())
    assert out["activations"]["layers"]["low"]["removable_fraction"] is None
    assert out["activations"]["layers"]["low"]["removable_units"] is None
    assert out["activations"]["layers"]["ok"] == layers["ok"]
    assert [g["removable_fraction"] for g in out["efficiency"]["groups"]] == [None, 0.5]
    assert groups[0]["removable_fraction"] == layers["low"]["removable_fraction"] == 1.0


def test_fast_cli(tmp_path):
    args = [
        "analyze",
        "--model",
        "torch.nn:ReLU",
        "--input-shape",
        "1,8",
        "--device",
        "cpu",
        "--fast",
        "--seed",
        "7",
        "--out",
        str(tmp_path),
    ]
    assert main(args) == 0
    data = json.loads((tmp_path / "report.json").read_text())
    assert data["fast"] and data["inference_only"]
    assert data["config"]["seed"] == 7
    assert data["iterations"] == 10
    with pytest.raises(SystemExit, match="inference only"):
        main(args + ["--mode", "detailed"])
