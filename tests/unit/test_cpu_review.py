"""Regression cases motivated by the CPU validation report."""

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from torchclinic import diagnose, diagnostics
from torchclinic.cli.main import main
from torchclinic.core import env
from torchclinic.profilers import memory
from torchclinic.visualization.html import render_html


def test_cli_env(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert main(["env"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["cuda_available"] is False
    assert data["system_memory_total"] is None


def test_cli_export(tmp_path):
    args = [
        "analyze",
        "--model",
        "torch.nn:ReLU",
        "--device",
        "cpu",
        "--input-shape",
        "2,4",
        "--iterations",
        "2",
        "--warmup",
        "1",
        "--activation-batches",
        "1",
        "--no-trials",
        "--out",
        str(tmp_path),
    ]
    assert main(args) == 0
    for ext in ("csv", "html", "json"):
        assert (tmp_path / f"report.{ext}").stat().st_size
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["latency"]["n"] == 2


@pytest.mark.parametrize("shape", ["2,0", "1,x"])
def test_cli_invalid_shape(shape):
    with pytest.raises(SystemExit, match="positive"):
        main(["analyze", "--model", "torch.nn:ReLU", "--input-shape", shape])


@pytest.mark.parametrize("available", [True, False])
def test_cpu_memory(monkeypatch, available):
    samples = iter([1024, 1280])
    mock = SimpleNamespace(Process=lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=next(samples))))
    monkeypatch.setitem(sys.modules, "psutil", mock if available else None)
    model = nn.Identity()
    cpu = torch.device("cpu")
    out = memory.dynamic_memory(model, torch.ones(2, 4, dtype=torch.float32), cpu, train_step=False)
    assert out["output_bytes"]["value"] == 32
    assert out["inference_peak_allocated"]["kind"] == "unavailable"
    assert out["process_rss"]["value"] == (1280 if available else None)
    assert out["process_rss_delta"]["value"] == (256 if available else None)
    assert memory.batch_scaling(model, None, [1, 2], cpu)["available"] is False


def test_driver_probe(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="  123\n"))
    assert env._run(["probe"]) == "123"

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("probe", 10)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert env._run(["probe"]) is None


def test_pooling_preserves_rank_without_claiming_overhead():
    timing = {"layer": {"exclusive_ms": {"mean": 10.0}}}
    census = {
        "exclusive": {"layer": {"flops_pointwise": 1000.0, "bytes_read": 4000.0}},
        "op_histogram": {"layer": {"aten.max_pool2d_with_indices": 1}},
    }
    peaks = {"flops": 1e12, "bandwidth": 1e10}
    shares = (["layer"], np.ones((30, 1)))
    before = diagnostics.detect(timing, shares, {"exclusive": census["exclusive"]}, peaks)["ranking"][0]
    after = diagnostics.detect(timing, shares, census, peaks)["ranking"][0]
    assert before["type"] == "overhead"
    assert after["type"] == "unknown"
    for key in ("rank", "share_ci", "flagged", "exclusive_ms"):
        assert before[key] == after[key]


def test_low_evidence_and_partial_report(capsys):
    report = diagnose(nn.Sequential(nn.Linear(4, 4), nn.ReLU()), torch.ones(1, 4), iterations=2, warmup=1, verbose=True)
    assert "stage latency" in capsys.readouterr().out
    assert report["activations"]["layers"]
    assert all(row["act_removable_fraction"] is None for row in report.layer_table())
    report.data["errors"] = [{"stage": "<memory>", "error": "failure"}]
    summary = report.summary(print_out=False)
    assert "Partial report" in summary.splitlines()[1]
    assert "removable candidates: N/A" in summary
    html = render_html(report)
    assert "Failed stages: &lt;memory&gt;" in html
    assert "<td class='n'>N/A</td><td class='n'></td><td>no</td>" in html


def test_low_evidence_suppresses_savings():
    activation = {"units": 4, "family": "linear", "removable_fraction": 1.0, "evidence_sufficient": False}
    result = diagnostics.analyze_efficiency({}, None, {"layers": {"layer": activation}}, None, None)
    group = result["groups"][0]
    assert group["evidence"] == "insufficient"
    assert group["est_saving_ms"] is None
    assert group["est_saving_share"] is None
