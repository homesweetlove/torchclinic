import json
import subprocess
import sys

import pytest
import torch
from conftest import checksum, cuda_only
from torch import nn

from torchclinic import AnalysisConfig, Doctor


def _assert_untouched(model, before, modes, grads):
    after = checksum(model)
    assert before.keys() == after.keys()
    for k in before:
        assert torch.equal(before[k], after[k]), k
    assert {m: m.training for m in model.modules()} == modes
    for p, g in zip(model.parameters(), grads):
        assert (p.grad is None and g is None) or torch.equal(p.grad, g)
    for m in model.modules():
        assert not m._forward_hooks and not m._forward_pre_hooks and not m._backward_hooks


def _run(model, x, device="cpu", **kw):
    model = model.to(device)
    model.train()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    before = checksum(model)
    modes = {m: m.training for m in model.modules()}
    grads = [p.grad.clone() for p in model.parameters()]
    res = Doctor(model, AnalysisConfig(warmup=2, iterations=8, bootstrap=100)).analyze(x, **kw)
    _assert_untouched(model, before, modes, grads)
    assert not res.get("errors"), res.get("errors")
    return res


def test_mlp_cpu_end_to_end(tmp_path, nested):
    res = _run(nested, torch.randn(16, 8), extra_batches=[torch.randn(16, 8) for _ in range(3)])
    assert res["structure"]["total_params"] == sum(p.numel() for p in nested.parameters())
    assert res["latency"]["n"] == 8
    paths = res.export_all(tmp_path)
    data = json.loads(paths["json"].read_text())
    assert "bottlenecks" in data and "recommendations" in data
    assert "<svg" in paths["html"].read_text() and "http" not in paths["html"].read_text().split("<body>")[0]
    assert paths["csv"].read_text().startswith("layer,")
    res.summary(print_out=False)


def test_batchnorm_running_stats_preserved():
    m = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2))
    _run(m, torch.randn(4, 3, 16, 16), trials=False)


def test_lstm_and_tuple_inputs():
    class Seq(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(50, 16)
            self.lstm = nn.LSTM(16, 32, batch_first=True)
            self.fc = nn.Linear(32, 3)

        def forward(self, tokens, mask):
            h, _ = self.lstm(self.emb(tokens))
            return self.fc((h * mask.unsqueeze(-1)).mean(1))

    res = _run(Seq(), (torch.randint(0, 50, (4, 12)), torch.ones(4, 12)), trials=False)
    assert "lstm" in res["timing"]


def test_dict_inputs():
    class D(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(4, 2)

        def forward(self, a, b):
            return self.l(a) + b

    _run(D(), {"a": torch.randn(3, 4), "b": torch.randn(3, 2)}, trials=False)


def test_invalid_inputs():
    with pytest.raises(TypeError):
        Doctor("not a model")
    d = Doctor(nn.Linear(2, 2))
    with pytest.raises(ValueError):
        d.analyze(None)
    with pytest.raises(ValueError):
        d.analyze({"x": 3})
    with pytest.raises(ValueError):
        d.analyze(torch.randn(2, 2), iterations=1)


def test_stage_failure_is_isolated():
    class Bad(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(2, 2)
            self.n = 0

        def forward(self, x):
            return self.l(x)

    res = Doctor(Bad(), AnalysisConfig(warmup=1, iterations=3)).analyze(torch.randn(2, 2), batch_sizes=[1, 2], trials=False)
    assert "latency" in res.data


def test_monitor_training_api():
    m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    doc = Doctor(m)
    for _ in range(5):
        loss = m(torch.randn(8, 4)).pow(2).mean()
        opt.zero_grad()
        with doc.monitor_training(loss):
            loss.backward()
            opt.step()
    rep = doc.training_report()
    assert rep["stability"]["steps"] == 5


def test_analyze_dataset():
    ds = torch.utils.data.TensorDataset(torch.randn(256, 8), torch.zeros(256))
    dl = torch.utils.data.DataLoader(ds, batch_size=32)
    from conftest import Nested

    res = Doctor(Nested(), AnalysisConfig(warmup=1, iterations=4)).analyze_dataset(dl, max_batches=8, trials=False)
    assert any(v["batches"] == 8 for v in res["activations"]["layers"].values())


def test_cli_runs(tmp_path):
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "torchclinic.cli.main",
            "analyze",
            "--model",
            "torchvision:resnet18",
            "--input-shape",
            "2,3,32,32",
            "--device",
            "cpu",
            "--iterations",
            "3",
            "--warmup",
            "1",
            "--activation-batches",
            "1",
            "--no-trials",
            "--quiet",
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert (tmp_path / "report.html").exists()


@cuda_only
def test_cuda_end_to_end(nested):
    res = _run(nested, torch.randn(64, 8, device="cuda"), device="cuda", batch_sizes=[8, 16, 32])
    assert res["memory"]["dynamic"]["inference_peak_allocated"]["kind"] == "measured"
    assert res["memory"]["batch_scaling"]["fit"] is not None
    assert res["device"]["type"] == "cuda"
    assert torch.cuda.memory_allocated() < 512 * 2**20


@cuda_only
def test_lstm_eval_mode_backward_stages_cuda() -> None:
    """cuDNN RNN backward fails in eval mode; backward-based stages must still work
    and the original module modes must be restored (EXP-001 regression)."""
    m = nn.LSTM(16, 32, batch_first=True).cuda().eval()
    x = torch.randn(4, 10, 16, device="cuda")
    r = Doctor(m, AnalysisConfig(warmup=2, iterations=5, backward_timing=True)).analyze(x, trials=False, batch_sizes=[2, 4])
    assert not r.get("errors"), r.get("errors")
    assert r["memory"]["dynamic"]["train_peak_allocated"]["kind"] == "measured"
    assert not m.training
