"""Regression tests for the defects fixed in the 2026-12-11 code review
(docs/preregistration_v2.md, amendment A1).  Every test fails on the code before
the fix and passes after it, except
``test_extra_batches_from_a_dataloader_still_drop_labels``, which checks that
unchanged behaviour is kept.  CPU only."""

import math
import time
import warnings

import pytest
import torch
from torch import nn

from torchclinic import AnalysisConfig, Doctor
from torchclinic.algorithms.bottleneck import classify
from torchclinic.analyzers.activation import ActivationAnalyzer
from torchclinic.analyzers.gradient import TrainingMonitor
from torchclinic.analyzers.structure import analyze_structure
from torchclinic.core.utils import ModelStateGuard, fmt_num
from torchclinic.profilers.census import OpCensus
from torchclinic.profilers.resource import ResourceMonitor
from torchclinic.profilers.timing import LayerTimer
from torchclinic.recommendations.engine import build_recommendations
from torchclinic.visualization.html import _lines

CPU = torch.device("cpu")


# ---------------------------------------------------------------- timing
class Branchy(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 4)
        self.use_b = False

    def forward(self, x):
        x = self.a(x)
        return self.b(x) if self.use_b else x


def test_timer_keeps_modules_first_reached_in_later_iterations():
    m = Branchy()
    t = LayerTimer(m, CPU)
    t.attach()
    try:
        for use in (False, True, True):
            m.use_b = use
            t.begin_iteration()
            m(torch.randn(2, 4))
            t.end_iteration()
    finally:
        t.detach()
    names, inc = t.matrix("inclusive")
    assert "b" in names  # dropped before: call order was taken from the first iteration only
    j = names.index("b")
    assert inc[0, j] == 0.0 and (inc[1:, j] > 0).all()
    assert t.summary()["b"]["calls_per_iter"] == 1


# ---------------------------------------------------------------- census
def test_copy_from_source_and_destination_order():
    c = OpCensus(nn.Linear(2, 2))
    src, dst = torch.randn(8), torch.empty(8, device="meta")
    # aten::_copy_from(self=src, dst): a cross-device copy is a transfer
    c._record(torch.ops.aten._copy_from.default, (src, dst), {}, dst)
    d = c.excl["(outside)"]
    assert d["xfer_ops"] == 1 and d["copy_ops"] == 0
    c2 = OpCensus(nn.Linear(2, 2))
    a, b = torch.randn(8), torch.empty(8)
    c2._record(torch.ops.aten.copy_.default, (b, a), {}, b)  # copy_(self=dst, src), same device
    assert c2.excl["(outside)"]["copy_ops"] == 1 and c2.excl["(outside)"]["xfer_ops"] == 0


# ---------------------------------------------------------------- model state
class Stateful(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(4, 4)
        self.register_buffer("calls", torch.zeros(()))
        self.register_buffer("cache", torch.zeros(4))

    def forward(self, x):
        self.calls += 1  # in-place buffer update, also in eval mode
        self.cache = x.detach().mean(0)  # buffer replaced by a new tensor
        return self.l(x)


def test_guard_restores_mutated_and_replaced_buffers():
    m = Stateful()
    cache_obj = m.cache
    with ModelStateGuard(m), torch.no_grad():
        m(torch.randn(3, 4))
        m(torch.randn(3, 4))
    assert m.calls.item() == 0.0
    assert m.cache is cache_obj and torch.equal(m.cache, torch.zeros(4))


def test_analysis_leaves_buffers_untouched():
    m = Stateful()
    cache_obj = m.cache
    res = Doctor(m, AnalysisConfig(warmup=1, iterations=3, bootstrap=50)).analyze(torch.randn(4, 4), trials=False)
    assert not res.get("errors"), res.get("errors")
    assert m.calls.item() == 0.0
    assert m.cache is cache_obj and torch.equal(m.cache, torch.zeros(4))


# ---------------------------------------------------------------- doctor
class TwoInputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 8)
        self.r = nn.ReLU()
        self.b = nn.Linear(8, 2)

    def forward(self, x, y):
        return self.b(self.r(self.a(x))) + y


def test_extra_batches_of_a_multi_input_model_are_passed_whole():
    x = (torch.randn(8, 4), torch.randn(8, 2))
    extra = [(torch.randn(8, 4), torch.randn(8, 2)) for _ in range(3)]
    res = Doctor(TwoInputs(), AnalysisConfig(warmup=1, iterations=3, bootstrap=50)).analyze(x, extra_batches=extra, trials=False)
    assert not res.get("errors"), res.get("errors")  # before: (x, y) was cut to x -> TypeError
    assert res["activations"]["layers"]["r"]["batches"] == 4


def test_extra_batches_from_a_dataloader_still_drop_labels():
    m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    extra = [(torch.randn(8, 4), torch.zeros(8)) for _ in range(3)]
    res = Doctor(m, AnalysisConfig(warmup=1, iterations=3, bootstrap=50)).analyze(
        torch.randn(8, 4), extra_batches=extra, trials=False
    )
    assert not res.get("errors"), res.get("errors")
    assert res["activations"]["layers"]["1"]["batches"] == 4


def test_batch_scaling_survives_a_failed_memory_stage(monkeypatch):
    import torchclinic.core.doctor as doctor_mod

    def boom(*a, **k):
        raise RuntimeError("static memory failed")

    monkeypatch.setattr(doctor_mod, "static_memory", boom)
    res = Doctor(nn.Linear(4, 2), AnalysisConfig(warmup=1, iterations=3, bootstrap=50)).analyze(
        torch.randn(4, 4), batch_sizes=[1, 2], trials=False
    )
    assert {e["stage"] for e in res["errors"]} == {"memory"}  # before: batch_scaling failed too (KeyError)
    assert res["memory"]["batch_scaling"]["available"] is False  # CPU


def test_config_requires_two_iterations():
    with pytest.raises(ValueError):
        AnalysisConfig(iterations=1)
    AnalysisConfig(iterations=2)


# ---------------------------------------------------------------- bottleneck typing
EX = {"flops": 1e9, "bytes_read": 1e6, "bytes_written": 1e6}


def test_classify_without_valid_peaks_is_unknown():
    for peaks in ({"flops": float("nan"), "bandwidth": 1e11}, {"flops": 1e12, "bandwidth": 0.0}):
        assert classify(1.0, EX, peaks)["type"] == "unknown"
    assert classify(float("nan"), EX, {"flops": 1e12, "bandwidth": 1e11})["type"] == "unknown"


def test_host_bound_needs_an_asynchronous_device():
    # explained = 1e9 / 1e12 / 1.5e-3 = 0.67: "overhead" only when host-bound
    peaks = {"flops": 1e12, "bandwidth": 1e11, "h2d": float("nan")}
    assert classify(1.5, EX, {**peaks, "async": True}, host_ms=1.4)["type"] == "overhead"
    assert classify(1.5, EX, {**peaks, "async": False}, host_ms=1.4)["type"] == "compute"
    # peak dicts written before the flag existed: CUDA is recognised by a measured h2d bandwidth
    assert classify(1.5, EX, {**peaks, "h2d": 1e10}, host_ms=1.4)["type"] == "overhead"
    assert classify(1.5, EX, peaks, host_ms=1.4)["type"] == "compute"


# ---------------------------------------------------------------- recommendations
def test_no_batch_headroom_finding_under_memory_pressure():
    fit = {"bytes_per_sample": 1000, "est_max_batch_in_free_memory": -50}
    data = {"batch_size": 32, "memory": {"batch_scaling": {"fit": fit}}}
    assert not [r for r in build_recommendations(data) if r["category"] == "batch"]
    data["memory"]["batch_scaling"]["fit"] = {**fit, "est_max_batch_in_free_memory": 1000}
    assert [r for r in build_recommendations(data) if r["category"] == "batch"]


def test_explosion_text_names_the_detector_that_fired():
    st = {"steps": 10, "event_counts": {"explosion": {"fixed": 3}}, "grad_norms": {"w": [1.0, 2e3]}, "first_detection": {}}
    (rec,) = [r for r in build_recommendations({"stability": st}) if r["title"].startswith("Gradient explosion")]
    assert "fixed threshold" in rec["problem"] and "robust baseline" not in rec["problem"]
    st["event_counts"] = {"explosion": {"adaptive": 2}}
    (rec,) = [r for r in build_recommendations({"stability": st}) if r["title"].startswith("Gradient explosion")]
    assert "robust baseline" in rec["problem"]


# ---------------------------------------------------------------- training monitor
def test_monitor_records_this_steps_loss_only():
    mon = TrainingMonitor(nn.Linear(2, 2))
    mon.observe(loss=1.0)
    mon.observe(loss=None)
    assert mon.records[0]["loss"] == 1.0 and mon.records[1]["loss"] is None  # before: 1.0 repeated


def test_monitor_on_a_frozen_model():
    m = nn.Linear(2, 2).requires_grad_(False)
    mon = TrainingMonitor(m)
    for i in range(3):
        mon.observe(loss=float(i))  # before: torch.stack([]) raised
    s = mon.summary()
    assert s["steps"] == 3 and s["losses"] == [0.0, 1.0, 2.0]


def test_monitor_with_one_warmup_step_has_no_empty_median():
    torch.manual_seed(0)
    m = nn.Linear(4, 4)
    opt = torch.optim.SGD(m.parameters(), lr=50.0)
    mon = TrainingMonitor(m, warmup_steps=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # np.median([]) warns "Mean of empty slice"
        for _ in range(3):
            loss = m(torch.randn(8, 4)).pow(2).mean()
            opt.zero_grad()
            with mon.step(loss):
                loss.backward()
                opt.step()
    assert mon.step_idx == 3


# ---------------------------------------------------------------- activation layout
def _layers(m, xs, **kw):
    a = ActivationAnalyzer(m.eval(), AnalysisConfig(), CPU, **kw)
    a.observe(xs)
    return a.results()["layers"]


def test_unit_axis_follows_the_producer():
    L = _layers(nn.Sequential(nn.Conv1d(3, 6, 3), nn.ReLU()), [torch.randn(4, 3, 20) for _ in range(2)])
    assert L["0"]["units"] == 6 and L["1"]["units"] == 6  # ReLU after Conv1d: was 18 (length axis)
    L = _layers(nn.Sequential(nn.Conv3d(2, 5, 3), nn.ReLU()), [torch.randn(2, 2, 6, 7, 8) for _ in range(2)])
    assert L["1"]["units"] == 5  # was 6 (last spatial axis)
    L = _layers(nn.Sequential(nn.Linear(16, 12), nn.GELU()), [torch.randn(2, 5, 7, 16) for _ in range(2)])
    assert L["0"]["units"] == 12 and L["1"]["units"] == 12  # Linear on N,H,W,C: was 5 (dim 1)
    assert L["1"]["samples"] == 4
    L = _layers(nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.ReLU()), [torch.randn(2, 3, 9, 9) for _ in range(2)])
    assert L["2"]["units"] == 4  # unchanged: normalisation keeps the shape


class Recurrent(nn.Module):
    def __init__(self, batch_first):
        super().__init__()
        self.lstm = nn.LSTM(8, 6, batch_first=batch_first)
        self.act = nn.Tanh()

    def forward(self, x):
        return self.act(self.lstm(x)[0])


def test_time_major_rnn_counts_samples_along_the_batch_axis():
    L = _layers(Recurrent(False), [torch.randn(10, 3, 8) for _ in range(2)])  # T=10, N=3
    assert L["lstm"]["units"] == 6 and L["lstm"]["samples"] == 6 and L["act"]["samples"] == 6  # was 20 (time steps)
    L = _layers(Recurrent(True), [torch.randn(3, 10, 8) for _ in range(2)])
    assert L["lstm"]["samples"] == 6 and L["act"]["samples"] == 6
    L = _layers(Recurrent(False), [torch.randn(10, 8) for _ in range(2)])  # unbatched input
    assert L["lstm"]["samples"] == 2


class SharedReLU(nn.Module):
    def __init__(self, second=8):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, second)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.b(self.relu(self.a(x))))


def test_shared_activation_counts_samples_once_per_forward():
    r = _layers(SharedReLU(), [torch.randn(16, 8) for _ in range(3)])["relu"]
    assert r["samples"] == 48 and r["batches"] == 3  # were 96 and 6 (two calls per forward)
    assert r["calls_per_batch"] == 2.0 and r["observations"] == 96 and r["skipped_calls"] == 0
    r = _layers(SharedReLU(second=4), [torch.randn(16, 8) for _ in range(3)])["relu"]
    assert r["units"] == 8 and r["samples"] == 48 and r["skipped_calls"] == 3


# ---------------------------------------------------------------- structure
class InPlace(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 8)
        self.conv = nn.Conv2d(3, 4, 1, bias=True)
        self.bn = nn.BatchNorm2d(4)

    def forward(self, x, img):
        h = self.l1(x)
        h.relu_()  # non-linearity outside any module
        h = self.l3(self.l2(h))
        c = self.conv(img)
        c.relu_()
        return h.sum() + self.bn(c).sum()


def test_in_place_ops_between_modules_break_adjacency_rules():
    s = analyze_structure(InPlace().eval(), (torch.randn(2, 8), torch.randn(2, 3, 5, 5)))
    rules = {(c["rule"], c["layer"], c.get("next")) for c in s["inefficiency_candidates"]}
    assert ("consecutive_linear", "l2", "l3") in rules
    assert ("consecutive_linear", "l1", "l2") not in rules  # false positive before
    assert not any(r[0] == "bias_before_batchnorm" for r in rules)  # false positive before
    assert ("l1", "l2") in s["dataflow_edges_modified"] and ("l1", "l2") in s["dataflow_edges"]


# ---------------------------------------------------------------- report / utilities
def test_line_chart_skips_non_finite_values_and_keeps_zero():
    svg = _lines({"g": [1.0, float("inf"), float("nan"), 2.0, None]}, "t")
    assert "nan" not in svg and "inf" not in svg
    svg = _lines({"loss": [0.0, 1.0, float("nan")]}, "loss", logy=False)
    pts = svg.split("points='")[1].split("'")[0].split()
    assert len(pts) == 2 and "nan" not in svg


def test_fmt_num_non_finite():
    assert fmt_num(float("nan")) == "N/A" and fmt_num(float("inf")) == "N/A"
    assert fmt_num(1500) != "N/A" and not math.isnan(float(1500))


def test_resource_monitor_can_be_restarted():
    mon = ResourceMonitor(interval=0.01)
    mon.start()
    time.sleep(0.05)
    n1 = len(mon.stop())
    mon.start()  # before: the stop event stayed set and the new thread exited at once
    time.sleep(0.05)
    n2 = len(mon.stop())
    assert n2 >= n1 + 2


def test_no_dataflow_edge_through_reused_memory():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.common.models import build

    torch.manual_seed(0)
    m, mk = build("transformer")
    s = analyze_structure(m.eval(), mk(4, torch.Generator().manual_seed(1), "cpu"))
    # emb's output only enters "emb(tokens) + pos" (a new tensor); an edge from emb means a
    # freed output's address was matched to an unrelated tensor (spurious before the fix)
    assert not [e for e in s["dataflow_edges"] if e[0] == "emb"]
