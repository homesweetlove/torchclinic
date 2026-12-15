import numpy as np

from torchclinic.algorithms.bottleneck import classify
from torchclinic.algorithms.confidence import bootstrap_shares, calibration_table, evidence_level, rank_stability
from torchclinic.algorithms.priority import prioritize


def test_bootstrap_and_rank_stability():
    rng = np.random.default_rng(0)
    s = np.column_stack(
        [0.5 + 0.01 * rng.standard_normal(50), 0.3 + 0.01 * rng.standard_normal(50), 0.2 + 0 * rng.standard_normal(50)]
    )
    b = bootstrap_shares(s, reps=200)
    assert b.shape == (200, 3)
    r = rank_stability(s, k=1, reps=200)
    assert r["p_top1"][0] == 1.0 and r["ci_low"][0] > 0.45


def test_evidence_levels():
    assert evidence_level(0.99, 100) == "strong"
    assert evidence_level(0.85, 20) == "moderate"
    assert evidence_level(0.6, 5) == "weak"
    assert evidence_level(None, 100) == "insufficient"


def test_classify_types():
    peaks = {"flops": 1e13, "bandwidth": 1e11, "h2d": 1e10}
    assert classify(1.0, {"flops": 1e10, "bytes_read": 1e6, "bytes_written": 1e6}, peaks)["type"] == "compute"
    assert classify(1.0, {"flops": 1e6, "bytes_read": 5e7, "bytes_written": 5e7}, peaks)["type"] == "memory"
    assert classify(10.0, {"flops": 1e3, "bytes_read": 1e3, "bytes_written": 1e3}, peaks)["type"] == "overhead"
    assert classify(1.0, {"xfer_bytes": 1e7, "bytes_read": 1e7, "bytes_written": 1e7}, peaks)["type"] == "transfer"
    assert classify(1.0, None, peaks)["type"] == "unknown"


def test_priority_pareto():
    recs = [
        {"benefit": 0.3, "effort": 1, "risk": 1, "evidence": "strong"},
        {"benefit": 0.1, "effort": 3, "risk": 3, "evidence": "weak"},
        {"benefit": 0.5, "effort": 3, "risk": 3, "evidence": "moderate"},
        {"benefit": 0.9, "effort": 1, "risk": 1, "evidence": "insufficient"},
    ]
    out = prioritize(recs)
    assert out[-1]["benefit"] == 0.9 and out[-1]["pareto_front"] is None
    assert out[0]["pareto_front"] == 1
    assert [r for r in out if r["benefit"] == 0.1][0]["pareto_front"] == 2


def test_calibration_table():
    t = calibration_table([0.1, 0.9, 0.95, 0.2], [False, True, True, False])
    assert t["ece"] < 0.2 and t["n"] == 4
