"""Helpers used by the v2 experiment analysis (experiments/ is not part of the wheel)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

evalbn = pytest.importorskip("experiments.common.evalbn")
models = pytest.importorskip("experiments.common.models")


def test_holm_matches_hand_computation():
    adj = evalbn.holm([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.5])


def test_relative_truth_excludes_uniform_blocks():
    # shallow uniform network: every block saves ~12 %, one injected block saves 40 %
    sc = {"truth": {"savings": [0.12, 0.11, 0.40, 0.12, 0.13, 0.12, 0.11, 0.12]}}
    absolute, _ = evalbn.truth_of(sc, "absolute")
    relative, _ = evalbn.truth_of(sc, "relative", 2.0)
    assert len(absolute) == 8
    assert relative == {2}
    with pytest.raises(ValueError):
        evalbn.truth_of(sc, "other")


def test_model_spec():
    assert models.model_spec("resnet18") == ("resnet18", "resnet18", {})
    label, name, kw = models.model_spec({"name": "unet", "label": "unet_w64", "w": 64, "hw": 128, "batch": 8})
    assert (label, name, kw) == ("unet_w64", "unet", {"w": 64, "hw": 128})
