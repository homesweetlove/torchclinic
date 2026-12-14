import pytest
import torch

from torchclinic import AnalysisConfig
from torchclinic.core.utils import batch_size_of, call_model, fmt_bytes, move_to, shape_of


def test_config_validation():
    with pytest.raises(ValueError):
        AnalysisConfig(mode="fast")
    with pytest.raises(ValueError):
        AnalysisConfig(iterations=0)
    with pytest.raises(ValueError):
        AnalysisConfig(bottleneck_share=1.5)
    assert AnalysisConfig(mode="detailed").backward_timing


def test_call_conventions():
    f = lambda a, b=0: a + b  # noqa: E731
    m = torch.nn.Module()
    m.forward = f
    assert call_model(m, torch.ones(1)).item() == 1
    assert call_model(m, (torch.ones(1), torch.ones(1))).item() == 2
    assert call_model(m, {"a": torch.ones(1), "b": torch.ones(1)}).item() == 2
    with pytest.raises(TypeError):
        call_model(m, 3)


def test_helpers():
    x = {"a": torch.zeros(4, 2), "b": [torch.zeros(4)]}
    assert batch_size_of(x) == 4
    assert move_to(x, "cpu")["b"][0].shape == (4,)
    assert shape_of(torch.zeros(2, 3))[0] == [2, 3]
    assert fmt_bytes(2048) == "2.0 KiB"
