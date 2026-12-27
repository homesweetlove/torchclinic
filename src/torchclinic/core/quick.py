"""Small inference entry point built on the Doctor pipeline."""

from typing import Any

from torch import nn

from torchclinic.core.config import AnalysisConfig
from torchclinic.core.doctor import Doctor
from torchclinic.core.result import AnalysisResult
from torchclinic.core.utils import first_tensor


def diagnose(
    model: nn.Module, sample_input: Any, *, warmup: int = 3, iterations: int = 30, verbose: bool = False
) -> AnalysisResult:
    """Profile a representative inference batch. Tuples/lists unpack as args, mappings as kwargs.

    Set verbose=True for stage progress. Runs trusted model code repeatedly. Use Doctor for training or comparison trials.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("Expected a torch.nn.Module instance. Pass model, not its state_dict or class.")
    sample = first_tensor(sample_input)
    if sample is None:
        raise ValueError("Include a tensor in sample_input (Tensor, tuple/list of arguments or dict of keywords).")
    if any(type(v) is not int for v in (warmup, iterations)):
        raise ValueError("warmup and iterations must be integers")
    cfg = AnalysisConfig(warmup=warmup, iterations=iterations, max_channels_for_similarity=0)
    device = None if any(True for _ in model.parameters()) or any(True for _ in model.buffers()) else sample.device
    doctor = Doctor(model, cfg, device=device, verbose=verbose)
    if doctor.device.type not in {"cpu", "cuda"}:
        raise ValueError("Use a CPU or CUDA model for synchronized timing. Move the model and inputs first.")
    return doctor.analyze(sample_input, trials=False, inference_only=True)
