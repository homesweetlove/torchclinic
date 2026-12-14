"""Diagnostics layer: re-exports the detectors used to produce findings."""

from torchclinic.algorithms.bottleneck import classify, detect
from torchclinic.algorithms.confidence import evidence_level
from torchclinic.algorithms.efficiency import analyze_efficiency
from torchclinic.analyzers.gradient import StabilityEvent, TrainingMonitor

__all__ = ["detect", "classify", "evidence_level", "analyze_efficiency", "TrainingMonitor", "StabilityEvent"]
