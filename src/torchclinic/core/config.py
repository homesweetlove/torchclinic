"""Analysis configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class AnalysisConfig:
    """Options controlling what :class:`~torchclinic.Doctor` measures.

    Both modes time layers with CUDA events in module hooks (one synchronisation
    per iteration) and, by default, run the operator census (dispatch-level FLOPs /
    bytes / copies and saved-activation accounting; ``census=False`` turns it off).
    ``mode="detailed"`` additionally enables approximate backward-pass layer timing.
    ``activation_batches`` is used by the command line interface (number of extra
    random batches for activation statistics); the Python API takes
    ``extra_batches`` instead.
    """

    mode: str = "standard"  # "standard" | "detailed"
    warmup: int = 10
    iterations: int = 100
    # timing
    layer_timing: bool = True
    backward_timing: bool = False
    leaf_only_timing: bool = False
    # structure / census
    census: bool = True
    # memory
    memory: bool = True
    batch_scaling: tuple[int, ...] = ()
    # activations
    activations: bool = True
    activation_batches: int = 0  # extra batches drawn from analyze() repeats
    dead_threshold: float = 0.0  # value above which a ReLU-family unit counts as active
    dead_rate_bound: float = 1e-3  # p_active upper bound required to call a unit dead
    redundancy_corr: float = 0.98
    max_channels_for_similarity: int = 4096
    reservoir_size: int = 4096
    # bottleneck detection
    bottleneck_share: float = 0.10
    top_k: int = 5
    bootstrap: int = 500
    seed: int = 0
    # device peaks (measured lazily if None)
    peak_flops: float | None = None
    peak_bandwidth: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in ("standard", "detailed"):
            raise ValueError(f"mode must be 'standard' or 'detailed', got {self.mode!r}")
        if self.warmup < 0 or self.iterations < 2:
            raise ValueError("warmup must be >= 0 and iterations >= 2 (distribution statistics need two samples)")
        if not 0.0 < self.bottleneck_share < 1.0:
            raise ValueError("bottleneck_share must be in (0, 1)")
        if self.mode == "detailed":
            self.backward_timing = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
