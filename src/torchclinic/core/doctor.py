"""The :class:`Doctor` entry point."""

from __future__ import annotations

import contextlib
import itertools
import time
import warnings
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import torch
from torch import nn

from torchclinic.algorithms.bottleneck import detect, qualify_alerts
from torchclinic.algorithms.confidence import bootstrap_shares, hook_interval, rank_candidates
from torchclinic.algorithms.efficiency import analyze_efficiency
from torchclinic.analyzers.activation import ActivationAnalyzer
from torchclinic.analyzers.gradient import TrainingMonitor
from torchclinic.analyzers.structure import analyze_structure
from torchclinic.core.config import AnalysisConfig
from torchclinic.core.env import device_info, environment_info
from torchclinic.core.result import AnalysisResult
from torchclinic.core.utils import (
    ModelStateGuard,
    backward_capable,
    batch_size_of,
    call_model,
    exclusive_analysis,
    move_to,
    tensors_in,
)
from torchclinic.profilers.census import OpCensus
from torchclinic.profilers.device import device_peaks
from torchclinic.profilers.memory import batch_scaling, dynamic_memory, memory_model_note, static_memory
from torchclinic.profilers.timing import LayerTimer, measure_latency
from torchclinic.recommendations.engine import build_recommendations
from torchclinic.recommendations.trials import run_trials


def default_input_fn(batch: Any) -> Any:
    """Extract model inputs from a typical DataLoader batch: ``(x, y)`` -> ``x``."""
    if isinstance(batch, (tuple, list)) and len(batch) == 2 and isinstance(batch[0], torch.Tensor):
        return batch[0]
    if isinstance(batch, dict) and "labels" in batch:
        return {k: v for k, v in batch.items() if k != "labels"}
    return batch


def _same_structure(a: Any, b: Any) -> bool:
    """True when ``a`` and ``b`` are both tensors, both dicts with the same keys, or
    both tuples/lists of the same length whose items have the same structure."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same_structure(x, y) for x, y in zip(a, b))
    return type(a) is type(b)


def matching_input_fn(reference: Any) -> Callable[[Any], Any]:
    """Default conversion of ``extra_batches`` items in :meth:`Doctor.analyze`.

    A batch that already has the structure of ``sample_input`` is used as is
    (multi-input models: ``(a, b)`` stays ``(a, b)``); anything else goes through
    :func:`default_input_fn` (DataLoader ``(x, y)`` -> ``x``)."""

    def fn(batch: Any) -> Any:
        return batch if _same_structure(batch, reference) else default_input_fn(batch)

    return fn


def resize_batch(inputs: Any, bs: int) -> Any:
    """Build an input with batch size ``bs`` by cycling the samples of ``inputs``."""
    b = batch_size_of(inputs)

    def f(t: Any) -> Any:
        if isinstance(t, torch.Tensor) and t.dim() > 0 and t.shape[0] == b:
            idx = torch.arange(bs, device=t.device) % b
            return t.index_select(0, idx)
        if isinstance(t, dict):
            return {k: f(v) for k, v in t.items()}
        if isinstance(t, tuple) and hasattr(t, "_fields"):
            return type(t)(*(f(v) for v in t))
        if isinstance(t, (list, tuple)):
            return type(t)(f(v) for v in t)
        return t

    return f(inputs)


class Doctor:
    """Analyse a PyTorch model without modifying it.

    >>> doctor = Doctor(model)
    >>> result = doctor.analyze(sample_input, warmup=10, iterations=100)
    >>> result.summary(); result.recommendations(); result.export("report.html")
    """

    def __init__(
        self,
        model: nn.Module,
        config: AnalysisConfig | None = None,
        *,
        device: str | torch.device | None = None,
        name: str | None = None,
        verbose: bool = False,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError(f"Doctor expects a torch.nn.Module, got {type(model).__name__}")
        self.model = model
        self.config = config or AnalysisConfig()
        params = [*model.parameters(), *model.buffers()]
        devs = {p.device for p in params}
        if len(devs) > 1:
            raise ValueError(f"model parameters or buffers live on several devices {devs}; multi-device models are not supported")
        self.device = torch.device(device) if device is not None else (params[0].device if params else torch.device("cpu"))
        if self.device.type == "cuda" and self.device.index is None and torch.cuda.is_available():
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.type == "cpu":
            self.device = torch.device("cpu")
        if params and params[0].device != self.device:
            raise ValueError(f"model is on {params[0].device} but device={self.device} was requested; move the model first")
        self.name = name or type(model).__name__
        self.verbose = verbose
        self._monitor: TrainingMonitor | None = None

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[torchclinic] {msg}", flush=True)

    # ------------------------------------------------------------------ analyse
    @exclusive_analysis()
    def analyze(
        self,
        sample_input: Any,
        warmup: int | None = None,
        iterations: int | None = None,
        *,
        extra_batches: Iterable[Any] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        loss_fn: Callable[[Any], torch.Tensor] | None = None,
        batch_sizes: list[int] | None = None,
        trials: bool = True,
        inference_only: bool = False,
        adaptive: bool = False,
        input_fn: Callable[[Any], Any] | None = None,
    ) -> AnalysisResult:
        cfg = self.config
        warmup = cfg.warmup if warmup is None else warmup
        iterations = cfg.iterations if iterations is None else iterations
        if type(warmup) is not int or type(iterations) is not int:
            raise ValueError("warmup and iterations must be integers")
        if adaptive and (not inference_only or iterations != 10 or not cfg.layer_timing):
            raise ValueError("Use diagnose(adaptive=True) for adaptive inference.")
        if warmup < 0:
            raise ValueError("warmup must be >= 0")
        if iterations < 2:
            raise ValueError("iterations must be >= 2 for distribution statistics")
        if any(type(size) is not int or size < 1 for size in (batch_sizes or cfg.batch_scaling)):
            raise ValueError("batch_sizes must contain positive integers")
        if sample_input is None:
            raise ValueError("sample_input is required")
        dev = self.device
        if dev.type not in ("cpu", "cuda"):
            raise ValueError("Timing requires CPU or CUDA. Move the model before constructing Doctor.")
        if any(t.device != dev for t in itertools.chain(self.model.parameters(), self.model.buffers())):
            raise ValueError("Model device changed. Construct Doctor again after moving your model.")
        if any(torch.nn.parameter.is_lazy(t) for t in itertools.chain(self.model.parameters(), self.model.buffers())):
            raise ValueError("Initialize lazy layers with a representative forward pass before diagnosis.")
        try:
            x = move_to(sample_input, dev, private=True)
        except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
            raise type(exc)(f"TorchClinic input copy ran out of memory. Reduce batch size. {exc}") from exc
        if next(tensors_in(x), None) is None:
            raise ValueError("sample_input contains no tensor")
        if batch_size_of(x) == 0:
            raise ValueError("sample_input has an empty leading batch dimension. Provide a nonempty example.")
        t_start = time.perf_counter()
        data: dict[str, Any] = {
            "model_name": self.name,
            "inference_only": inference_only,
            "config": {**cfg.to_dict(), "warmup": warmup, "iterations": iterations},
            "warmup": warmup,
            "iterations": iterations,
            "batch_size": batch_size_of(x),
        }
        data["environment"] = environment_info()
        data["device"] = device_info(dev)
        data["memory_model_note"] = memory_model_note(data["device"])
        stage_times: dict[str, float] = {}

        def stage(name: str) -> Any:
            @contextlib.contextmanager
            def cm() -> Any:
                t0 = time.perf_counter()
                self._log(f"stage {name} ...")
                try:
                    yield
                except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
                    raise type(exc)(
                        f"TorchClinic stage '{name}' ran out of memory. Reduce batch size or input length. {exc}"
                    ) from exc
                except Exception as exc:  # isolate failures per stage
                    data.setdefault("errors", []).append({"stage": name, "error": f"{type(exc).__name__}: {exc}"})
                    warnings.warn(f"torchclinic stage '{name}' failed: {exc}", stacklevel=3)
                finally:
                    stage_times[name] = time.perf_counter() - t0

            return cm()

        if inference_only:
            data["notes"] = [
                "Inference only. No backward, saved-for-backward measurement or optimization trials.",
                "Constant outputs on one batch do not justify pruning.",
                "Module hooks may change execution paths. Types are hypotheses. Validate with representative inputs.",
            ]
        device_context = torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()
        with device_context, ModelStateGuard(self.model, inference_only=inference_only, device=dev) as guard:
            self.model.eval()
            input_versions = [(t, t._version) for t in tensors_in(x)]

            def check_inputs() -> None:
                if any(t._version != version for t, version in input_versions):
                    raise ValueError("The model modifies sample_input in place. Clone it inside forward before modifying it.")

            if inference_only:
                if cfg.max_channels_for_similarity == 0:
                    data["notes"].append("Channel correlation disabled for this analysis.")
                try:
                    with torch.inference_mode():
                        call_model(self.model, x)
                except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
                    raise type(exc)(
                        f"TorchClinic initial forward ran out of memory. Reduce batch size or input length. {exc}"
                    ) from exc
                except Exception as exc:
                    raise ValueError(
                        f"Forward failed. Check sample_input shape, dtype and arguments (tuple for positional, dict for keywords): {exc}"
                    ) from exc
                check_inputs()
            lat: dict[str, Any] = {}
            with stage("structure"):
                data["structure"] = analyze_structure(self.model, x)
            check_inputs()
            with stage("latency"):
                lat = measure_latency(self.model, x, dev, warmup, iterations)
                if not np.isfinite(lat["p50"]) or lat["p50"] <= 0:
                    lat = {}
                    raise RuntimeError("Median latency is below timer resolution. Try a larger input or batch.")
                data["latency"] = dict(lat)
                bs = data["batch_size"]
                data["throughput"] = {"samples_per_s": bs / (lat["p50"] / 1e3), "kind": "measured", "batch": bs}
            if inference_only and not lat:
                raise RuntimeError(f"Unable to measure forward latency. Check model execution and inputs: {data.get('errors')}")
            trainable = not inference_only and any(p.requires_grad for p in self.model.parameters())
            if trainable and any(isinstance(m, nn.RNNBase) for m in self.model.modules()):
                data.setdefault("notes", []).append(
                    "RNN modules are put in train mode during backward-based stages (latency_train, backward_timing, "
                    "CUDA training memory) because cuDNN RNN backward requires it; RNN dropout is active there."
                )
            if trainable:
                with stage("latency_train"), backward_capable(self.model):
                    data["latency_train"] = measure_latency(
                        self.model, x, dev, max(2, warmup // 2), max(5, iterations // 2), backward=True, loss_fn=loss_fn
                    )
            if cfg.layer_timing:
                with stage("layer_timing"):
                    timer = LayerTimer(self.model, dev, leaf_only=cfg.leaf_only_timing)
                    timer.run(x, warmup, iterations)
                    if adaptive:
                        check_inputs()
                        labels, exclusive = timer.matrix()
                        totals = np.asarray([it["(root)"]["inclusive"] for it in timer.iterations])
                        if not np.all(np.isfinite(totals) & (totals > 0)):
                            raise RuntimeError("Invalid adaptive pilot duration.")
                        pilot = exclusive / totals[:, None]
                        candidates = rank_candidates(labels, pilot, bootstrap_shares(pilot, cfg.bootstrap, cfg.seed))
                        extend = len(candidates) != 1
                        if extend:
                            self._log("Ambiguous ranking. Collecting 20 additional module passes.")
                            timer.run(x, 0, 20)
                        data["adaptive"] = {
                            "pilot_candidates": candidates,
                            "extended": extend,
                            "module_passes": len(timer.iterations),
                        }
                        data["notes"].append(
                            "Adaptive sampling. Intervals after selection are exploratory. Confirm with a fixed run."
                        )
                        del pilot, exclusive
                    root = np.asarray([it["(root)"]["inclusive"] for it in timer.iterations])
                    if not np.all(np.isfinite(root) & (root > 0)):
                        raise RuntimeError("Invalid root duration. Increase the workload for module timing.")
                    data["timing"] = timer.summary()
                    names = list(data["timing"])
                    data["_share_matrix"] = (names, np.array([data["timing"][n]["share_samples"] for n in names]).T)
                    data["_single_iter"] = timer.iterations[0] if timer.iterations else {}
                    del timer
                    hooked = float(np.median(root))
                    data["hook_overhead"] = {
                        "hooked_root_ms_p50": hooked,
                        "hooked_root_times_ms": root.tolist(),
                        "overhead_ratio_ci95": hook_interval(root, lat.get("times_ms", []), cfg.bootstrap, cfg.seed),
                        "ci_method": "Independent moving-block bootstrap of median ratios within one run. Excludes between-run drift.",
                        "unhooked_ms_p50": lat.get("p50"),
                        "overhead_ratio": hooked / lat["p50"] - 1 if lat.get("p50") else None,
                        "kind": "measured",
                    }
                    interval = data["hook_overhead"]["overhead_ratio_ci95"]
                    if interval and interval[1] - interval[0] >= 0.5:
                        data.setdefault("notes", []).append(
                            "Wide hook interval (at least 50 percentage points). Repeat under stable load."
                        )
                if cfg.backward_timing and trainable and "timing" in data:
                    with stage("backward_timing"), backward_capable(self.model):
                        bt = LayerTimer(self.model, dev, leaf_only=True, backward=True)
                        bt.run(x, max(2, warmup // 2), max(5, iterations // 4), loss_fn=loss_fn)
                        for n, v in bt.summary().items():
                            if "backward_ms" in v and n in data.get("timing", {}):
                                data["timing"][n]["backward_ms"] = v["backward_ms"]
                        del bt
            if cfg.census:
                with stage("census"):
                    c = OpCensus(self.model)
                    c.run(x, saved_activations=trainable)
                    data["census"] = c.summary()
                    del c
            with stage("device_peaks"):
                if cfg.peak_flops and cfg.peak_bandwidth:
                    data["device_peaks"] = {
                        "flops": cfg.peak_flops,
                        "bandwidth": cfg.peak_bandwidth,
                        "h2d": float("nan"),
                        "d2h": float("nan"),
                        "async": dev.type == "cuda",
                        "kind": "user-supplied",
                    }
                else:
                    data["device_peaks"] = {**device_peaks(str(dev)), "kind": "measured (microbenchmark)"}
            if cfg.memory:
                with stage("memory"):
                    data["memory"] = {"static": static_memory(self.model, optimizer, existing_grads=guard.grads.values())}
                    data["memory"]["dynamic"] = dynamic_memory(self.model, x, dev, train_step=trainable, loss_fn=loss_fn)
                if batch_sizes or cfg.batch_scaling:
                    with stage("batch_scaling"):
                        data.setdefault("memory", {})["batch_scaling"] = batch_scaling(
                            self.model, lambda b: resize_batch(x, b), list(batch_sizes or cfg.batch_scaling), dev
                        )
            if trainable:
                # Do not let diagnostic backward gradients inflate trial copies.
                self.model.zero_grad(set_to_none=True)
            if cfg.activations:
                with stage("activations"):
                    aa = ActivationAnalyzer(self.model, cfg, dev)
                    fn = input_fn or matching_input_fn(sample_input)
                    batches = itertools.chain((x,), () if extra_batches is None else extra_batches)
                    aa.observe(batches, move=lambda b: x if b is x else move_to(fn(b), dev, private=True))
                    data["activations"] = aa.results()
                    del aa
            if "_share_matrix" in data:
                with stage("bottlenecks"):
                    data["bottlenecks"] = detect(
                        data["timing"],
                        data["_share_matrix"],
                        data.get("census"),
                        data.get("device_peaks"),
                        tau=cfg.bottleneck_share,
                        k=cfg.top_k,
                        reps=cfg.bootstrap,
                        seed=cfg.seed,
                    )
                    if inference_only and lat:
                        bn = data["bottlenecks"]
                        qualify_alerts(bn, data["hook_overhead"])
                        data["notes"].append(
                            f"Alert requires lower CI ≥ {bn['alert_threshold']:.1%} and time above {bn['hook_floor_ms']:.4f} ms estimated hook cost. Container root excluded when children run."
                        )
                        if any(row.get("dynamic_calls") for row in bn["ranking"]):
                            data["notes"].append(
                                "Module call counts changed across passes. Single-pass operator counts cannot explain those averages."
                            )
                        if any(isinstance(m, nn.TransformerEncoderLayer) for m in self.model.modules()):
                            data["notes"].append(
                                "Transformer hooks may disable fused kernels. Compare with an unhooked operator trace."
                            )
            with stage("efficiency"):
                data["efficiency"] = analyze_efficiency(
                    data.get("structure", {}),
                    data.get("timing"),
                    data.get("activations"),
                    data.get("census"),
                    data.get("device_peaks"),
                )
            if trials and not inference_only:
                with stage("trials"):
                    data["trials"] = run_trials(
                        self.model,
                        x,
                        dev,
                        iterations=max(10, iterations // 3),
                        warmup=max(3, warmup // 2),
                        make_inputs=lambda b: resize_batch(x, b),
                        batch=data["batch_size"],
                    )
            if self._monitor is not None and self._monitor.step_idx:
                data["stability"] = self._monitor.summary()
            with stage("recommendations"):
                data["recommendations"] = build_recommendations(data)
                if inference_only:
                    for rec in data["recommendations"]:
                        rec["expected_effect"] = "Unverified. Compare latency and output quality on a copy."
                        rec["effect_kind"] = "unverified"
                        rec["needs_verification"] = True
                        rec["priority_proxy"] = rec.pop("benefit")
                    for group in data.get("efficiency", {}).get("groups", []):
                        group.pop("est_saving_ms", None)
                        group.pop("est_saving_share", None)
            check_inputs()
        data["stage_seconds"] = stage_times
        data["analysis_seconds"] = time.perf_counter() - t_start
        return AnalysisResult(data)

    def analyze_dataset(
        self,
        dataloader: Iterable[Any],
        max_batches: int = 100,
        *,
        warmup: int | None = None,
        iterations: int | None = None,
        input_fn: Callable[[Any], Any] | None = None,
        **kwargs: Any,
    ) -> AnalysisResult:
        """Time the first batch and stream up to ``max_batches`` for activations."""
        if type(max_batches) is not int or max_batches < 1:
            raise ValueError("max_batches must be a positive integer")
        fn = input_fn or default_input_fn
        it = iter(dataloader)
        try:
            first = next(it)
        except StopIteration:
            raise ValueError("dataloader is empty") from None
        rest = itertools.islice(it, max_batches - 1)
        return self.analyze(fn(first), warmup, iterations, extra_batches=rest, input_fn=fn, **kwargs)

    # ------------------------------------------------------------------ training
    @property
    def training_monitor(self) -> TrainingMonitor:
        if self._monitor is None:
            self._monitor = TrainingMonitor(self.model, **self.config.extra.get("monitor", {}))
        return self._monitor

    def monitor_training(self, loss: torch.Tensor | float | None = None) -> Any:
        """Context manager wrapping one optimisation step::

        with doctor.monitor_training(loss):
            loss.backward()
            optimizer.step()
        """
        return self.training_monitor.step(loss)

    def training_report(self) -> AnalysisResult:
        if self._monitor is None or self._monitor.step_idx == 0:
            raise RuntimeError("no training steps were monitored")
        data: dict[str, Any] = {
            "model_name": self.name,
            "stability": self._monitor.summary(),
            "environment": environment_info(),
            "device": device_info(self.device),
        }
        data["recommendations"] = build_recommendations(data)
        return AnalysisResult(data)

    def quick_forward(self, x: Any) -> Any:
        with torch.inference_mode():
            return call_model(self.model, move_to(x, self.device))
