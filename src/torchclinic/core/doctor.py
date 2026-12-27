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
from torchclinic.algorithms.efficiency import analyze_efficiency
from torchclinic.analyzers.activation import ActivationAnalyzer
from torchclinic.analyzers.gradient import TrainingMonitor
from torchclinic.analyzers.structure import analyze_structure
from torchclinic.core.config import AnalysisConfig
from torchclinic.core.env import device_info, environment_info
from torchclinic.core.result import AnalysisResult
from torchclinic.core.utils import ModelStateGuard, batch_size_of, call_model, move_to, tensors_in
from torchclinic.profilers.census import OpCensus
from torchclinic.profilers.device import device_peaks
from torchclinic.profilers.memory import batch_scaling, dynamic_memory, memory_model_note, static_memory
from torchclinic.profilers.timing import LayerTimer, measure_latency
from torchclinic.recommendations.engine import build_recommendations
from torchclinic.recommendations.trials import run_trials


@contextlib.contextmanager
def _backward_capable(model: nn.Module) -> Any:
    """cuDNN RNN kernels refuse ``backward`` in eval mode.  For stages that run a
    backward pass, switch only RNN modules (LSTM/GRU/RNN) to train mode, as they
    would be during real training, and switch them back afterwards.  Inter-layer
    RNN dropout (if configured) is therefore active in these stages."""
    rnns = [m for m in model.modules() if isinstance(m, nn.RNNBase) and not m.training]
    for m in rnns:
        m.train()
    try:
        yield rnns
    finally:
        for m in rnns:
            m.eval()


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
        if params and params[0].device != self.device:
            raise ValueError(f"model is on {params[0].device} but device={self.device} was requested; move the model first")
        self.name = name or type(model).__name__
        self.verbose = verbose
        self._monitor: TrainingMonitor | None = None

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[torchclinic] {msg}", flush=True)

    # ------------------------------------------------------------------ analyse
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
        input_fn: Callable[[Any], Any] | None = None,
    ) -> AnalysisResult:
        cfg = self.config
        warmup = cfg.warmup if warmup is None else warmup
        iterations = cfg.iterations if iterations is None else iterations
        if warmup < 0:
            raise ValueError("warmup must be >= 0")
        if iterations < 2:
            raise ValueError("iterations must be >= 2 for distribution statistics")
        if sample_input is None:
            raise ValueError("sample_input is required")
        dev = self.device
        x = move_to(sample_input, dev)
        if not list(tensors_in(x)):
            raise ValueError("sample_input contains no tensor")
        t_start = time.time()
        data: dict[str, Any] = {
            "model_name": self.name,
            "inference_only": inference_only,
            "config": cfg.to_dict(),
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
                except Exception as exc:  # isolate failures per stage
                    data.setdefault("errors", []).append({"stage": name, "error": f"{type(exc).__name__}: {exc}"})
                    warnings.warn(f"torchclinic stage '{name}' failed: {exc}", stacklevel=3)
                finally:
                    stage_times[name] = time.perf_counter() - t0

            return cm()

        if inference_only:
            data["notes"] = [
                "Inference only. No backward, saved-for-backward measurement or optimization trials.",
                "One batch: channel correlation skipped. Constant outputs do not justify pruning.",
                "Module hooks may change execution paths. Types are hypotheses. Validate with representative inputs.",
            ]
        device_context = torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()
        with device_context, ModelStateGuard(self.model, inference_only=inference_only, device=dev):
            self.model.eval()
            if inference_only:
                try:
                    with torch.inference_mode():
                        call_model(self.model, x)
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception as exc:
                    raise ValueError(
                        f"Forward failed. Check sample_input shape, dtype and arguments (tuple for positional, dict for keywords): {exc}"
                    ) from exc
            lat: dict[str, Any] = {}
            with stage("structure"):
                data["structure"] = analyze_structure(self.model, x)
            with stage("latency"):
                lat = measure_latency(self.model, x, dev, warmup, iterations)
                data["latency"] = {k: v for k, v in lat.items()}
                bs = data["batch_size"]
                data["throughput"] = {"samples_per_s": bs / (lat["p50"] / 1e3), "kind": "measured", "batch": bs}
            trainable = not inference_only and any(p.requires_grad for p in self.model.parameters())
            if trainable and any(isinstance(m, nn.RNNBase) for m in self.model.modules()):
                data.setdefault("notes", []).append(
                    "RNN modules are put in train mode during backward-based stages (latency_train, backward_timing, "
                    "memory, batch_scaling) because cuDNN RNN backward requires it; RNN dropout is active there."
                )
            if trainable:
                with stage("latency_train"), _backward_capable(self.model):
                    data["latency_train"] = measure_latency(
                        self.model, x, dev, max(2, warmup // 2), max(5, iterations // 2), backward=True, loss_fn=loss_fn
                    )
            if cfg.layer_timing:
                with stage("layer_timing"):
                    timer = LayerTimer(self.model, dev, leaf_only=cfg.leaf_only_timing)
                    timer.run(x, warmup, iterations)
                    data["timing"] = timer.summary()
                    names, exc_m = timer.matrix("exclusive")
                    _, inc_m = timer.matrix("inclusive")
                    root = inc_m[:, names.index("(root)")] if "(root)" in names else inc_m.sum(1)
                    data["_share_matrix"] = (names, exc_m / np.maximum(root[:, None], 1e-12))
                    data["_single_iter"] = timer.iterations[0] if timer.iterations else {}
                    hooked = float(np.median(root))
                    data["hook_overhead"] = {
                        "hooked_root_ms_p50": hooked,
                        "unhooked_ms_p50": lat.get("p50"),
                        "overhead_ratio": hooked / lat["p50"] - 1 if lat.get("p50") else None,
                        "kind": "measured",
                    }
                if cfg.backward_timing and trainable:
                    with stage("backward_timing"), _backward_capable(self.model):
                        bt = LayerTimer(self.model, dev, leaf_only=True, backward=True)
                        bt.run(x, max(2, warmup // 2), max(5, iterations // 4), loss_fn=loss_fn)
                        for n, v in bt.summary().items():
                            if "backward_ms" in v and n in data.get("timing", {}):
                                data["timing"][n]["backward_ms"] = v["backward_ms"]
            if cfg.census:
                with stage("census"):
                    c = OpCensus(self.model)
                    c.run(x, saved_activations=trainable)
                    data["census"] = c.summary()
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
                with stage("memory"), _backward_capable(self.model):
                    data["memory"] = {
                        "static": static_memory(self.model, optimizer),
                        "dynamic": dynamic_memory(self.model, x, dev, train_step=trainable, loss_fn=loss_fn),
                    }
                if batch_sizes or cfg.batch_scaling:
                    with stage("batch_scaling"), _backward_capable(self.model):
                        data.setdefault("memory", {})["batch_scaling"] = batch_scaling(
                            self.model, lambda b: resize_batch(x, b), list(batch_sizes or cfg.batch_scaling), dev
                        )
            if cfg.activations:
                with stage("activations"):
                    aa = ActivationAnalyzer(self.model, cfg, dev)
                    fn = input_fn or matching_input_fn(sample_input)
                    batches = itertools.chain((x,), () if extra_batches is None else extra_batches)
                    aa.observe(batches, move=lambda b: move_to(fn(b) if b is not x else b, dev))
                    data["activations"] = aa.results()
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
        if inference_only and not lat:
            raise RuntimeError(f"Unable to measure forward latency. Check model execution and inputs: {data.get('errors')}")
        data["stage_seconds"] = stage_times
        data["analysis_seconds"] = time.time() - t_start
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
        """Timing on the first batch; activation statistics over up to ``max_batches`` batches."""
        fn = input_fn or default_input_fn
        it = iter(dataloader)
        try:
            first = next(it)
        except StopIteration:
            raise ValueError("dataloader is empty") from None
        rest = []
        for i, b in enumerate(it):
            if i + 1 >= max_batches:
                break
            rest.append(b)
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
