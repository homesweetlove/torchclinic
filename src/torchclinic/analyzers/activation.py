"""Neuron / channel utilisation analysis from streaming statistics over many
input batches.

Unit = output channel.  The unit axis follows the layer that produced the
tensor: dim 1 of ``N, C, ...`` after a convolution, the last dim after a linear
layer (also on ``N, H, W, C`` tensors) or a recurrent layer; RNN outputs with
``batch_first=False`` are read as ``T, N, C`` so that samples are counted along
the batch axis.  An activation module takes the layout of the most recent
producer output with the same shape (normalisation layers in between keep the
shape); without one, rank >= 4 means channels-first and rank <= 3 last-dim.

A module called several times in one forward pass (a shared activation module,
e.g. torchvision ResNet's ``relu``) contributes its samples and one batch once
per forward; the calls are pooled unit by unit (a unit is never-active only if
it is inactive at every call site).  Calls with a different unit count than the
first call cannot be pooled and are skipped and counted (``skipped_calls``).

For every monitored module and unit we accumulate over **all observations**
(samples x spatial / temporal positions):

* ``n``        – number of observations
* ``pos``      – count of values > ``dead_threshold`` (activity frequency)
* ``sum, sumsq`` – for mean / variance (float64)
* per-batch positive counts (for fold stability)
* per-sample channel summary covariance (for redundancy)

Criteria (family dependent, see docs/algorithms.md):

* ReLU family: a unit is a *dead candidate* if it was never active in ``n``
  observations **and** the one-sided 95% upper bound on its activation
  probability (rule of three, ``3/n_samples``) is below ``dead_rate_bound``.
  ``n_samples`` counts *samples*, not positions, because positions within one
  sample are correlated.
* All families: a unit is *near-constant* if its std is below
  ``1e-3 x median unit std`` of the layer.  A constant unit carries no
  information and can in principle be folded into the next layer's bias.
* Redundancy: two non-constant units are *redundant* if the Pearson
  correlation of their per-sample summaries exceeds ``redundancy_corr``.

A single batch can never produce a "dead" verdict: at least two batches and the
statistical bound are required.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from torchclinic.core.utils import call_model, hooks_removed_on_exit, named_modules_unique, tensors_in

RELU_FAMILY = (nn.ReLU, nn.ReLU6)
SMOOTH = (nn.GELU, nn.SiLU, nn.Mish, nn.ELU, nn.Hardswish, nn.LeakyReLU, nn.PReLU, nn.SELU, nn.Softplus, nn.CELU)
SATURATING = (nn.Tanh, nn.Sigmoid, nn.Hardsigmoid, nn.Hardtanh)
PRODUCERS = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.LSTM, nn.GRU, nn.RNN)
CONVS = (nn.Conv1d, nn.Conv2d, nn.Conv3d)

# where the unit (channel) axis and the sample (batch) axis of an output are
CHANNELS_FIRST = "channels_first"  # N, C, *spatial (convolutions)
CHANNELS_LAST = "channels_last"  # N, *, C (linear layers, batch-first sequences)
TIME_MAJOR = "time_major"  # T, N, C (recurrent layers with batch_first=False)
UNBATCHED = "unbatched"  # T, C without a batch axis (unbatched recurrent input)


def producer_layout(m: nn.Module, out: torch.Tensor) -> str:
    """Layout of the output ``out`` of producer ``m``."""
    if isinstance(m, CONVS):
        return CHANNELS_FIRST
    if isinstance(m, nn.RNNBase):
        if out.dim() == 2:
            return UNBATCHED
        return CHANNELS_LAST if m.batch_first else TIME_MAJOR
    return CHANNELS_LAST


def family_of(m: nn.Module) -> str:
    if isinstance(m, RELU_FAMILY):
        return "relu"
    if isinstance(m, SMOOTH):
        return "smooth"
    if isinstance(m, SATURATING):
        return "saturating"
    return "linear"


def _channels_view(t: torch.Tensor, layout: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return (values[obs, C], per_sample_summary[S, C])."""
    if t.dim() == 0 or not t.numel() or not t.is_floating_point():
        return None
    if layout == UNBATCHED:
        t = t.unsqueeze(0)
    elif layout == TIME_MAJOR and t.dim() >= 3:
        t = t.transpose(0, 1)
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if layout == CHANNELS_FIRST and t.dim() >= 3:
        c = t.shape[1]
        per_sample = t.flatten(2).mean(-1)  # N, C
        vals = t.transpose(0, 1).reshape(c, -1).T
        return vals, per_sample
    c = t.shape[-1]
    if t.dim() == 2:
        return t, t
    vals = t.reshape(-1, c)
    per_sample = t.reshape(t.shape[0], -1, c).mean(1)
    return vals, per_sample


class _UnitStats:
    def __init__(self, name: str, family: str, cfg: Any, device: torch.device) -> None:
        self.name, self.family, self.cfg = name, family, cfg
        self.dev = device
        self.c: int | None = None
        self.n = 0
        self.samples = 0
        self.batches = 0
        self.calls = 0
        self.skipped_calls = 0
        self._last_fwd: int | None = None
        self.batch_pos: list[np.ndarray] = []
        self.batch_n: list[int] = []
        self.reservoir: list[np.ndarray] = []
        self.res_count = 0
        self.zero_frac_sum = 0.0
        self.gen = torch.Generator().manual_seed(cfg.seed)
        self.sim = False

    def _init(self, c: int) -> None:
        self.c = c
        z = lambda: torch.zeros(c, dtype=torch.float64, device=self.dev)  # noqa: E731
        self.pos, self.s1, self.s2 = z(), z(), z()
        self.vmin = torch.full((c,), float("inf"), dtype=torch.float64, device=self.dev)
        self.vmax = torch.full((c,), float("-inf"), dtype=torch.float64, device=self.dev)
        self.sim = c <= self.cfg.max_channels_for_similarity
        if self.sim:
            self.ps1 = torch.zeros(c, dtype=torch.float64, device=self.dev)
            self.ps2 = torch.zeros(c, c, dtype=torch.float64, device=self.dev)
            self.ps_n = 0

    @torch.no_grad()
    def update(self, t: torch.Tensor, layout: str = CHANNELS_LAST, fwd: int | None = None) -> None:
        """Add one call's output.  ``fwd`` identifies the forward pass: further
        calls in the same forward pool into the same batch without counting its
        samples again (``fwd=None``: every call is a new batch)."""
        r = _channels_view(t.detach(), layout)
        if r is None:
            return
        vals, per_sample = r
        vals = vals.to(torch.float64)
        if self.c is None:
            self._init(vals.shape[1])
        if vals.shape[1] != self.c:
            self.skipped_calls += 1
            return
        self.calls += 1
        pos = (vals > self.cfg.dead_threshold).sum(0).to(torch.float64)
        self.pos += pos
        self.s1 += vals.sum(0)
        self.s2 += (vals * vals).sum(0)
        self.vmin = torch.minimum(self.vmin, vals.min(0).values)
        self.vmax = torch.maximum(self.vmax, vals.max(0).values)
        self.n += vals.shape[0]
        if fwd is None or fwd != self._last_fwd:
            self._last_fwd = fwd
            self.samples += per_sample.shape[0]
            self.batches += 1
            self.batch_pos.append(pos.cpu().numpy())
            self.batch_n.append(int(vals.shape[0]))
        else:  # another call site of a shared module in the same forward: same samples, same batch
            self.batch_pos[-1] = self.batch_pos[-1] + pos.cpu().numpy()
            self.batch_n[-1] += int(vals.shape[0])
        self.zero_frac_sum += float((vals.abs() <= 1e-12).double().mean()) * vals.shape[0]
        if self.sim:
            ps = per_sample.to(torch.float64)
            self.ps1 += ps.sum(0)
            self.ps2 += ps.T @ ps
            self.ps_n += ps.shape[0]
        # reservoir of raw values for distributions
        flat = vals.flatten()
        k = min(256, flat.numel())
        idx = torch.randint(0, flat.numel(), (k,), generator=self.gen).to(flat.device)
        if self.res_count < self.cfg.reservoir_size:
            self.reservoir.append(flat[idx].float().cpu().numpy())
            self.res_count += k

    def _design_effect(self, freq: np.ndarray) -> tuple[float, str]:
        """Kish design effect from between-batch variance of activity rates.

        Under independent samples, the batch activity rate of a unit has variance
        ~ p(1-p)/s_b (s_b = samples per batch; positions inside one sample are
        treated as fully correlated, which is the conservative choice).  Extra
        between-batch variance means samples are not independent (ordered /
        clustered data, repeated augmentations) and the effective sample size is
        ``n / deff``.  deff < 1 is clipped to 1 (never inflate n)."""
        if self.batches < 5:
            return 1.0, "unchecked (fewer than 5 batches); samples assumed independent"
        bp = np.stack(self.batch_pos)  # [batches, units] positive counts
        nb = np.asarray(self.batch_n, float)[:, None]
        rates = bp / nb
        sb = self.samples / self.batches
        ok = (freq > 0.01) & (freq < 0.99)
        if ok.sum() < 3:
            return 1.0, "unchecked (too few partially active units)"
        p = freq[ok]
        ratio = rates[:, ok].var(axis=0, ddof=1) / (p * (1 - p) / sb)
        deff = float(max(1.0, np.median(ratio)))
        return deff, f"estimated from {int(ok.sum())} units over {self.batches} batches"

    def finalize(self) -> dict[str, Any]:
        cfg = self.cfg
        if self.c is None or self.n == 0:
            return {"name": self.name, "family": self.family, "units": 0, "note": "no floating-point output observed"}
        n = self.n
        mean = (self.s1 / n).cpu().numpy()
        var = np.maximum((self.s2 / n).cpu().numpy() - mean**2, 0.0)
        std = np.sqrt(var)
        pos = self.pos.cpu().numpy()
        freq = pos / n
        med_std = float(np.median(std[std > 0])) if np.any(std > 0) else 0.0
        const = std <= max(1e-3 * med_std, 1e-12)
        deff, deff_note = self._design_effect(freq)
        n_eff = self.samples / deff
        bound = 3.0 / max(n_eff, 1.0)  # rule of three on the *effective* number of independent samples
        enough = self.batches >= 2 and bound < cfg.dead_rate_bound
        if self.family == "relu":
            never = pos == 0
            dead = never & enough
        else:
            never = np.zeros_like(const)
            dead = np.zeros_like(const)
        # fold stability of the "never active" / "constant" verdict
        folds = min(5, self.batches)
        stability = None
        if folds >= 2:
            bp = np.stack(self.batch_pos)
            chunks = np.array_split(np.arange(self.batches), folds)
            fold_dead = np.stack([bp[c].sum(0) == 0 for c in chunks])
            target = never if self.family == "relu" else const
            if target.any():
                stability = float(fold_dead[:, target].mean())
            fold_sets = [set(np.where(f)[0]) for f in fold_dead]
            jacc = []
            for i in range(folds):
                for j in range(i + 1, folds):
                    u = fold_sets[i] | fold_sets[j]
                    jacc.append(len(fold_sets[i] & fold_sets[j]) / len(u) if u else 1.0)
            fold_jaccard = float(np.mean(jacc))
        else:
            fold_jaccard = None
        # redundancy
        redundant_units: list[int] = []
        pairs: list[tuple[int, int, float]] = []
        # independent samples behind the per-sample summaries: a shared module adds one
        # summary per call, but the calls of one forward see the same samples
        n_ind = min(self.ps_n, self.samples) if self.sim else 0
        if self.sim and n_ind >= 30:
            m1 = self.ps1 / self.ps_n
            cov = self.ps2 / self.ps_n - torch.outer(m1, m1)
            d = torch.sqrt(torch.clamp(torch.diag(cov), min=0))
            corr = (cov / torch.outer(d, d).clamp(min=1e-30)).cpu().numpy()
            valid = (~const) & (d.cpu().numpy() > 1e-12)
            np.fill_diagonal(corr, 0.0)
            corr[~valid, :] = 0.0
            corr[:, ~valid] = 0.0
            # Fisher-z lower 95% bound of |r| must exceed the threshold (guards against small-sample noise)
            nn_ = max(n_ind - 3, 1)
            z = np.arctanh(np.clip(np.abs(corr), 0, 1 - 1e-12))
            lower = np.tanh(z - 1.96 / np.sqrt(nn_))
            hi = (lower >= cfg.redundancy_corr) & (n_ind >= 30)
            kept: list[int] = []
            for i in range(self.c):
                if not valid[i]:
                    continue
                if any(hi[i, k] for k in kept):
                    redundant_units.append(i)
                else:
                    kept.append(i)
            ii, jj = np.where(np.triu(hi, 1))
            pairs = [(int(a), int(b), float(corr[a, b])) for a, b in list(zip(ii, jj))[:50]]
        removable = set(np.where(dead | const)[0].tolist()) | set(redundant_units)
        res = np.concatenate(self.reservoir) if self.reservoir else np.zeros(0)
        res = res.astype(np.float64)[np.isfinite(res)]  # float32 data with a tiny range cannot form 40 bins
        hist_counts, hist_edges = np.histogram(res, bins=40) if res.size else (np.zeros(0), np.zeros(0))
        return {
            "name": self.name,
            "family": self.family,
            "units": int(self.c),
            "observations": int(n),
            "samples": int(self.samples),
            "batches": int(self.batches),
            "calls_per_batch": float(self.calls / self.batches) if self.batches else 0.0,
            "skipped_calls": int(self.skipped_calls),
            "sparsity": float(self.zero_frac_sum / n),
            "activity_rate_mean": float(freq.mean()),
            "never_active_units": np.where(never)[0].tolist(),
            "dead_units": np.where(dead)[0].tolist(),
            "constant_units": np.where(const)[0].tolist(),
            "redundant_units": redundant_units,
            "correlation_measured": self.sim and n_ind >= 30,
            "redundant_pairs": pairs,
            "removable_units": sorted(removable),
            "removable_fraction": len(removable) / self.c,
            "dead_rate_upper_bound": bound,
            "effective_samples": float(n_eff),
            "design_effect": float(deff),
            "independence_check": deff_note,
            "evidence_sufficient": bool(enough),
            "fold_stability": stability,
            "fold_jaccard": fold_jaccard,
            "unit_activity_rate": freq.tolist() if self.c <= 4096 else None,
            "unit_std": std.tolist() if self.c <= 4096 else None,
            "unit_mean": mean.tolist() if self.c <= 4096 else None,
            "hist": {"counts": hist_counts.tolist(), "edges": hist_edges.tolist()},
            "value_min": float(self.vmin.min().item()),
            "value_max": float(self.vmax.max().item()),
        }


class ActivationAnalyzer:
    def __init__(
        self, model: nn.Module, cfg: Any, device: torch.device, include_producers: bool = True, layers: list[str] | None = None
    ) -> None:
        self.model, self.cfg, self.device = model, cfg, device
        self.stats: dict[str, _UnitStats] = {}
        self.handles: list[Any] = []
        mods = named_modules_unique(model)
        self.targets: list[tuple[str, nn.Module]] = []
        for n, m in mods:
            if layers is not None and n not in layers:
                continue
            fam = family_of(m)
            if fam != "linear" or (include_producers and isinstance(m, PRODUCERS)):
                self.targets.append((n, m))
                self.stats[n] = _UnitStats(n, fam, cfg, device)
        target_ids = {id(m) for _, m in self.targets}
        # producers that are not monitored still report the layout of their outputs
        self._layout_only = [m for _, m in mods if isinstance(m, PRODUCERS) and id(m) not in target_ids]
        self._recent: list[tuple[tuple[int, ...], str]] = []  # (shape, layout) of producer outputs in this forward
        self._fwd = 0

    def _remember(self, m: nn.Module, t: torch.Tensor) -> str:
        layout = producer_layout(m, t)
        self._recent.append((tuple(t.shape), layout))
        if len(self._recent) > 512:
            del self._recent[:256]
        return layout

    def _layout_for(self, t: torch.Tensor) -> str:
        """Layout of an activation output: that of the latest producer output of the same shape."""
        shape = tuple(t.shape)
        for s, layout in reversed(self._recent):
            if s == shape:
                return layout
        return CHANNELS_FIRST if t.dim() >= 4 else CHANNELS_LAST

    def _layout_hook(self, m: nn.Module, args: Any, out: Any) -> None:
        t = next(iter(tensors_in(out)), None)
        if t is not None:
            self._remember(m, t)

    def _hook(self, name: str) -> Any:
        def h(m: nn.Module, args: Any, out: Any) -> None:
            t = next(iter(tensors_in(out)), None)
            if t is None:
                return
            layout = self._remember(m, t) if isinstance(m, PRODUCERS) else self._layout_for(t)
            self.stats[name].update(t, layout, self._fwd)

        return h

    def observe(self, batches: Any, max_batches: int | None = None, move: Any = None) -> int:
        """Run the model without autograd over ``batches`` and update the statistics.

        The model runs in its current mode; :class:`~torchclinic.Doctor` puts it
        in eval mode first (dropout / batch-norm updates would distort the
        statistics)."""
        count = 0
        with hooks_removed_on_exit(self.handles):
            for n, m in self.targets:
                self.handles.append(m.register_forward_hook(self._hook(n)))
            for m in self._layout_only:
                self.handles.append(m.register_forward_hook(self._layout_hook))
            with torch.inference_mode():
                for b in batches:
                    if max_batches is not None and count >= max_batches:
                        break
                    x = move(b) if move else b
                    self._fwd += 1
                    self._recent.clear()
                    call_model(self.model, x)
                    count += 1
        return count

    def results(self) -> dict[str, Any]:
        layers = {n: st.finalize() for n, st in self.stats.items()}
        total_units = sum(v.get("units", 0) for v in layers.values())
        return {
            "layers": layers,
            "total_units": total_units,
            "criteria": {
                "dead_threshold": self.cfg.dead_threshold,
                "dead_rate_bound": self.cfg.dead_rate_bound,
                "redundancy_corr": self.cfg.redundancy_corr,
                "constant_rel_std": 1e-3,
                "unit_axis": "channels after convolutions, last dim after linear / recurrent layers "
                "(matched by output shape); rank >= 4 channels-first otherwise",
            },
        }
