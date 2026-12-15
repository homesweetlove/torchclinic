"""Training-stability monitoring over many real optimisation steps.

Per step and per parameterised layer we record gradient L2 norm, max |g|,
non-finite counts, weight norm and (every ``update_every`` steps) the update
ratio ``||W_t - W_{t-1}|| / ||W_{t-1}||``.  Two families of detectors are
implemented so they can be compared (EXP-005):

* **fixed**: constant thresholds (grad-norm > 1e3 explosion, < 1e-7 vanishing,
  update ratio > 1e-1 too-large step, < 1e-7 stagnation).
* **adaptive** (TorchClinic): per-layer robust baselines.  For layer *l* we keep
  an exponential moving median/MAD estimate of ``log10 ||g_l||`` during a
  warm-up window; afterwards a step is anomalous when
  ``|log g - med| > k * 1.4826 * MAD`` for ``persist`` consecutive steps.
  Vanishing is defined *relative to the network*: the layer's gradient norm is
  more than ``vanish_decades`` orders of magnitude below the median layer
  norm, persistently.  Stagnation: relative loss improvement over a window
  below ``plateau_tol`` together with median update ratio < 1e-5.
  Non-finite values are always reported immediately (both detectors).
"""

from __future__ import annotations

import contextlib
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclass
class StabilityEvent:
    step: int
    kind: str  # nonfinite | explosion | vanishing | large_update | stagnation | layer_anomaly
    layer: str
    detector: str  # fixed | adaptive
    value: float
    detail: str = ""


@dataclass
class _LayerState:
    hist: deque = field(default_factory=lambda: deque(maxlen=200))
    run: int = 0
    vrun: int = 0


class TrainingMonitor:
    def __init__(
        self,
        model: nn.Module,
        *,
        update_every: int = 1,
        warmup_steps: int = 20,
        k: float = 6.0,
        persist: int = 2,
        vanish_decades: float = 4.0,
        plateau_window: int = 50,
        plateau_tol: float = 1e-3,
        fixed_explode: float = 1e3,
        fixed_vanish: float = 1e-7,
        fixed_update_hi: float = 1e-1,
        fixed_update_lo: float = 1e-7,
        track_histograms: bool = True,
    ) -> None:
        self.model = model
        self.params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.update_every = max(1, update_every)
        self.warmup_steps, self.k, self.persist = warmup_steps, k, persist
        self.vanish_decades = vanish_decades
        self.plateau_window, self.plateau_tol = plateau_window, plateau_tol
        self.fx = dict(explode=fixed_explode, vanish=fixed_vanish, up_hi=fixed_update_hi, up_lo=fixed_update_lo)
        self.track_histograms = track_histograms
        self.step_idx = 0
        self.records: list[dict[str, Any]] = []
        self.events: list[StabilityEvent] = []
        self.losses: list[float] = []
        self.state: dict[str, _LayerState] = defaultdict(_LayerState)
        self.first_detection: dict[tuple[str, str], int] = {}
        self._prev: dict[str, torch.Tensor] = {}
        self.grad_hists: dict[str, list[np.ndarray]] = defaultdict(list)

    # ------------------------------------------------------------------ API
    @contextlib.contextmanager
    def step(self, loss: torch.Tensor | float | None = None) -> Any:
        """``with monitor.step(): loss.backward(); optimizer.step()``.

        Gradients are read when the optimizer step is about to happen: we
        snapshot weights on entry and read gradients + updates on exit (the
        gradients are still present after ``optimizer.step()`` unless zeroed).
        """
        snap = self.step_idx % self.update_every == 0
        if snap:
            self._prev = {n: p.detach().clone() for n, p in self.params.items()}
        yield self
        self.observe(loss=loss, have_prev=snap)

    def observe(self, loss: torch.Tensor | float | None = None, have_prev: bool = False) -> list[StabilityEvent]:
        step = self.step_idx
        new_events: list[StabilityEvent] = []
        lv: float | None = None
        if loss is not None:
            lv = float(loss.detach().float().item() if isinstance(loss, torch.Tensor) else loss)
            self.losses.append(lv)
            if not math.isfinite(lv):
                new_events.append(StabilityEvent(step, "nonfinite", "(loss)", "both", lv, "loss is NaN/Inf"))
        norms: dict[str, float] = {}
        # the loss of *this* step (None when it was not passed), never a previous step's value
        rec: dict[str, Any] = {"step": step, "loss": lv, "layers": {}}
        names = list(self.params)
        if not names:  # nothing trainable: only the loss can be monitored
            self.records.append(rec)
            new_events += self._adaptive(step, norms, rec)
            for e in new_events:
                self.first_detection.setdefault((e.kind, e.detector), step)
            self.events += new_events
            self.step_idx += 1
            return new_events
        ps = [self.params[n].detach() for n in names]
        with torch.no_grad():
            # batched statistics: one device->host transfer per step (no per-parameter syncs)
            stats = [torch.stack(torch._foreach_norm([p.float() for p in ps]))]
            grads = [self.params[n].grad for n in names]
            gi = [i for i, g in enumerate(grads) if g is not None]
            gs = [g.detach().float() for g in grads if g is not None]
            if gs:
                clean = [g.nan_to_num(0, 0, 0) for g in gs]
                stats.append(torch.stack(torch._foreach_norm(clean)))
                stats.append(torch.stack([c.abs().max() for c in clean]))
                stats.append(torch.stack([(~torch.isfinite(g)).sum().float() for g in gs]))
            ui = [i for i, n in enumerate(names) if have_prev and n in self._prev]
            if ui:
                stats.append(torch.stack(torch._foreach_norm([self._prev[names[i]].float() for i in ui])))
                stats.append(torch.stack(torch._foreach_norm([ps[i].float() - self._prev[names[i]].float() for i in ui])))
            host = [t.cpu().numpy() for t in stats]
            w_norm = host[0]
            g_norm = dict(zip(gi, host[1])) if gs else {}
            g_max = dict(zip(gi, host[2])) if gs else {}
            g_nf = dict(zip(gi, host[3])) if gs else {}
            k = 4 if gs else 1
            upd = {i: float(b) / max(float(a), 1e-30) for i, a, b in zip(ui, host[k], host[k + 1])} if ui else {}
            for i, n in enumerate(names):
                d: dict[str, Any] = {"w_norm": float(w_norm[i])}
                if i not in g_norm:
                    d.update(g_norm=None, nonfinite=0)
                else:
                    gn, nonfinite = float(g_norm[i]), int(g_nf[i])
                    d.update(g_norm=gn, g_max=float(g_max[i]), nonfinite=nonfinite)
                    norms[n] = gn
                    if nonfinite:
                        new_events.append(StabilityEvent(step, "nonfinite", n, "both", nonfinite, "non-finite gradient values"))
                    g_i = grads[i]
                    if self.track_histograms and step % 10 == 0 and g_i is not None:
                        gf = g_i.detach().float()
                        if gf.numel() > 0:
                            v = torch.log10(gf.abs().flatten()[:65536].clamp(min=1e-30)).cpu().numpy()
                            self.grad_hists[n].append(np.histogram(v, bins=30, range=(-30, 5))[0])
                if i in upd:
                    d["update_ratio"] = upd[i]
                rec["layers"][n] = d
        self.records.append(rec)
        new_events += self._fixed(step, rec)
        new_events += self._adaptive(step, norms, rec)
        for e in new_events:
            self.first_detection.setdefault((e.kind, e.detector), step)
        self.events += new_events
        self.step_idx += 1
        return new_events

    # ---------------------------------------------------------- detectors
    def _fixed(self, step: int, rec: dict[str, Any]) -> list[StabilityEvent]:
        out = []
        total = math.sqrt(sum((d["g_norm"] or 0.0) ** 2 for d in rec["layers"].values()))
        if total > self.fx["explode"]:
            out.append(
                StabilityEvent(step, "explosion", "(global)", "fixed", total, f"global grad norm > {self.fx['explode']:g}")
            )
        for n, d in rec["layers"].items():
            g = d.get("g_norm")
            if g is not None and 0 <= g < self.fx["vanish"] and ".bias" not in n:
                out.append(StabilityEvent(step, "vanishing", n, "fixed", g, f"grad norm < {self.fx['vanish']:g}"))
            u = d.get("update_ratio")
            if u is not None:
                if u > self.fx["up_hi"]:
                    out.append(StabilityEvent(step, "large_update", n, "fixed", u, f"update ratio > {self.fx['up_hi']:g}"))
        if step >= self.plateau_window and step % 10 == 0:
            ups = [d["update_ratio"] for d in rec["layers"].values() if d.get("update_ratio") is not None]
            if ups and float(np.median(ups)) < self.fx["up_lo"]:
                out.append(
                    StabilityEvent(
                        step,
                        "stagnation",
                        "(global)",
                        "fixed",
                        float(np.median(ups)),
                        f"median update ratio < {self.fx['up_lo']:g}",
                    )
                )
        return out

    def _adaptive(self, step: int, norms: dict[str, float], rec: dict[str, Any]) -> list[StabilityEvent]:
        out: list[StabilityEvent] = []
        logs = {n: math.log10(max(v, 1e-30)) for n, v in norms.items() if math.isfinite(v)}
        if not logs:
            out += self._plateau(step, [])
            return out
        net_med = float(np.median(list(logs.values())))
        explode_layers = 0
        for n, lg in logs.items():
            st = self.state[n]
            if len(st.hist) >= self.warmup_steps:
                h = np.fromiter(st.hist, float)
                med = float(np.median(h))
                mad = float(np.median(np.abs(h - med))) * 1.4826 + 0.05  # floor: 0.05 decades
                z = (lg - med) / mad
                st.run = st.run + 1 if z > self.k else 0
                if st.run >= self.persist:
                    explode_layers += 1
                    out.append(
                        StabilityEvent(
                            step,
                            "layer_anomaly",
                            n,
                            "adaptive",
                            float(z),
                            f"log10|g| {lg:.2f} vs baseline {med:.2f} (robust z={z:.1f})",
                        )
                    )
                    st.run = 0
                    continue  # do not absorb anomalous values into the baseline
            st.hist.append(lg)
            if ".bias" in n or "norm" in n.lower() or "bn" in n.lower():
                continue
            if lg < net_med - self.vanish_decades:
                st.vrun += 1
                if st.vrun >= max(self.persist, 3):
                    out.append(
                        StabilityEvent(
                            step, "vanishing", n, "adaptive", lg, f"{net_med - lg:.1f} decades below median layer grad norm"
                        )
                    )
                    st.vrun = 0
            else:
                st.vrun = 0
        if explode_layers >= max(1, len(logs) // 4):
            out.append(
                StabilityEvent(
                    step,
                    "explosion",
                    "(global)",
                    "adaptive",
                    float(explode_layers),
                    f"{explode_layers} layers jumped above their robust baseline",
                )
            )
        ups = [d["update_ratio"] for d in rec["layers"].values() if d.get("update_ratio") is not None]
        if ups:
            up_med = float(np.median(ups))
            self.state["__ups__"].hist.append(math.log10(max(up_med, 1e-30)))
            hist = np.fromiter(self.state["__ups__"].hist, float)
            # >= 2 so that the history before this step is never empty
            if len(hist) >= max(self.warmup_steps, 2) and up_med > 0.05 and math.log10(up_med) > np.median(hist[:-1]) + 1.0:
                out.append(
                    StabilityEvent(
                        step,
                        "large_update",
                        "(global)",
                        "adaptive",
                        up_med,
                        "median update ratio jumped >10x above its history and exceeds 5%",
                    )
                )
        out += self._plateau(step, ups)
        return out

    def _plateau(self, step: int, ups: list[float]) -> list[StabilityEvent]:
        out: list[StabilityEvent] = []
        if len(self.losses) >= self.plateau_window and step % 10 == 0:
            w = np.array(self.losses[-self.plateau_window :])
            if np.all(np.isfinite(w)):
                first, last = np.mean(w[: len(w) // 5]), np.mean(w[-len(w) // 5 :])
                rel = (first - last) / max(abs(first), 1e-12)
                ups_ok = (np.median(ups) < 1e-5) if ups else True
                if rel < self.plateau_tol and ups_ok:
                    out.append(
                        StabilityEvent(
                            step,
                            "stagnation",
                            "(global)",
                            "adaptive",
                            float(rel),
                            f"loss improved {rel * 100:.3f}% over {self.plateau_window} steps",
                        )
                    )
        return out

    # ---------------------------------------------------------- results
    def summary(self) -> dict[str, Any]:
        by_kind: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for e in self.events:
            by_kind[e.kind][e.detector] += 1
        layers = list(self.params)
        gn = {n: [r["layers"][n].get("g_norm") for r in self.records] for n in layers}
        ur = {n: [r["layers"][n].get("update_ratio") for r in self.records] for n in layers}
        return {
            "steps": self.step_idx,
            "events": [e.__dict__ for e in self.events[:2000]],
            "event_counts": {k: dict(v) for k, v in by_kind.items()},
            "first_detection": {f"{k[0]}/{k[1]}": v for k, v in self.first_detection.items()},
            "grad_norms": gn,
            "update_ratios": ur,
            "losses": self.losses,
            "grad_log_hist": {n: np.mean(v, axis=0).tolist() for n, v in self.grad_hists.items() if v},
            "grad_log_hist_range": [-30, 5],
        }
