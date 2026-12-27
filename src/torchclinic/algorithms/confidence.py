"""Diagnostic Confidence Estimation (DCE).

TorchClinic does **not** emit probabilities.  It reports *statistical stability*
of a finding and maps it to an ordinal evidence level.  Stability is estimated
with a moving-block bootstrap over repeated measurements (iterations are
serially correlated – thermal / clock / allocator state – so an i.i.d.
bootstrap would overstate certainty) and, for activation findings, with
agreement across disjoint folds of input batches.

Evidence levels (validated empirically in EXP-006, see docs):

===============  =====================================================
``strong``       stability >= 0.95 and n >= 30 and metrics agree
``moderate``     stability >= 0.80 and n >= 10
``weak``         stability >= 0.50
``insufficient`` otherwise
===============  =====================================================
"""

from __future__ import annotations

from typing import Any

import numpy as np

LEVELS = ("insufficient", "weak", "moderate", "strong")


def block_bootstrap_indices(n: int, reps: int, block: int, rng: np.random.Generator) -> np.ndarray:
    block = max(1, min(block, n))
    nblocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, nblocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    return idx


def bootstrap_shares(samples: np.ndarray, reps: int = 500, seed: int = 0, block: int | None = None) -> np.ndarray:
    """samples: [iterations, layers] of per-iteration shares -> [reps, layers] bootstrap means."""
    if samples.ndim != 2 or min(samples.shape) < 1 or reps < 1:
        raise ValueError("Bootstrap requires a nonempty [iterations, layers] array and positive repetitions")
    n = samples.shape[0]
    rng = np.random.default_rng(seed)
    block = block or max(1, int(round(n ** (1 / 3))))
    # Generate indices in the same RNG order while bounding both temporary arrays.
    chunk = max(1, 8_388_608 // (samples.nbytes + 2 * n * 8))
    result = np.empty((reps, samples.shape[1]), dtype=samples[:1].mean(axis=0).dtype)
    for start in range(0, reps, chunk):
        end = min(start + chunk, reps)
        idx = block_bootstrap_indices(n, end - start, block, rng)
        result[start:end] = samples[idx].mean(axis=1)
    return result


def rank_stability(samples: np.ndarray, k: int, reps: int = 500, seed: int = 0) -> dict[str, np.ndarray]:
    """Probability (over bootstrap) that each layer is in the top-k, is rank 1,
    and percentile CI of its mean share."""
    boots = bootstrap_shares(samples, reps, seed)
    order = np.argsort(-boots, axis=1)
    L = samples.shape[1]
    in_topk = np.zeros(L)
    top1 = np.zeros(L)
    for r in range(boots.shape[0]):
        in_topk[order[r, :k]] += 1
        top1[order[r, 0]] += 1
    return {
        "p_topk": in_topk / boots.shape[0],
        "p_top1": top1 / boots.shape[0],
        "ci_low": np.percentile(boots, 2.5, axis=0),
        "ci_high": np.percentile(boots, 97.5, axis=0),
        "boots": boots,
    }


def evidence_level(stability: float | None, n: int, agreement: float | None = None) -> str:
    if stability is None or not np.isfinite(stability):
        return "insufficient"
    if stability >= 0.95 and n >= 30 and (agreement is None or agreement >= 0.5):
        return "strong"
    if stability >= 0.80 and n >= 10:
        return "moderate"
    if stability >= 0.50:
        return "weak"
    return "insufficient"


def level_rank(level: str) -> int:
    return LEVELS.index(level) if level in LEVELS else 0


def calibration_table(stabilities: list[float], correct: list[bool], bins: int = 5) -> dict[str, Any]:
    """Reliability of stability-as-probability (used in EXP-006). Returns per-bin
    accuracy and expected calibration error.  Only meaningful with ground truth."""
    s = np.asarray(stabilities, float)
    c = np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    ece = 0.0
    for i in range(bins):
        m = (s >= edges[i]) & ((s < edges[i + 1]) if i < bins - 1 else (s <= edges[i + 1]))
        if m.sum() == 0:
            continue
        acc, conf = float(c[m].mean()), float(s[m].mean())
        ece += m.sum() / len(s) * abs(acc - conf)
        rows.append({"bin": f"[{edges[i]:.1f},{edges[i + 1]:.1f}]", "n": int(m.sum()), "mean_stability": conf, "accuracy": acc})
    return {"bins": rows, "ece": float(ece), "n": int(len(s))}


def hook_interval(
    hooked: np.ndarray | list[float], baseline: np.ndarray | list[float], reps: int, seed: int
) -> list[float] | None:
    """Within-run percentile CI. The two passes are sequential, not paired."""
    hooked = np.asarray(hooked, dtype=float)
    base = np.asarray(baseline, dtype=float)
    if hooked.ndim != 1 or base.ndim != 1:
        return None
    if reps < 100 or min(len(hooked), len(base)) < 10:
        return None
    rng = np.random.default_rng(seed)

    def medians(series: np.ndarray) -> np.ndarray:
        n = len(series)
        block = round(n ** (1 / 3))
        chunk = max(1, 8388608 // (32 * n))
        values = np.empty(reps)
        for start in range(0, reps, chunk):
            stop = min(reps, start + chunk)
            indices = block_bootstrap_indices(n, stop - start, block, rng)
            values[start:stop] = np.median(series[indices], axis=1)
        return values

    if any(not np.all(np.isfinite(x) & (x > 0)) for x in (base, hooked)):
        return None
    bounds = np.percentile(medians(hooked) / medians(base) - 1, [2.5, 97.5])
    return [float(v) for v in bounds]


def rank_candidates(names: list[str], shares: np.ndarray, boots: np.ndarray) -> list[str]:
    """Exploratory shortlist. Pair modules within each bootstrap draw, excluding the container."""
    means = shares.mean(axis=0)
    order = [j for j in np.argsort(-means) if names[j] != "(root)" or len(names) == 1]
    if not order or means[order[0]] <= 0:
        return []
    first = order[0]
    # Keep close runners-up or modules that can overtake the observed leader.
    # Chunk the paired differences to avoid another full bootstrap matrix.
    selected: list[str] = []
    for start in range(0, len(order), 128):
        idx = order[start : start + 128]
        gaps = boots[:, first, None] - boots[:, idx]
        lower = np.percentile(gaps, 2.5, axis=0)
        selected.extend(names[j] for j, lo in zip(idx, lower) if means[j] > 0 and (means[j] >= 0.95 * means[first] or lo <= 0))
    return selected
