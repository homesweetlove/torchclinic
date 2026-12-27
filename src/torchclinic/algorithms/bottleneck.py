"""Multi-Metric Bottleneck Detection (MMBD).

Location: rank modules by *exclusive* time share (no double counting of
nested modules).  A module is *flagged* only if the lower end of the
block-bootstrap 95% CI of its share exceeds ``tau`` – a single noisy
iteration cannot create a bottleneck.

Type: the measured exclusive time ``t`` is compared to roofline floors computed
from the operator census and the *measured* device peaks::

    t_compute  = FLOPs / peak_flops
    t_memory   = (bytes_read + bytes_written) / peak_bw
    t_transfer = cross_device_bytes / h2d_bw
    t_copy     = 2 * same_device_copy_bytes / peak_bw

``explained = max(floors) / t``.  If ``explained < 0.3`` the time is not
explained by arithmetic or traffic and the module is typed ``overhead``
(kernel-launch latency, Python control flow, synchronisation, small kernels).
Otherwise the type is the largest floor (``compute`` / ``memory`` /
``transfer`` / ``copy``).  Modules with a timing CV above 0.3 are marked
``unstable``.  If the census is unavailable the type is ``unknown``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from torchclinic.algorithms.confidence import evidence_level, rank_candidates, rank_stability


def classify(
    t_ms: float,
    ex: dict[str, float] | None,
    peaks: dict[str, float] | None,
    host_ms: float | None = None,
    use_host: bool = True,
) -> dict[str, Any]:
    """Type a module's time.  ``host_ms`` is the host-side (dispatch) time of the
    same module; on an asynchronous device, host time close to device time
    means the GPU was waiting for the CPU (launch / Python bound)."""
    if not ex or not peaks or not t_ms > 0:
        return {"type": "unknown", "explained": None, "floors_ms": None}
    t = t_ms / 1e3
    pf, bw = peaks.get("flops") or np.nan, peaks.get("bandwidth") or np.nan
    if not (np.isfinite(pf) and np.isfinite(bw) and pf > 0 and bw > 0):
        # without a valid roofline reference the floors are undefined
        return {"type": "unknown", "explained": None, "floors_ms": None}
    h2d = peaks.get("h2d")
    if h2d is None or not np.isfinite(h2d) or h2d <= 0:
        h2d = bw
    fl = ex.get("flops", 0.0) + ex.get("flops_pointwise", 0.0)
    traffic = ex.get("bytes_read", 0.0) + ex.get("bytes_written", 0.0)
    floors = {
        "compute": fl / pf,
        "memory": traffic / bw,
        "transfer": ex.get("xfer_bytes", 0.0) / h2d,
        "copy": 2 * ex.get("copy_bytes", 0.0) / bw,
    }
    kind = max(floors, key=lambda k: floors[k])
    explained = floors[kind] / t
    if ex.get("xfer_bytes", 0.0) > 0 and floors["transfer"] >= 0.3 * floors[kind]:
        kind = "transfer"
    elif traffic > 0 and 2 * ex.get("copy_bytes", 0.0) >= 0.5 * traffic:
        kind = "copy"  # materialising copies account for >= half of the traffic
    # host time only signals launch/Python-bound execution on an asynchronous device
    # (CUDA); older peak dicts without the flag mark CUDA by a measured h2d bandwidth
    is_async = peaks.get("async")
    if is_async is None:
        is_async = bool(np.isfinite(peaks.get("h2d") or np.nan))
    host_bound = bool(use_host and host_ms is not None and is_async and host_ms >= 0.7 * t_ms)
    if kind != "transfer" and (explained < 0.3 or (host_bound and explained < 0.7)):
        kind = "overhead"
    ai = fl / traffic if traffic > 0 else None
    return {
        "type": kind,
        "explained": float(explained),
        "floors_ms": {k: v * 1e3 for k, v in floors.items()},
        "arith_intensity": ai,
        "machine_balance": pf / bw,
        "achieved_flops": fl / t,
        "achieved_bw": traffic / t,
        "frac_peak_flops": (fl / t) / pf,
        "frac_peak_bw": (traffic / t) / bw,
        "host_bound": host_bound,
    }


def detect(
    timing: dict[str, Any],
    share_matrix: tuple[list[str], np.ndarray],
    census: dict[str, Any] | None,
    peaks: dict[str, float] | None,
    tau: float = 0.10,
    k: int = 5,
    reps: int = 500,
    seed: int = 0,
    exclude: tuple[str, ...] = (),
) -> dict[str, Any]:
    names, shares = share_matrix
    keep = [i for i, n in enumerate(names) if n not in exclude]
    names = [names[i] for i in keep]
    shares = shares[:, keep]
    n_iter = shares.shape[0]
    if not names:
        return {"tau": tau, "k": k, "iterations": n_iter, "ranking": [], "flagged": []}
    rs = rank_stability(shares, k=min(k, len(names)), reps=reps, seed=seed)
    mean = shares.mean(axis=0)
    order = np.argsort(-mean)
    excl = (census or {}).get("exclusive", {})
    rows = []
    for rank, j in enumerate(order, start=1):
        n = names[j]
        t = timing.get(n, {})
        t_ms = t.get("exclusive_ms", {}).get("mean", 0.0)
        cv = t.get("exclusive_ms", {}).get("cv", 0.0)
        host = t.get("host_exclusive_ms", {}).get("mean", None)
        dynamic = t.get("min_calls_per_iter", t.get("calls_per_iter")) != t.get("calls_per_iter")
        cls = classify(t_ms, None if dynamic else excl.get(n), peaks, host_ms=host)
        # Pooling work is approximated per input element. The missing cost
        # cannot distinguish window traversal from Python/dispatch overhead.
        ops = (census or {}).get("op_histogram", {}).get(n, {})
        if (
            cls["type"] == "overhead"
            and not cls.get("host_bound")
            and ops
            and all(op.startswith("aten.") and "_pool" in op for op in ops)
        ):
            cls["type"] = "unknown"
            cls["reason"] = "Pooling cost is approximate. Unexplained time alone cannot establish overhead."
        flagged = bool(rs["ci_low"][j] >= tau)
        stab = float(np.mean(rs["boots"][:, j] >= tau)) if flagged else float(rs["p_topk"][j])
        rows.append(
            {
                "rank": rank,
                "layer": n,
                "share_mean": float(mean[j]),
                "share_ci": [float(rs["ci_low"][j]), float(rs["ci_high"][j])],
                "p_top1": float(rs["p_top1"][j]),
                "p_topk": float(rs["p_topk"][j]),
                "exclusive_ms": t_ms,
                "host_exclusive_ms": host,
                "cv": cv,
                "unstable": bool(cv > 0.3),
                "dynamic_calls": dynamic,
                "active_iterations": t.get("active_iterations", n_iter),
                "flagged": flagged,
                "stability": stab,
                "evidence": evidence_level(stab, n_iter),
                **cls,
            }
        )
    return {
        "tau": tau,
        "k": k,
        "iterations": n_iter,
        "ranking": rows,
        "rank_candidates": rank_candidates(names, shares, rs["boots"]),
        "flagged": [r["layer"] for r in rows if r["flagged"]],
    }


# --- single-metric baselines (used in EXP-003 / EXP-006) ----------------------------


def rank_by(values: dict[str, float]) -> list[str]:
    return [k for k, _ in sorted(values.items(), key=lambda kv: -kv[1])]


def baseline_rankings(
    timing: dict[str, Any],
    census: dict[str, Any] | None,
    structure: dict[str, Any],
    single_iter: dict[str, dict[str, float]] | None = None,
    exclude: tuple[str, ...] = (),
) -> dict[str, list[str]]:
    names = [n for n in timing if n not in exclude and "exclusive_ms" in timing[n]]
    out = {
        "inclusive_time": rank_by({n: timing[n]["inclusive_ms"]["mean"] for n in names}),
        "exclusive_time_mean": rank_by({n: timing[n]["exclusive_ms"]["mean"] for n in names}),
        "params": rank_by({n: structure["layers"].get(n, {}).get("params_own", 0) for n in names}),
    }
    if census:
        ex = census["exclusive"]
        out["flops"] = rank_by({n: ex.get(n, {}).get("flops", 0.0) + ex.get(n, {}).get("flops_pointwise", 0.0) for n in names})
        out["memory_traffic"] = rank_by(
            {n: ex.get(n, {}).get("bytes_read", 0.0) + ex.get(n, {}).get("bytes_written", 0.0) for n in names}
        )
    if single_iter:
        out["exclusive_time_single"] = rank_by({n: single_iter.get(n, {}).get("exclusive", 0.0) for n in names})
    return out


def qualify_alerts(result: dict[str, Any], overhead: dict[str, Any]) -> None:
    """Apply the inference alert policy without changing raw MMBD ranking or CIs."""
    rows = result["ranking"]
    count = sum(row["layer"] != "(root)" for row in rows)
    threshold = max(result["tau"], 1.5 / count if 2 <= count <= 10 else 0.0)
    floor = max(0.0, overhead["hooked_root_ms_p50"] - overhead["unhooked_ms_p50"]) / max(1, count)
    result.update(raw_flagged=result["flagged"], alert_threshold=threshold, hook_floor_ms=floor)
    for row in rows:
        row["raw_flagged"] = row["flagged"]
        reason = None
        if row["layer"] == "(root)" and count:
            reason = "Container includes instrumentation and functional work"
        elif row["share_ci"][0] < threshold:
            reason = "Lower share bound below alert threshold"
        elif row["exclusive_ms"] <= floor:
            reason = "Within estimated hook cost"
        row["withheld_reason"] = reason
        row["flagged"] = reason is None
    result["flagged"] = [row["layer"] for row in rows if row["flagged"]]
