"""Turn diagnostics into recommendations.  Every recommendation states the
problem, its likely cause, the measurements it is based on, the proposed
action, the expected effect (and whether that effect was *measured* by a
what-if trial or is an *estimate*), risks, evidence level and whether further
verification is required.  Nothing is applied to the model."""

from __future__ import annotations

from typing import Any

from torchclinic.algorithms.priority import prioritize
from torchclinic.core.utils import fmt_bytes


def _rec(
    category: str,
    title: str,
    problem: str,
    cause: str,
    evidence: dict[str, Any],
    action: str,
    effect: str,
    benefit: float,
    effect_kind: str,
    risks: str,
    risk: int,
    effort: int,
    level: str,
    layers: list[str] | None = None,
    needs_verification: bool | None = None,
) -> dict[str, Any]:
    return {
        "category": category,
        "title": title,
        "problem": problem,
        "cause": cause,
        "evidence_detail": evidence,  # the measurements the recommendation is based on
        "evidence": level,  # ordinal evidence level (DCE)
        "action": action,
        "expected_effect": effect,
        "benefit": max(0.0, float(benefit)),
        "effect_kind": effect_kind,
        "risks": risks,
        "risk": risk,
        "effort": effort,
        "layers": layers or [],
        "needs_verification": (level in ("weak", "insufficient") or effect_kind != "measured")
        if needs_verification is None
        else needs_verification,
    }


ACTION_BY_TYPE = {
    "compute": (
        "Reduce arithmetic: mixed precision (bf16/fp16) to use tensor cores, or structured pruning / "
        "narrower layer if utilisation analysis supports it.",
        1,
    ),
    "memory": (
        "Reduce memory traffic: fuse element-wise ops (torch.compile), lower precision, avoid materialising intermediates.",
        2,
    ),
    "transfer": (
        "Remove host<->device transfers from forward(): move constants/buffers to the device once "
        "(register_buffer), use pin_memory + non_blocking for inputs.",
        1,
    ),
    "copy": (
        "Remove unnecessary tensor copies (.contiguous(), .clone(), dtype casts) or restructure so "
        "the consumer accepts the original layout.",
        2,
    ),
    "overhead": (
        "Time is not explained by FLOPs or bytes: reduce kernel-launch / Python overhead "
        "(vectorise loops, fuse small ops, CUDA Graphs / torch.compile, larger batch).",
        2,
    ),
    "unknown": ("Inspect this module with the detailed mode / torch.profiler.", 2),
}


def build_recommendations(r: dict[str, Any]) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    trials = r.get("trials", {}) or {}
    bn = r.get("bottlenecks") or {}
    # 1. bottlenecks ---------------------------------------------------------------
    for row in bn.get("ranking", [])[:10]:
        if not row["flagged"]:
            continue
        typ = row["type"]
        action, effort = ACTION_BY_TYPE.get(typ, ACTION_BY_TYPE["unknown"])
        if r.get("device", {}).get("type") == "cpu":
            if typ == "compute":
                action = "Use torch.profiler to identify the dominant CPU operator. Compare thread counts at a fixed batch size and check output quality."
            elif typ == "overhead":
                action = (
                    "Inspect Python loops and small operators with torch.profiler. Compare a vectorized version without hooks."
                )
        expl = row.get("explained")
        recs.append(
            _rec(
                "bottleneck",
                f"Inspect {row['layer']} · possible {typ} constraint",
                f"{row['layer']} takes {row['share_mean'] * 100:.1f}% of hooked forward time "
                f"(95% CI {row['share_ci'][0] * 100:.1f}–{row['share_ci'][1] * 100:.1f}%).",
                {
                    "compute": "arithmetic dominates (roofline compute floor is largest)",
                    "memory": "memory traffic dominates (low arithmetic intensity)",
                    "transfer": "cross-device copies inside forward",
                    "copy": "same-device materialising copies dominate its traffic",
                    "overhead": f"only {expl * 100 if expl else 0:.0f}% of its time is explained by FLOPs/bytes",
                    "unknown": "varying module call counts"
                    if row.get("dynamic_calls")
                    else row.get("reason", "insufficient operator or device evidence"),
                }.get(typ, ""),
                {
                    "exclusive_ms": row["exclusive_ms"],
                    "share_ci": row["share_ci"],
                    "cv": row["cv"],
                    "floors_ms": row.get("floors_ms"),
                    "explained": expl,
                    "p_top1": row["p_top1"],
                },
                action,
                "Upper bound: removing the layer cost entirely would save "
                f"{row['share_mean'] * 100:.1f}% of forward time; realistic gain is lower.",
                row["share_ci"][0] * 0.5,
                "estimated",
                "Changes to the layer may alter numerics; verify accuracy.",
                2 if typ in ("compute",) else 1,
                effort,
                row["evidence"],
                [row["layer"]],
            )
        )

    # 2. mixed precision (measured trial) ---------------------------------------------------
    def comparable(trial: dict[str, Any]) -> bool:
        # A speed ratio alone says nothing about numerical agreement.
        error = trial.get("output_rel_err")
        return error is not None and 0 <= error < 1e-2

    best = None
    for key in ("amp_bf16", "amp_fp16", "channels_last_amp"):
        t = trials.get(key)
        if t and comparable(t) and "speedup" in t and (best is None or t["speedup"] > best[1]["speedup"]):
            best = (key, t)
    if best and best[1]["speedup"] > 1.1:
        key, t = best
        err = t.get("output_rel_err")
        recs.append(
            _rec(
                "precision",
                f"Mixed precision ({key.replace('amp_', '')}) speeds up inference {t['speedup']:.2f}x",
                "The original inference path was slower on this batch.",
                "Autocast may change kernel selection and memory traffic.",
                {"baseline_p50_ms": trials["baseline_fp32"]["p50_ms"], "trial_p50_ms": t["p50_ms"], "output_rel_err": err},
                "Repeat the inference trial on representative batches. Verify task quality before adopting autocast.",
                f"Measured {t['speedup']:.2f}x speed-up on a model copy (inference, this input).",
                1 - 1 / t["speedup"],
                "measured",
                f"Output relative error {err:.2e} in the trial; validate task accuracy."
                if err is not None
                else "Validate task accuracy.",
                1 if (err is not None and err < 1e-2) else 2,
                1,
                "moderate",
                needs_verification=True,
            )
        )
    cl = trials.get("channels_last")
    if cl and comparable(cl) and cl.get("speedup", 0) > 1.1:
        recs.append(
            _rec(
                "layout",
                f"channels_last memory format: {cl['speedup']:.2f}x",
                "The channels-last trial ran faster on this input.",
                "cuDNN kernels are often faster in NHWC.",
                {"trial_p50_ms": cl["p50_ms"]},
                "model.to(memory_format=torch.channels_last) and convert inputs.",
                f"Measured {cl['speedup']:.2f}x on a model copy.",
                1 - 1 / cl["speedup"],
                "measured",
                "Verify task accuracy and include input conversion costs when benchmarking.",
                1,
                1,
                "moderate",
                needs_verification=True,
            )
        )
    bx = trials.get("batch_x2")
    if bx and bx.get("throughput_gain", 0) > 1.15:
        recs.append(
            _rec(
                "batch",
                f"Larger batch raises throughput {bx['throughput_gain']:.2f}x",
                "The smaller batch processed fewer samples per second.",
                "Batching may amortize per-call overhead.",
                {"throughput_base": bx["throughput_base"], "throughput_x2": bx["throughput_x2"]},
                f"Increase batch size (tested {bx['batch']}) if latency per request allows.",
                f"Measured {bx['throughput_gain']:.2f}x samples/s with doubled batch.",
                1 - 1 / bx["throughput_gain"],
                "measured",
                "Check latency and peak memory on real requests. The trial repeats existing samples.",
                2,
                1,
                "moderate",
                needs_verification=True,
            )
        )
    # 3. memory -----------------------------------------------------------------------
    mem = r.get("memory", {})
    dyn = mem.get("dynamic", {})
    growth = (dyn.get("inference_alloc_growth") or {}).get("value")
    if growth and growth > 1024 * 1024:
        recs.append(
            _rec(
                "memory",
                "Allocated memory grows across repeated inference calls",
                f"Allocated memory grew by {fmt_bytes(growth)} over repeated calls.",
                "Tensors are being kept alive between calls (caches, lists, module attributes).",
                {"series": dyn.get("inference_alloc_series")},
                "Find and release references kept across calls; detach and move cached tensors off the graph.",
                "Prevents eventual OOM.",
                0.0,
                "estimated",
                "None.",
                1,
                2,
                "moderate",
            )
        )
    retained = dyn.get("retained_tensor_attributes") or {}
    if retained:
        recs.append(
            _rec(
                "memory",
                "forward() stores tensors as module attributes",
                f"{len(retained)} tensor attribute(s) created during forward: {', '.join(list(retained)[:5])}",
                "Storing activations on modules keeps them (and possibly the autograd graph) alive.",
                {"attributes": retained},
                "Return values instead of storing them, or store .detach()ed copies only when needed.",
                f"Frees ~{fmt_bytes(sum(retained.values()))} per call.",
                0.0,
                "measured",
                "None.",
                1,
                1,
                "strong",
                list(retained),
            )
        )
    saved = (r.get("census") or {}).get("total", {}).get("saved_bytes")
    params_b = (mem.get("static", {}).get("parameters") or {}).get("value") or 0
    if saved and params_b and saved > 2 * params_b and saved > 64 * 1024**2:
        recs.append(
            _rec(
                "memory",
                "Saved activations dominate training memory",
                f"Autograd saves {fmt_bytes(saved)} of activations per step vs {fmt_bytes(params_b)} of parameters.",
                "Activations of every layer are kept for backward.",
                {"saved_activation_bytes": saved, "parameter_bytes": params_b},
                "Activation checkpointing (torch.utils.checkpoint) on the largest repeated blocks, or bf16 activations.",
                "Estimated: memory for checkpointed blocks drops to their inputs; "
                "typically ~20-35% extra compute (literature value, not measured here).",
                0.0,
                "estimated",
                "Slower training step.",
                1,
                2,
                "moderate",
            )
        )
    bs = mem.get("batch_scaling", {}) or {}
    est_max = (bs.get("fit") or {}).get("est_max_batch_in_free_memory")
    # only a headroom finding when the estimate exceeds the analysed batch (it is negative under memory pressure)
    if est_max is not None and est_max > (r.get("batch_size") or 0):
        recs.append(
            _rec(
                "batch",
                "Memory headroom for larger batches",
                f"Peak memory grows {fmt_bytes(bs['fit']['bytes_per_sample'])} per sample.",
                "Linear fit over measured batch sizes.",
                bs["fit"],
                f"Batch sizes up to ~{bs['fit']['est_max_batch_in_free_memory']} fit in currently free memory (estimate).",
                "Enables throughput gains; see batch trial.",
                0.0,
                "estimated",
                "Free memory is shared with other processes (unified memory on integrated GPUs).",
                1,
                1,
                "moderate",
            )
        )
    # 4. utilisation / pruning (CEA) -------------------------------------------------------
    for g in (r.get("efficiency") or {}).get("groups", [])[:8]:
        if r.get("inference_only") or g["evidence"] == "insufficient" or g["removable_fraction"] < 0.05:
            continue
        recs.append(
            _rec(
                "pruning",
                f"{g['removable_fraction'] * 100:.0f}% of units after {g['activation']} are removable candidates",
                f"{g['dead']} dead, {g['constant']} constant and {g['redundant']} redundant of {g['units']} units.",
                "Units never activate / never vary over the analysed inputs, or duplicate another unit.",
                {
                    "fold_stability": g["fold_stability"],
                    "group_cost_ms": g["group_cost_ms"],
                    "producers": g["producers"],
                    "consumers": g["consumers"],
                },
                "Structured pruning of these units on a copy, then re-validate accuracy (fine-tune if needed). "
                "Analyse more / more diverse inputs first if evidence is weak.",
                f"Estimated saving up to {g['est_saving_ms']:.3f} ms per forward (assumes cost ∝ channels).",
                (g["est_saving_share"] or 0.0) * 0.5,
                "estimated",
                "Units inactive on analysed data may be needed for unseen inputs.",
                3,
                3,
                g["evidence"],
                [g["activation"], *g["producers"]],
                needs_verification=True,
            )
        )
        if g["family"] == "relu" and g["units"] and g["dead"] / g["units"] > 0.2:
            recs.append(
                _rec(
                    "activation",
                    f"High dead-ReLU fraction at {g['activation']}",
                    f"{g['dead'] / g['units'] * 100:.0f}% of ReLU units never activated.",
                    "Large negative biases / high learning rate / poor initialisation.",
                    {"dead": g["dead"], "units": g["units"]},
                    "Consider LeakyReLU/GELU, lower LR or re-initialisation (training-time change).",
                    "Recovers representational capacity (not quantified).",
                    0.0,
                    "estimated",
                    "Requires retraining.",
                    2,
                    2,
                    g["evidence"],
                    [g["activation"]],
                    True,
                )
            )
    for name, a in ((r.get("activations") or {}).get("layers", {}) or {}).items():
        if a.get("family") == "saturating" and a.get("units") and len(a.get("constant_units", [])) / a["units"] > 0.2:
            recs.append(
                _rec(
                    "activation",
                    f"Saturated units at {name}",
                    f"{len(a['constant_units'])} of {a['units']} units are constant (saturated).",
                    "Saturating activation driven into flat region.",
                    {"units": a["units"]},
                    "Normalise pre-activations or use a non-saturating activation.",
                    "Restores gradient flow (not quantified).",
                    0.0,
                    "estimated",
                    "Requires retraining.",
                    2,
                    2,
                    "moderate",
                    [name],
                    True,
                )
            )
    # 5. structural rules -------------------------------------------------------------
    for c in (r.get("structure") or {}).get("inefficiency_candidates", []):
        rule = c["rule"]
        text = {
            "unused_module": ("Remove the unused module or exclude it from the optimizer.", 1, 1),
            "bias_before_batchnorm": ("Set bias=False on the layer before BatchNorm.", 1, 1),
            "consecutive_linear": ("Fuse the two Linear layers (W2·W1) or insert the intended non-linearity.", 2, 2),
            "tensor_core_alignment": ("Pad dimensions to a multiple of 8 when using fp16/bf16.", 2, 2),
        }.get(rule, ("Review.", 2, 2))
        recs.append(
            _rec(
                "structure",
                f"{rule.replace('_', ' ')}: {c['layer']}",
                c["detail"],
                "Static model structure (rule-based check).",
                c,
                text[0],
                "Small parameter / compute reduction (not quantified).",
                0.0,
                "estimated",
                "Low.",
                text[1],
                text[2],
                "moderate",
                [c["layer"]],
                True,
            )
        )
    # 6. data movement from census ------------------------------------------------------
    cen = r.get("census") or {}
    for n, ex in (cen.get("exclusive") or {}).items():
        if ex.get("xfer_bytes", 0) > 0 and not any(n in rr["layers"] for rr in recs if rr["category"] == "bottleneck"):
            share = (r.get("timing") or {}).get(n, {}).get("share_mean", 0.0)
            recs.append(
                _rec(
                    "data_movement",
                    f"Host<->device copy inside {n}",
                    f"{int(ex['xfer_ops'])} cross-device copies ({fmt_bytes(ex['xfer_bytes'])}) per forward.",
                    "Tensors created on / moved to another device inside forward().",
                    {"xfer_bytes": ex["xfer_bytes"], "time_share": share},
                    ACTION_BY_TYPE["transfer"][0],
                    f"Up to {share * 100:.1f}% of forward time (this module's share).",
                    share * 0.5,
                    "estimated",
                    "None.",
                    1,
                    1,
                    "moderate",
                    [n],
                )
            )
    # 7. training stability -----------------------------------------------------------
    st = r.get("stability") or {}
    counts = st.get("event_counts", {})
    if counts.get("nonfinite"):
        recs.append(
            _rec(
                "stability",
                "Non-finite values (NaN/Inf) during training",
                f"{sum(counts['nonfinite'].values())} NaN/Inf events.",
                "Overflow (fp16), too-large learning rate, log/div of zero or bad data.",
                {"first_step": st.get("first_detection", {})},
                "Lower LR, use bf16 or GradScaler, add gradient clipping, check inputs/loss for invalid values.",
                "Prevents divergence.",
                0.0,
                "estimated",
                "None.",
                1,
                1,
                "strong",
            )
        )
    if counts.get("explosion") or counts.get("large_update"):
        gn = [v for vals in st.get("grad_norms", {}).values() for v in vals if v]
        n_adaptive = sum((counts.get(k) or {}).get("adaptive", 0) for k in ("explosion", "large_update"))
        n_fixed = sum((counts.get(k) or {}).get("fixed", 0) for k in ("explosion", "large_update"))
        if n_adaptive and n_fixed:
            problem = "Gradient norms or update ratios jumped above their robust baseline and exceeded fixed thresholds."
        elif n_adaptive:
            problem = "Gradient norms or update ratios jumped above their robust baseline."
        else:
            problem = (
                "Gradient norm or update ratio exceeded a fixed threshold (the adaptive detector did not fire; "
                "fixed thresholds also fire on some normal runs)."
            )
        recs.append(
            _rec(
                "stability",
                "Gradient explosion / oversized updates",
                problem,
                "Learning rate too high, missing normalisation or unstable loss.",
                {"events": {k: counts.get(k) for k in ("explosion", "large_update", "layer_anomaly")}},
                "Apply gradient clipping (torch.nn.utils.clip_grad_norm_) and/or lower the learning rate; use LR warm-up.",
                "Stabilises training (validated in EXP-009 controlled setting).",
                0.0,
                "estimated",
                "Clipping too aggressively slows convergence.",
                1,
                1,
                "strong" if (counts.get("explosion", {}).get("adaptive", 0) >= 2) else "moderate",
                needs_verification=not gn,
            )
        )
    if counts.get("vanishing"):
        layers = sorted({e["layer"] for e in st.get("events", []) if e["kind"] == "vanishing"})[:8]
        recs.append(
            _rec(
                "stability",
                "Vanishing gradients in some layers",
                f"Gradients in {len(layers)} layer(s) are orders of magnitude below the network median.",
                "Deep stacks of saturating activations, poor initialisation, missing residual/normalisation.",
                {"layers": layers},
                "Use residual connections / normalisation / ReLU-family activations / proper (Kaiming/Xavier) initialisation.",
                "Restores learning in early layers.",
                0.0,
                "estimated",
                "Architecture change requires retraining.",
                2,
                3,
                "moderate",
                layers,
            )
        )
    if counts.get("stagnation"):
        recs.append(
            _rec(
                "stability",
                "Training appears to stagnate",
                "Loss improvement and update ratios are near zero over the window.",
                "Learning rate too small, dead units, or converged.",
                {},
                "Check LR schedule; compare with validation metrics before changing.",
                "Faster convergence (not quantified).",
                0.0,
                "estimated",
                "Possibly already converged.",
                1,
                1,
                "weak",
            )
        )
    return prioritize(recs)
