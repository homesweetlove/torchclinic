"""Analysis result container and exporters."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from torchclinic.core.utils import fmt_bytes, fmt_num


def _csv_cell(value: Any) -> Any:
    """Keep user-controlled labels literal in spreadsheet applications."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _console(text: str) -> None:
    """Keep Unicode in exports and cope with redirected legacy Windows streams."""
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        readable = text.replace("≥", ">=").replace("≤", "<=").replace("—", "-")
        print(readable.encode(encoding, errors="backslashreplace").decode(encoding))


def to_jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not math.isfinite(f) else f
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, bool) or o is None:
        return o
    if isinstance(o, str):
        return str(o)  # plain str: subclasses such as torch.TorchVersion break yaml.safe_dump
    if isinstance(o, int):
        return int(o)
    return str(o)


class AnalysisResult:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    def __getitem__(self, k: str) -> Any:
        return self.data[k]

    def get(self, k: str, default: Any = None) -> Any:
        return self.data.get(k, default)

    # ------------------------------------------------------------------ tables
    def layer_table(self) -> list[dict[str, Any]]:
        d = self.data
        timing = d.get("timing") or {}
        st = (d.get("structure") or {}).get("layers", {})
        cen = (d.get("census") or {}).get("exclusive", {})
        act = (d.get("activations") or {}).get("layers", {})
        bn = {r["layer"]: r for r in (d.get("bottlenecks") or {}).get("ranking", [])}
        names = list(dict.fromkeys([*st, *timing]))
        rows = []
        for n in names:
            t = timing.get(n, {})
            c = cen.get(n, {})
            a = act.get(n, {})
            b = bn.get(n, {})
            rows.append(
                {
                    "layer": n,
                    "type": st.get(n, {}).get("type"),
                    "depth": st.get(n, {}).get("depth"),
                    "params_own": st.get(n, {}).get("params_own"),
                    "calls": st.get(n, {}).get("calls"),
                    "active_iterations": t.get("active_iterations"),
                    "min_calls_per_iter": t.get("min_calls_per_iter"),
                    "max_calls_per_iter": t.get("calls_per_iter"),
                    "output_shape": json.dumps(st.get(n, {}).get("output_shape")),
                    "fwd_exclusive_ms_mean": t.get("exclusive_ms", {}).get("mean"),
                    "fwd_exclusive_ms_p95": t.get("exclusive_ms", {}).get("p95"),
                    "fwd_inclusive_ms_mean": t.get("inclusive_ms", {}).get("mean"),
                    "fwd_cv": t.get("exclusive_ms", {}).get("cv"),
                    "host_exclusive_ms_mean": t.get("host_exclusive_ms", {}).get("mean"),
                    "bwd_ms_mean": t.get("backward_ms", {}).get("mean"),
                    "time_share": t.get("share_mean"),
                    "flops": c.get("flops"),
                    "macs": (c.get("flops") or 0) / 2 if c else None,
                    "flops_pointwise": c.get("flops_pointwise"),
                    "bytes_read": c.get("bytes_read"),
                    "bytes_written": c.get("bytes_written"),
                    "saved_activation_bytes": None if d.get("inference_only") else c.get("saved_bytes"),
                    "copy_bytes": c.get("copy_bytes"),
                    "xfer_bytes": c.get("xfer_bytes"),
                    "ops": c.get("ops"),
                    "bottleneck_rank": b.get("rank"),
                    "bottleneck_flagged": b.get("flagged"),
                    "bottleneck_type": b.get("type"),
                    "evidence": b.get("evidence"),
                    "act_family": a.get("family"),
                    "act_units": a.get("units"),
                    "act_sparsity": a.get("sparsity"),
                    "act_removable_fraction": a.get("removable_fraction") if a.get("evidence_sufficient") else None,
                }
            )
        return rows

    # ------------------------------------------------------------------ text
    def summary(self, print_out: bool = True, top: int = 10) -> str:
        d = self.data
        L: list[str] = []
        L.append(f"TorchClinic report — {d.get('model_name')}")
        if d.get("errors"):
            L.append("Partial report. Failed stages: " + ", ".join(e["stage"] for e in d["errors"]))
        if d.get("adaptive"):
            L.append(
                f"Adaptive mode · 10 latency passes · {d['adaptive']['module_passes']} module passes · exploratory intervals"
            )
        if d.get("fast"):
            L.append("Fast mode · confirm rankings and tail latency with a standard run")
        dev = d.get("device", {})
        L.append(f"device: {dev.get('name')} ({dev.get('type')}, {dev.get('memory_model', '')})")
        s = d.get("structure")
        if s:
            L.append(
                f"parameters: {fmt_num(s['total_params'])} total, {fmt_num(s['trainable_params'])} trainable, "
                f"{fmt_bytes(s['param_bytes'])}; shared params: {len(s['shared_parameters'])}"
            )
        cen = d.get("census")
        if cen:
            tot = cen["total"]
            L.append(
                f"forward FLOPs: {fmt_num(tot['flops'])} (MACs {fmt_num(tot['flops'] / 2)}) "
                f"+ pointwise {fmt_num(tot['flops_pointwise'])}; traffic est. "
                f"{fmt_bytes(tot['bytes_read'] + tot['bytes_written'])}; saved activations {fmt_bytes(None if d.get('inference_only') else tot['saved_bytes'])}"
            )
            if cen.get("unsupported_ops"):
                L.append(f"ops without FLOP formula: {', '.join(list(cen['unsupported_ops'])[:8])}")
        lat = d.get("latency")
        if lat:
            L.append(
                f"latency (batch {d.get('batch_size')}): p50 {lat['p50']:.3f} ms  p95 {lat['p95']:.3f}  "
                f"p99 {lat['p99']:.3f}  (n={lat['n']}, cv {lat['cv']:.3f}); "
                f"throughput {d['throughput']['samples_per_s']:.1f} samples/s"
            )
        lt = d.get("latency_train")
        if lt:
            L.append(f"forward+backward: p50 {lt['p50']:.3f} ms")
        ho = d.get("hook_overhead")
        if ho and ho.get("overhead_ratio") is not None:
            L.append(f"layer-timing hook overhead: {ho['overhead_ratio'] * 100:+.1f}% on root forward")
            ci = ho.get("overhead_ratio_ci95")
            if ci:
                if ci[1] - ci[0] >= 0.5:
                    L.append("  Wide interval. Repeat under stable load.")
                L.append(f"  within-run 95% CI [{ci[0]:+.1%}, {ci[1]:+.1%}] (excludes between-run drift)")
            else:
                L.append("  within-run 95% CI unavailable (needs 10 valid passes per stage and 100 resamples)")
        mem = d.get("memory") or {}
        dyn = mem.get("dynamic", {})
        if dyn:

            def v(k: str) -> str:
                return fmt_bytes((dyn.get(k) or {}).get("value"))

            L.append(
                f"memory: params {fmt_bytes(mem['static']['parameters']['value'])}, inference peak {v('inference_peak_allocated')}, "
                f"train peak {v('train_peak_allocated')}, reserved {v('reserved')}"
            )
            L.append(f"  process RSS {v('process_rss')}; output {v('output_bytes')}. {d.get('memory_model_note')}")
        bn = d.get("bottlenecks")
        if bn:
            candidates = bn.get("rank_candidates", [])
            if len(candidates) > 1:
                L.append(f"Uncertain leader · {len(candidates)} candidates (showing up to 5): " + ", ".join(candidates[:5]))
            L.append(f"top layers by exclusive time (minimum CI-low share {bn.get('alert_threshold', bn['tau']):.1%}):")
            for r in bn["ranking"][:top]:
                L.append(
                    f"  {r['rank']:>2}. {r['layer'][:40]:40s} {r['share_mean'] * 100:5.1f}% "
                    f"[{r['share_ci'][0] * 100:4.1f},{r['share_ci'][1] * 100:4.1f}] {r['exclusive_ms']:.4f} ms "
                    f"hypothesis={r['type']:<9s} {'FLAG' if r['flagged'] else '    '} evidence={r['evidence']}"
                )
        act = d.get("activations")
        if act:
            eligible = [a for a in act["layers"].values() if a.get("evidence_sufficient")]
            candidates = str(sum(len(a.get("removable_units", [])) for a in eligible)) if eligible else "N/A"
            L.append(
                f"activation units analysed: {act['total_units']}, removable candidates: {candidates} "
                f"({len(eligible)}/{len(act['layers'])} layers with sufficient evidence)"
            )
        st = d.get("stability")
        if st:
            L.append(f"training steps monitored: {st['steps']}; events: {st['event_counts']}")
        recs = d.get("recommendations", [])
        L.append(f"recommendations: {len(recs)} (see .recommendations())")
        for e in d.get("errors", []):
            L.append(f"  [stage error] {e['stage']}: {e['error']}")
        text = "\n".join(L)
        if print_out:
            _console(text)
        return text

    def recommendations(self, print_out: bool = True) -> list[dict[str, Any]]:
        recs = self.data.get("recommendations", [])
        if print_out:
            for r in recs:
                effect = r["expected_effect"] if r["effect_kind"] == "measured" else "Unverified. Benchmark on a copy."
                ver = " [needs verification]" if r["needs_verification"] else ""
                _console(
                    f"#{r['priority']} [{r['category']}] {r['title']}  (evidence={r['evidence']}, "
                    f"effect={r['effect_kind']}, risk={r['risk']}, effort={r['effort']}){ver}"
                )
                _console(
                    f"    problem: {r['problem']}\n    possible cause: {r['cause']}\n    action:  {r['action']}\n"
                    f"    effect:  {effect}\n    risks:   {r['risks']}"
                )
        return recs

    # ------------------------------------------------------------------ export
    def show(self) -> None:
        """Print measurements, caveats and next steps."""
        self.summary()
        for note in self.data.get("notes", []):
            _console(f"Note: {note}")
        self.recommendations()

    def save(self, path: str | Path) -> Path:
        """Write HTML, JSON or CSV according to the file extension."""
        return self.export(path)

    def to_dict(self) -> dict[str, Any]:
        data = to_jsonable({k: v for k, v in self.data.items() if k not in ("_single_iter", "_share_matrix")})
        # Only redact the exported copy. Preserve raw observations for research callers.
        layers = (data.get("activations") or {}).get("layers", {})
        for layer in layers.values():
            if not layer.get("evidence_sufficient"):
                layer["removable_fraction"] = None
                layer["removable_units"] = None
        for group in (data.get("efficiency") or {}).get("groups", []):
            if group.get("evidence", "insufficient") == "insufficient":
                group["removable_fraction"] = None
        return data

    def export(self, path: str | Path) -> Path:
        p = Path(path)
        suf = p.suffix.lower()
        if suf not in (".json", ".csv", ".html", ".htm"):
            raise ValueError(f"unsupported export format {suf!r}; use .json, .csv or .html")
        p.parent.mkdir(parents=True, exist_ok=True)
        # An interrupted export must leave an existing, valid report intact.
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=p.parent, encoding="utf-8", newline="", delete=False) as stream:
                temporary = Path(stream.name)
                if suf == ".json":
                    json.dump(self.to_dict(), stream, indent=1, allow_nan=False)
                elif suf == ".csv":
                    rows = self.layer_table()
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["layer"])
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({k: _csv_cell(v) for k, v in row.items()})
                else:
                    from torchclinic.visualization.html import render_html

                    stream.write(render_html(self))
            os.replace(temporary, p)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return p

    def export_all(self, directory: str | Path, stem: str = "report") -> dict[str, Path]:
        if not stem or stem in (".", "..") or any(ch in stem for ch in ("/", "\\", ":")):
            raise ValueError("stem must be a plain file name. Use directory for the output path.")
        d = Path(directory)
        return {ext: self.export(d / f"{stem}.{ext}") for ext in ("json", "csv", "html")}
