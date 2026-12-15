"""Self-contained HTML report (inline CSS + SVG, no JavaScript libraries, no
network access).  Only measured values from the result are drawn."""

from __future__ import annotations

import html
import json
import math
from collections.abc import Sequence
from typing import Any

from torchclinic.core.utils import fmt_bytes, fmt_num

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1f21;--muted:#6b6f76;--line:#d9dadc;--card:#ffffff;--bar:#3b6ea5;--bar2:#9aa9b8;
--flag:#b5462f;--ok:#2f7d4f;--warn:#a1701b;font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
@media (prefers-color-scheme:dark){:root{--bg:#16181b;--fg:#e4e6e8;--muted:#9aa0a6;--line:#33373c;--card:#1d2024;
--bar:#6d9ccf;--bar2:#56606b;--flag:#e07a5f;--ok:#6fbf8e;--warn:#d9a441}}
body{background:var(--bg);color:var(--fg);margin:0;padding:24px;max-width:1180px;margin:auto;font-size:14px;line-height:1.45}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
.muted{color:var(--muted)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px}
.kv{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px 10px}
.kv b{display:block;font-size:16px;font-variant-numeric:tabular-nums}.kv span{font-size:12px;color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600}td.n{text-align:right}
.tag{display:inline-block;padding:0 6px;border-radius:3px;font-size:11.5px;border:1px solid var(--line)}
.flag{color:var(--flag);border-color:var(--flag)}.strong{color:var(--ok)}.moderate{color:var(--fg)}
.weak,.insufficient{color:var(--warn)}
.rec{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 12px;margin:8px 0}
.rec h3{margin:0 0 4px;font-size:14px}.rec dl{display:grid;grid-template-columns:110px 1fr;gap:2px 10px;margin:6px 0 0}
.rec dt{color:var(--muted)}.rec dd{margin:0}
svg text{fill:var(--fg);font-size:11px}svg .ax{stroke:var(--line)}svg .bar{fill:var(--bar)}svg .bar2{fill:var(--bar2)}
svg .flagbar{fill:var(--flag)}svg .wh{stroke:var(--fg);stroke-width:1}svg .ln{fill:none;stroke-width:1.3}
.wrap{overflow-x:auto}code{font-size:12px}
"""

_PALETTE = ["#3b6ea5", "#c0703a", "#4e8a5a", "#8c5fa8", "#b8a03a", "#5e7d8c", "#a5466b", "#6b6b6b"]


def _e(s: Any) -> str:
    return html.escape(str(s))


def _hbar(rows: Sequence[tuple[str, float, float | None, float | None, bool]], unit: str, width: int = 760) -> str:
    """rows: (label, value, lo, hi, flagged)."""
    if not rows:
        return "<p class='muted'>No data.</p>"
    lw, h = 260, 18
    vmax = max(max(r[1], r[3] or 0) for r in rows) or 1
    pw = width - lw - 80
    out = [f"<svg viewBox='0 0 {width} {len(rows) * h + 24}' width='100%' role='img'>"]
    for i, (lab, v, lo, hi, fl) in enumerate(rows):
        y = i * h + 4
        w = pw * v / vmax
        out.append(f"<text x='{lw - 6}' y='{y + 12}' text-anchor='end'>{_e(lab[:42])}</text>")
        out.append(
            f"<rect class='{'flagbar' if fl else 'bar'}' x='{lw}' y='{y + 2}' width='{max(w, 0.5):.1f}' height='{h - 6}'/>"
        )
        if lo is not None and hi is not None:
            x1, x2 = lw + pw * lo / vmax, lw + pw * hi / vmax
            out.append(f"<line class='wh' x1='{x1:.1f}' x2='{x2:.1f}' y1='{y + h / 2}' y2='{y + h / 2}'/>")
        out.append(f"<text x='{lw + w + 4:.1f}' y='{y + 12}'>{v:.4g}{unit}</text>")
    out.append(f"<line class='ax' x1='{lw}' x2='{lw}' y1='0' y2='{len(rows) * h + 4}'/></svg>")
    return "".join(out)


def _hist(counts: list[float], edges: list[float], title: str, w: int = 270, h: int = 120) -> str:
    if not counts:
        return ""
    cmax = max(counts) or 1
    n = len(counts)
    bw = (w - 20) / n
    parts = [f"<svg viewBox='0 0 {w} {h + 30}' width='{w}' role='img'><text x='4' y='12'>{_e(title[:40])}</text>"]
    for i, c in enumerate(counts):
        bh = (h - 20) * c / cmax
        parts.append(f"<rect class='bar' x='{10 + i * bw:.1f}' y='{h - bh:.1f}' width='{bw * 0.9:.1f}' height='{bh:.1f}'/>")
    parts.append(f"<line class='ax' x1='10' x2='{w - 10}' y1='{h}' y2='{h}'/>")
    parts.append(
        f"<text x='10' y='{h + 14}'>{edges[0]:.3g}</text><text x='{w - 10}' y='{h + 14}' text-anchor='end'>{edges[-1]:.3g}</text></svg>"
    )
    return "".join(parts)


def _lines(series: dict[str, list[float | None]], title: str, logy: bool = True, w: int = 760, h: int = 220) -> str:
    def ok(x: float | None) -> bool:
        # NaN / Inf (e.g. an exploding gradient) cannot be placed on the axis; 0 is valid on a linear axis
        return x is not None and math.isfinite(x) and (not logy or x > 0)

    series = {k: v for k, v in series.items() if any(ok(x) for x in v)}
    if not series:
        return "<p class='muted'>No data.</p>"
    vals = [float(x) for v in series.values() for x in v if x is not None and ok(x)]
    f = (lambda x: math.log10(x)) if logy else (lambda x: x)
    lo, hi = f(min(vals)), f(max(vals))
    hi = hi if hi > lo else lo + 1
    n = max(len(v) for v in series.values())
    pl, pr, pt, pb = 50, 160, 18, 24
    out = [f"<svg viewBox='0 0 {w} {h}' width='100%' role='img'><text x='{pl}' y='12'>{_e(title)}</text>"]
    for k, (name, v) in enumerate(list(series.items())[:8]):
        pts = []
        for i, x in enumerate(v):
            if x is not None and ok(x):
                px = pl + (w - pl - pr) * i / max(n - 1, 1)
                py = h - pb - (h - pt - pb) * (f(x) - lo) / (hi - lo)
                pts.append(f"{px:.1f},{py:.1f}")
        col = _PALETTE[k % len(_PALETTE)]
        out.append(f"<polyline class='ln' stroke='{col}' points='{' '.join(pts)}'/>")
        out.append(f"<text x='{w - pr + 6}' y='{pt + 12 + k * 14}' fill='{col}' style='fill:{col}'>{_e(name[-26:])}</text>")
    out.append(f"<line class='ax' x1='{pl}' x2='{w - pr}' y1='{h - pb}' y2='{h - pb}'/>")
    out.append(f"<text x='4' y='{pt + 8}'>{('1e%.1f' % hi) if logy else f'{hi:.3g}'}</text>")
    out.append(f"<text x='4' y='{h - pb}'>{('1e%.1f' % lo) if logy else f'{lo:.3g}'}</text>")
    out.append(f"<text x='{(w - pr) / 2}' y='{h - 6}'>step</text></svg>")
    return "".join(out)


def render_html(result: Any) -> str:
    d = result.data
    dev = d.get("device", {})
    env = d.get("environment", {})
    s = d.get("structure") or {}
    lat = d.get("latency") or {}
    cen = d.get("census") or {}
    mem = d.get("memory") or {}
    parts = [
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>TorchClinic report</title><style>{CSS}</style></head><body>"
    ]
    parts.append(f"<h1>TorchClinic report — {_e(d.get('model_name'))}</h1>")
    parts.append(
        f"<div class='muted'>device {_e(dev.get('name'))} · {_e(dev.get('memory_model', ''))} · torch {_e(env.get('torch'))} · "
        f"CUDA {_e(env.get('torch_cuda'))} · driver {_e(env.get('driver'))} · torchclinic {_e(env.get('torchclinic'))}</div>"
    )
    kv = []
    if s:
        kv += [
            ("parameters", fmt_num(s.get("total_params"))),
            ("trainable", fmt_num(s.get("trainable_params"))),
            ("param memory", fmt_bytes(s.get("param_bytes"))),
        ]
    if cen:
        kv += [("forward FLOPs", fmt_num(cen["total"]["flops"])), ("MACs", fmt_num(cen["total"]["flops"] / 2))]
    if lat:
        kv += [
            ("latency p50", f"{lat['p50']:.3f} ms"),
            ("latency p95", f"{lat['p95']:.3f} ms"),
            ("latency p99", f"{lat['p99']:.3f} ms"),
            ("throughput", f"{d['throughput']['samples_per_s']:.1f}/s (bs {d.get('batch_size')})"),
        ]
    if d.get("latency_train"):
        kv.append(("fwd+bwd p50", f"{d['latency_train']['p50']:.3f} ms"))
    dyn = mem.get("dynamic", {})
    for k, lab in (
        ("inference_peak_allocated", "inference peak"),
        ("train_peak_allocated", "train peak (no optim)"),
        ("reserved", "reserved"),
    ):
        if (dyn.get(k) or {}).get("value") is not None:
            kv.append((lab, fmt_bytes(dyn[k]["value"])))
    parts.append(
        "<div class='grid' style='margin-top:12px'>"
        + "".join(f"<div class='kv'><b>{_e(v)}</b><span>{_e(k)}</span></div>" for k, v in kv)
        + "</div>"
    )
    parts.append(
        "<p class='muted'>All numbers are measured on this run unless marked <i>estimated</i>. "
        f"{_e(d.get('memory_model_note', ''))}</p>"
    )
    # recommendations
    recs = d.get("recommendations", [])
    parts.append(f"<h2>Recommendations ({len(recs)})</h2>")
    if not recs:
        parts.append("<p class='muted'>No issues met the reporting criteria.</p>")
    for r in recs:
        ver = "<span class='tag weak'>needs verification</span>" if r.get("needs_verification") else ""
        parts.append(
            f"<div class='rec'><h3>#{r['priority']} {_e(r['title'])}</h3>"
            f"<span class='tag'>{_e(r['category'])}</span> <span class='tag {_e(r['evidence'])}'>evidence: {_e(r['evidence'])}</span> "
            f"<span class='tag'>effect: {_e(r['effect_kind'])}</span> <span class='tag'>risk {r['risk']}/3</span> "
            f"<span class='tag'>effort {r['effort']}/3</span> {ver}"
            f"<dl><dt>Problem</dt><dd>{_e(r['problem'])}</dd><dt>Cause</dt><dd>{_e(r['cause'])}</dd>"
            f"<dt>Evidence</dt><dd><code>{_e(json.dumps(_short(r.get('evidence_detail')), default=str)[:400])}</code></dd>"
            f"<dt>Action</dt><dd>{_e(r['action'])}</dd><dt>Expected effect</dt><dd>{_e(r['expected_effect'])}</dd>"
            f"<dt>Risks</dt><dd>{_e(r['risks'])}</dd></dl></div>"
        )
    # bottlenecks
    bn = d.get("bottlenecks")
    if bn:
        parts.append(
            f"<h2>Layer execution time (exclusive, forward)</h2><p class='muted'>Bars: mean share of root forward time; "
            f"whiskers: 95% block-bootstrap CI over {bn['iterations']} iterations; red = flagged (CI lower bound ≥ {bn['tau']:.0%}).</p>"
        )
        rows = [
            (r["layer"], r["share_mean"] * 100, r["share_ci"][0] * 100, r["share_ci"][1] * 100, r["flagged"])
            for r in bn["ranking"][:20]
        ]
        parts.append(f"<div class='wrap'>{_hbar(rows, '%')}</div>")
        parts.append(
            "<h2>Bottleneck ranking</h2><div class='wrap'><table><tr><th>#</th><th>layer</th><th>share</th><th>95% CI</th>"
            "<th>excl. ms</th><th>host ms</th><th>CV</th><th>type</th><th>explained</th><th>AI (FLOP/B)</th><th>evidence</th></tr>"
        )
        for r in bn["ranking"][:25]:
            ai = r.get("arith_intensity")
            tagopen = "<span class='tag flag'>" if r["flagged"] else "<span class='tag'>"
            expl = "" if r.get("explained") is None else f"{r['explained'] * 100:.0f}%"
            parts.append(
                f"<tr><td>{r['rank']}</td><td>{_e(r['layer'])}</td><td class='n'>{r['share_mean'] * 100:.1f}%</td>"
                f"<td class='n'>{r['share_ci'][0] * 100:.1f}–{r['share_ci'][1] * 100:.1f}%</td><td class='n'>{r['exclusive_ms']:.4f}</td>"
                f"<td class='n'>{(r.get('host_exclusive_ms') or 0):.4f}</td><td class='n'>{r['cv']:.2f}</td>"
                f"<td>{tagopen}{_e(r['type'])}</span></td><td class='n'>{expl}</td>"
                f"<td class='n'>{'' if ai is None else f'{ai:.2f}'}</td><td class='{_e(r['evidence'])}'>{_e(r['evidence'])}</td></tr>"
            )
        parts.append("</table></div>")
        pk = d.get("device_peaks") or {}
        parts.append(
            f"<p class='muted'>Roofline reference ({_e(pk.get('kind'))}): {fmt_num(pk.get('flops'))}FLOP/s, "
            f"{fmt_bytes(pk.get('bandwidth'))}/s copy bandwidth.</p>"
        )
    # memory per layer
    if cen:
        ex = cen.get("exclusive", {})
        rows = sorted(
            ((n, v.get("saved_bytes", 0) / 2**20, None, None, False) for n, v in ex.items() if v.get("saved_bytes")),
            key=lambda r: -r[1],
        )[:20]
        parts.append(
            "<h2>Saved activation memory per layer (autograd, MiB)</h2>" + f"<div class='wrap'>{_hbar(rows, ' MiB')}</div>"
        )
        if cen.get("unsupported_ops"):
            parts.append(
                "<p class='muted'>Ops without FLOP formula (FLOPs not counted): "
                + _e(", ".join(f"{k}×{v}" for k, v in cen["unsupported_ops"].items()))
                + "</p>"
            )
        parts.append(f"<p class='muted'>{_e(cen.get('flop_convention'))}</p>")
    # trials
    tr = d.get("trials")
    if tr:
        parts.append(
            "<h2>What-if trials (on a model copy)</h2><table><tr><th>trial</th><th>p50 ms</th><th>speed-up / gain</th><th>output rel. err</th></tr>"
        )
        for k, v in tr.items():
            if "error" in v:
                parts.append(f"<tr><td>{_e(k)}</td><td colspan=3 class='muted'>failed: {_e(v['error'])}</td></tr>")
                continue
            g = v.get("speedup", v.get("throughput_gain"))
            err = v.get("output_rel_err")
            parts.append(
                f"<tr><td>{_e(k)}</td><td class='n'>{v.get('p50_ms', 0):.4f}</td><td class='n'>{'' if g is None else f'{g:.2f}x'}</td>"
                f"<td class='n'>{'' if err is None else f'{err:.2e}'}</td></tr>"
            )
        parts.append("</table>")
    # activations
    act = d.get("activations")
    if act and act.get("layers"):
        parts.append(
            "<h2>Activation utilisation</h2><table><tr><th>layer</th><th>family</th><th>units</th><th>samples</th>"
            "<th>sparsity</th><th>dead</th><th>constant</th><th>redundant</th><th>removable</th><th>fold stability</th><th>evidence ok</th></tr>"
        )
        for n, a in act["layers"].items():
            if not a.get("units"):
                continue
            fs = a.get("fold_stability")
            parts.append(
                f"<tr><td>{_e(n)}</td><td>{_e(a['family'])}</td><td class='n'>{a['units']}</td><td class='n'>{a['samples']}</td>"
                f"<td class='n'>{a['sparsity'] * 100:.1f}%</td><td class='n'>{len(a['dead_units'])}</td>"
                f"<td class='n'>{len(a['constant_units'])}</td><td class='n'>{len(a['redundant_units'])}</td>"
                f"<td class='n'>{a['removable_fraction'] * 100:.1f}%</td><td class='n'>{'' if fs is None else f'{fs:.2f}'}</td>"
                f"<td>{'yes' if a['evidence_sufficient'] else 'no'}</td></tr>"
            )
        parts.append("</table><div style='display:flex;flex-wrap:wrap;gap:6px'>")
        for n, a in list(act["layers"].items())[:12]:
            h = a.get("hist") or {}
            parts.append(_hist(h.get("counts", []), h.get("edges", [0, 1]), n))
        parts.append(
            "</div><p class='muted'>Dead = never active over all observations and rule-of-three upper bound "
            f"below {act['criteria']['dead_rate_bound']}; a single batch never yields a dead verdict.</p>"
        )
    # stability
    st = d.get("stability")
    if st:
        parts.append(f"<h2>Training stability ({st['steps']} steps)</h2>")
        parts.append(_lines({k: v for k, v in list(st["grad_norms"].items())[:8]}, "per-layer gradient L2 norm (log10)"))
        if st.get("losses"):
            parts.append(_lines({"loss": st["losses"]}, "loss", logy=False))
        parts.append(
            f"<p>event counts: <code>{_e(json.dumps(st['event_counts']))}</code> first detection: "
            f"<code>{_e(json.dumps(st['first_detection']))}</code></p>"
        )
    # structure
    if s:
        parts.append("<h2>Structure</h2>")
        if s.get("repeated_blocks"):
            parts.append(
                "<p>Repeated blocks: " + _e("; ".join(f"{r['type']}×{r['count']}" for r in s["repeated_blocks"][:8])) + "</p>"
            )
        if s.get("shared_parameters"):
            parts.append("<p>Shared parameters: " + _e(json.dumps(s["shared_parameters"])[:400]) + "</p>")
        rows = result.layer_table()
        parts.append(
            "<div class='wrap'><table><tr><th>layer</th><th>type</th><th>params</th><th>output</th><th>FLOPs</th>"
            "<th>excl ms</th><th>bwd ms</th></tr>"
        )
        for r in rows[:200]:
            parts.append(
                f"<tr><td>{_e(r['layer'])}</td><td>{_e(r['type'])}</td><td class='n'>{fmt_num(r['params_own'])}</td>"
                f"<td>{_e(str(r['output_shape'])[:60])}</td><td class='n'>{fmt_num(r['flops'])}</td>"
                f"<td class='n'>{_f4(r['fwd_exclusive_ms_mean'])}</td><td class='n'>{_f4(r['bwd_ms_mean'])}</td></tr>"
            )
        parts.append("</table></div>")
    parts.append(
        "<h2>Method notes and limitations</h2><ul>"
        "<li>Layer times use CUDA events recorded in module hooks with one synchronisation per iteration; exclusive = inclusive − direct children.</li>"
        "<li>Backward layer times (if shown) are approximate: autograd-node hooks bracket each leaf module; parallel branches may interleave.</li>"
        "<li>Memory-traffic and roofline typing are estimates (no cache model, no fusion).</li>"
        "<li>Evidence levels are statistical-stability categories, not calibrated probabilities.</li>"
        "<li>Pruning savings are estimates assuming cost ∝ channels; verify on a copy.</li></ul>"
    )
    if d.get("errors"):
        parts.append(
            "<h2>Stage errors</h2><ul>" + "".join(f"<li>{_e(e['stage'])}: {_e(e['error'])}</li>" for e in d["errors"]) + "</ul>"
        )
    parts.append(f"<p class='muted'>analysis time {d.get('analysis_seconds', 0):.1f} s</p></body></html>")
    return "".join(parts)


def _f4(v: Any) -> str:
    return "" if v is None else f"{v:.4f}"


def _short(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _short(v) for k, v in list(o.items())[:10]}
    if isinstance(o, list):
        return [_short(v) for v in o[:6]]
    if isinstance(o, float):
        return float(f"{o:.4g}")
    return o
