"""Offline report overview. Never interpolate runtime data into scripts."""

from html import escape
from typing import Any

import numpy as np

from torchclinic.core.utils import fmt_bytes, fmt_num

STYLE = """
:root{color-scheme:light;--bg:#fff;--fg:#15171c;--muted:#596270;--line:#dfe4eb;--card:#f4f6fa;--bar:#0866d9;--bar2:#a8caf7;--flag:#074eae;--ok:#146339;--warn:#865009;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
:root[data-mode=dark]{color-scheme:dark;--bg:#101114;--fg:#f5f6f9;--muted:#b3bbca;--line:#313743;--card:#1a1d23;--bar:#66abff;--bar2:#365a87;--flag:#97c7ff;--ok:#84dbac;--warn:#f4bf80}
body{max-width:1100px;padding:0 5vw 70px;font-size:14px;line-height:1.55;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
nav,header,.row,.pair,.scale{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
nav{padding:18px 0;border-bottom:1px solid var(--line)}
nav strong{font-size:18px;letter-spacing:-.6px;display:flex;align-items:center;gap:9px;margin-right:auto}
nav a,a{color:var(--bar);text-decoration:none;font-weight:550}a:hover{text-decoration:underline}
button,input,select{font:inherit;background:var(--bg);color:var(--fg);border-radius:7px;padding:7px 12px;border:1px solid var(--line);max-width:100%;box-sizing:border-box}
button,select,summary{cursor:pointer}button:hover,summary:hover{color:var(--bar)}
:focus-visible{outline:3px solid var(--bar);outline-offset:3px}
header{margin:38px 0 28px}h1{font-size:clamp(32px,4vw,48px);letter-spacing:-.05em;line-height:1.14;margin:6px 0}
h2{font-size:21px;letter-spacing:-.035em;margin:34px 0 12px;padding:0;border:none}h3{letter-spacing:-.02em}
small{color:var(--bar);font-size:11px;font-weight:700;letter-spacing:.13em;text-transform:uppercase}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));padding:22px 0;border-block:1px solid var(--line);gap:20px}
.grid b{font-size:clamp(20px,2.6vw,32px);line-height:1.25;letter-spacing:-.04em;display:block;font-weight:600}
.grid span,.scale,.sub{font-size:13px;color:var(--muted)}.grid em{font-style:normal;font-size:.55em;color:var(--muted)}
.pair{align-items:flex-start;gap:6%;border-bottom:1px solid var(--line);padding-bottom:28px}
.pair section{width:47%;min-width:0}.pair h2{margin:26px 0 2px}
.chart{height:134px;display:flex;align-items:end;gap:4px;margin:18px 0 6px;border-bottom:1px solid var(--line);background:var(--bg)}
.bin{flex:1;position:relative;background:var(--bar);border-radius:3px 3px 0 0;min-height:0}
.bin:hover,.bin:focus{background:var(--flag)}.bin span{position:absolute;bottom:100%;width:100%;text-align:center;font-size:11px}
.track{display:block;height:6px;background:var(--card);border-radius:2px;margin:5px 0 0;overflow:hidden}
.track i{display:block;background:var(--bar);height:100%}.mem{margin:14px 0;font-size:13px}
#ranking{margin:26px 0 10px}#ranking h2{margin:0}.row label{font-size:13px}
th,td{padding:10px 8px;white-space:nowrap;font-size:13px}td:first-child,th:first-child{padding-left:0}
th{background:var(--bg);font-weight:550}tr:hover td{background:var(--card)}
.wrap{max-width:100%;overflow:auto}#modules{max-height:480px}#modules th{position:sticky;top:0}
#modules td:nth-child(3){min-width:105px}#modules td:nth-child(2){font-family:ui-monospace,monospace}
.tag{font-size:12px}.rec{border:0;background:none;padding:14px 0;border-top:1px solid var(--line);border-radius:0}
.rec summary{font-weight:600;font-size:16px;margin-bottom:8px}.rec dl{grid-template-columns:125px minmax(0,1fr);gap:8px}
code{white-space:pre-wrap}svg{max-width:100%}li{margin:6px 0}section,div{scroll-margin-top:16px}
@media(max-width:740px){.pair section{width:100%}.grid{grid-template-columns:1fr 1fr}.rec dl{display:block}.rec dt{margin-top:12px}
nav{gap:10px}nav strong{width:100%}nav a{font-size:13px}header{margin:24px 0}.wrap svg{min-width:620px}input{width:150px}button,select,input{min-height:44px}}
@media print{button,select,input,nav a{display:none}#modules,.wrap{max-height:none;overflow:visible}table{zoom:.7}}
"""
SCRIPT = """
const theme = document.querySelector('#theme');
const media = matchMedia('(prefers-color-scheme: dark)');
function updateTheme() {
  document.documentElement.dataset.mode = theme.value === 'auto' ? (media.matches ? 'dark':'light') : theme.value;
}
theme.onchange = updateTheme;
media.addEventListener('change',updateTheme);
updateTheme();
const query = document.querySelector('#filter');
if (query) {
  const rows = Array.from(document.querySelectorAll('#modules tr')).slice(1);
  function filter() {
    let count=0;
    for(const row of rows){
      row.hidden = !row.cells[1].textContent.toLowerCase().includes(query.value.trim().toLowerCase()) ||
        (document.querySelector('#alerts').checked && !row.querySelector('.flag'));
      if(!row.hidden) count++;
    }
    document.querySelector('#count').textContent = count+' of '+rows.length+' modules';
  }
  query.oninput = filter;
  document.querySelector('#alerts').onchange = filter;
  filter();
}
document.querySelectorAll('.bin').forEach(bin=>{
  for (const event of ['focus','mouseenter']) bin.addEventListener(event,()=>{
    document.querySelector('#readout').textContent=bin.title;
  });
});
"""
NAV = """<nav><strong><svg width="30" height="26" viewBox="0 0 30 26" aria-hidden="true"><path d="M1 14H7L11 4L17 22L22 10L24 14H29" stroke="var(--bar)" stroke-width="2.8" stroke-linejoin="round" fill="none"/></svg>TorchClinic</strong>
<a href="#ranking">Modules</a><a href="#actions">Actions</a><a href="#method">Method</a>
<select aria-label="Color scheme" id="theme"><option value="auto">System</option><option value="light">Light</option><option value="dark">Dark</option></select></nav>"""


def distribution(times: list[float]) -> str:
    counts, edges = np.histogram(times, bins=min(16, max(1, len(times) // 2)))
    bars = []
    for i, n in enumerate(counts):
        title = f"{edges[i]:.5g} – {edges[i + 1]:.5g} ms · {n} passes"
        bars.append(
            f'<div class="bin" role="img" tabindex="0" aria-label="{title}" title="{title}" style="height:{92 * n / max(counts):.2f}%"><span>{n or ""}</span></div>'
        )
    return (
        "<section><h2>Latency distribution</h2><div class='sub' id='readout'>Unhooked forward passes · count per bin</div><div class='chart'>"
        + "".join(bars)
        + f"</div><div class='scale'><span>{edges[0]:.5g} ms</span><span>{edges[-1]:.5g} ms</span></div></section>"
    )


def memory_panel(data: dict[str, Any]) -> str:
    mem = data.get("memory", {})
    dyn = mem.get("dynamic", {})
    values = {
        label: source.get(key, {}).get("value")
        for label, source, key in [
            ("Parameters", mem.get("static", {}), "parameters"),
            ("Buffers", mem.get("static", {}), "buffers"),
            ("Output", dyn, "output_bytes"),
            ("CUDA inference peak", dyn, "inference_peak_allocated"),
        ]
    }
    high = max([v for v in values.values() if v] + [1])
    out = (
        "<section><h2>Memory</h2><div class='sub'>Process RSS · "
        + fmt_bytes(dyn.get("process_rss", {}).get("value"))
        + " · separate from tensor sizes</div>"
    )
    for label, value in values.items():
        out += f"<div class='mem'><div class='row'><span>{label}</span><b>{fmt_bytes(value)}</b></div>"
        if value is not None:
            out += f"<span class='track'><i style='width:{100 * value / high:.3f}%'></i></span>"
        out += "</div>"
    return out + "</section>"


def overview(data: dict[str, Any]) -> str:
    env = data.get("environment", {})
    dev = data.get("device", {})
    lat = data.get("latency", {})
    s = data.get("structure", {})
    name = escape(str(data.get("model_name", "Model")))
    label = "Inference" if data.get("inference_only") else "Model analysis"
    if data.get("adaptive"):
        label += f" · Adaptive mode · {int(data['adaptive']['module_passes'])} module passes"
    if data.get("fast"):
        label += " · Fast mode"
    out = NAV + f"<header><div><small>{label} / {escape(str(dev.get('type', '')).upper())}</small><h1>{name}</h1>"
    if lat:
        out += f"<div class='muted'>Batch {data.get('batch_size')} · {lat['n']} latency passes · {data['warmup']} warm-ups</div>"
    out += f"</div><div class='muted'>PyTorch {escape(str(env.get('torch', '—')))} · {escape(str(dev.get('name', '—')))}</div></header>"
    if lat:
        stats = [
            ("Median latency", f"{lat['p50']:.4g}", "ms"),
            ("P95 latency", f"{lat['p95']:.4g}", "ms"),
            ("Throughput", fmt_num(data.get("throughput", {}).get("samples_per_s")), "samples/s"),
            ("Parameters", fmt_num(s.get("total_params")), ""),
        ]
        out += (
            "<div class='grid'>" + "".join(f"<div><span>{k}</span><b>{v} <em>{u}</em></b></div>" for k, v, u in stats) + "</div>"
        )
        out += "<div class='pair'>" + distribution(lat["times_ms"]) + memory_panel(data) + "</div>"
    if lat:
        out += "<details><summary>Measurement details</summary><ul>"
        out += f"<li>P99 {lat['p99']:.4g} ms · CV {lat['cv']:.3f} · throughput assumes a leading batch dimension.</li>"
        if s:
            out += f"<li>Trainable parameters · {fmt_num(s.get('trainable_params'))}</li>"
        if data.get("census"):
            total = data["census"]["total"]
            out += (
                f"<li>Forward FLOPs · {fmt_num(total['flops'])} · MACs · {fmt_num(total['flops'] / 2)} (operator estimates)</li>"
            )
        if data.get("latency_train"):
            out += f"<li>Forward + backward p50 · {data['latency_train']['p50']:.4g} ms</li>"
        out += "</ul></details>"
    return out
