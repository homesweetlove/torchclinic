<p align="center">
  <a href="./README.md">English</a> |
  <a href="./README.ko.md">한국어</a> |
  <a href="./README.ja.md">日本語</a> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <a href="./README.es.md">Español</a> |
  <strong>Deutsch</strong> |
  <a href="./README.fr.md">Français</a>
</p>

# TorchClinic

[Den ResNet-18-CPU-Bericht öffnen](https://homesweetlove.github.io/torchclinic.html) · [Beispielquellcode](examples/quickstart.py)

TorchClinic führt messbasierte Diagnosen an PyTorch-Modellen durch.

Es zeigt, **wohin** Zeit und Speicher gehen, **warum**, wie sicher die Aussage ist und
**was als Nächstes zu versuchen ist**. Jeder Befund nennt seine Evidenzstufe, und alles,
was nicht durch ausreichend Evidenz gestützt ist, wird als *needs verification* gekennzeichnet.

> **[v0.1.0 · Erste öffentliche Veröffentlichung](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)**. Zuvor als *ModelDoctor* entwickelt. Drei
> Experimentrunden (EXP-000 bis EXP-017) liefen auf einer NVIDIA GB10
> (Unified Memory); Runde 2 und 3 wurden mit eingefrorenem Code vorregistriert. Alle
> Ergebnisse, einschließlich der Hypothesen, die **nicht** gestützt wurden, stehen in
> [docs/technical_report.md](docs/technical_report.md). Kurz gesagt:
>
> * Auf acht realen Architekturen (ResNet-50, ConvNeXt-T, MobileNetV3, EfficientNet,
>   Swin-T, ViT-B/16, Transformer, UNet) fand der Engpassdetektor 90 % der
>   injizierten Probleme, die ≥ 10 % der Laufzeit kosteten, markierte keines der 197 harmlosen
>   und typisierte jedes erkannte korrekt. Rankings nach FLOPs oder Parametern
>   fanden keines davon.
> * Der Engpasstyp (compute / memory / copy / transfer / overhead) war bei
>   99 % der synthetischen Engpässe korrekt, deren Regime physikalisch eindeutig ist.
> * Empfehlungen, die durch die eigenen gemessenen Versuche des Werkzeugs gestützt waren, waren in
>   148/150 Fällen wirksam. Reine Regelhinweise sind für Activation Checkpointing und
>   Datenbewegung zuverlässig, aber die Gradient-Clipping-Regel feuert viel zu oft.
> * Bekannte Schwächen: eine feste 10-%-Schwelle markiert Blöcke in kleinen Netzen zu oft;
>   Hooks deaktivieren den fusionierten Transformer-Pfad von PyTorch, sodass dieser Pfad nicht profiliert wird;
>   Aktivierungs-Hooks kosten 1.9–6.4x. Ergebnisse auf anderer Hardware sind nicht validiert.

![In EXP-011 verglichene Engpasserkennungsmethoden](results/figures/exp011_mmbd_vs_baselines.png)

[Protokoll und Einschränkungen](docs/technical_report.md) · [Alle Abbildungen](results/figures/)

## Was gemessen wird

| Bereich | Was Sie erhalten |
|---|---|
| Struktur | Parameter (eigene/gesamt, trainierbar, geteilt), FLOPs und MACs pro Modul (Operatorzählung, `2 FLOPs = 1 MAC`), Ausführungsreihenfolge, Datenflusskanten, wiederholte Blöcke, nicht unterstützte Operationen ausdrücklich aufgelistet |
| Zeit | Forward- (und optional Backward-)Zeit pro Modul, **exclusive gegenüber inclusive**, P50/P95/P99/CV über viele Iterationen. Verwendet CUDA-Ereignisse mit einer Synchronisation pro Iteration und erfasst auch die Host- (Dispatch-)Zeit |
| Speicher | Parameter, Gradienten, Optimiererzustand, gespeicherte Aktivierungen, Inferenz- und Trainingspeaks, Wachstum über Iterationen, Skalierung mit der Batchgröße. Unified-Memory-Geräte (z. B. GB10) werden erkannt und gekennzeichnet. Jeder Wert ist als *measured*, *estimated* oder *unavailable* markiert |
| Auslastung | Tote, konstante und redundante Neuronen/Kanäle, statistisch über viele Batches entschieden. Verwendet die Dreierregel auf einer um den Designeffekt korrigierten effektiven Stichprobengröße und gibt *insufficient evidence* zurück, wenn die Daten zu wenige oder korreliert sind |
| Trainingsstabilität | Explodierende/verschwindende Gradienten, NaN/Inf, abnorme Update-Verhältnisse, Loss-Spitzen, Stagnation. Feste Schwellen **und** eine adaptive robuste Baseline |
| Diagnose | Engpassort mit Bootstrap-Konfidenzintervallen und Engpasstyp (compute / memory / copy / transfer / overhead) gegenüber *gemessenen* Gerätepeaks |
| Empfehlungen | Problem, Ursache, Evidenz, Maßnahme, erwartete Wirkung, Risiko, Evidenzstufe und Verifikationskennzeichen. Geordnet nach Pareto-Front, ohne gewichtete Punktzahl. What-if-Versuche (AMP, channels_last, batch×2) laufen auf einer tiefen Kopie |
| Berichte | JSON, CSV und eine einzelne in sich geschlossene HTML-Datei (inline SVG, kein Netzwerkzugriff) |

Die vier Analysealgorithmen sind dokumentiert in
[docs/algorithms.md](docs/algorithms.md):

* Multi-Metric Bottleneck Detection (MMBD)
* Compute Efficiency Analysis (CEA)
* Diagnostic Confidence Estimation (DCE)
* Optimization Priority Ranking (OPR)

## Installation

```bash
git clone https://github.com/homesweetlove/torchclinic.git && cd torchclinic   # clone first
python -m pip install -e ".[examples]"  # includes torchvision for the ResNet-18 example and CLI
pip install -e ".[monitor]"      # + psutil / NVML resource sampling
pip install -e ".[dev]"          # + tests, lint, build
```

Voraussetzungen: Python ≥ 3.10 und PyTorch ≥ 2.2. CUDA ist optional; auf der CPU
werden Host-Timer verwendet.

Für Modelle, die torchvision nicht verwenden, ist die Minimalinstallation `python -m pip install -e .`.

### CUDA auf einem GPU-Host prüfen

Mit installierten Entwicklungsabhängigkeiten und CUDA-fähigem PyTorch führen Sie Folgendes vom Repository-Stamm aus. Dies prüft die End-to-End-Diagnose, LSTM-Backward-Stufen und Gerätetransfers. Der Befehl meldet einen Fehler, wenn CUDA nicht verfügbar ist.

```sh
python -m pytest -q -m cuda --require-cuda
```

## Schnellstart

Führen Sie das CPU-Beispiel aus und öffnen Sie `reports/resnet18/report.html` in einem Browser. Das Artefakt `resnet18-cpu-example` in [CI](https://github.com/homesweetlove/torchclinic/actions/workflows/ci.yml) enthält dieselben Berichtsformate. Dieses Beispiel verwendet zufällige Gewichte und Eingaben. Die Zeiten hängen vom Host ab.

```bash
python examples/quickstart.py --device cpu --out reports/resnet18
```

### Python-API

```python
import torch, torchvision
from torchclinic import Doctor, AnalysisConfig

model = torchvision.models.resnet18()
x = torch.randn(8, 3, 224, 224)

doctor = Doctor(model, AnalysisConfig(mode="standard", iterations=50))
result = doctor.analyze(x, extra_batches=[torch.randn(8, 3, 224, 224) for _ in range(8)])

result.summary()            # console summary
result.recommendations()    # prioritised, evidence-annotated
result.export_all("report") # report.json / report.csv / report.html
```

`analyze` belässt das Modell genau so, wie es vorgefunden wurde: Gewichte, Train/Eval-Modus,
`requires_grad`, `.grad` und Hooks werden alle wiederhergestellt. Jede Analysestufe ist
isoliert, sodass ein Fehlschlag in `result["errors"]` erfasst wird und der
übrige Bericht trotzdem erzeugt wird.

Trainingsüberwachung:

```python
with doctor.monitor_training(loss):
    loss.backward()
    optimizer.step()
...
doctor.training_report().recommendations()
```

Datensätze:

```python
result = doctor.analyze_dataset(dataloader, max_batches=50)
```

## CLI

```bash
torchclinic analyze --model torchvision:resnet18 --input-shape 8,3,224,224 --out reports/r18
torchclinic analyze --model mypkg.models:build --weights w.pt --input-shape 4,128 --input-dtype long --mode detailed
torchclinic env
```

`--weights` wird mit `torch.load(..., weights_only=True)` geladen.

## Messhinweise und Grenzen

* Modulzeiten stammen von Forward-Hooks. Arbeit außerhalb der Modulgrenzen wird der *exclusive*-Zeit des Elternmoduls zugerechnet. Eigene CUDA-Erweiterungen und kompilierte Graphen sind für die FLOP-Zählung undurchsichtig und werden unter `unsupported_ops` aufgeführt.
* Der Hook-Overhead wird gemessen und berichtet (`result["hook_overhead"]`); siehe EXP-008.
* Das Anhängen von Forward-Hooks schaltet den fusionierten Schnellpfad von PyTorch für `nn.TransformerEncoderLayer` im Eval-Modus ab, sodass bei diesen Modellen der unfusionierte Pfad profiliert wird.
* Hinweise zu Gradientenexplosion vom Trainingsmonitor sind so konservativ, dass sie zu oft feuern (EXP-017); behandeln Sie sie als Hinweis und bestätigen Sie sie mit einem kurzen Versuch.
* Auf Unified-Memory-Geräten teilen sich „GPU memory“ und Host-Speicher einen Pool. TorchClinic berichtet Allocator-Statistiken und kennzeichnet das Speichermodell und behauptet kein separates Budget für dedizierten Speicher.
* Evidenzstufen sind **keine Wahrscheinlichkeiten**. Sie fassen die Stabilität eines Befunds unter Resampling zusammen (DCE).
* Niedrige Auslastung wird für sich allein nie als „unnötig“ gemeldet. Pruning-Empfehlungen tragen Risiko- und *needs verification*-Kennzeichen.

## Experimente reproduzieren

Siehe [REPRODUCIBILITY.md](REPRODUCIBILITY.md) und [EXPERIMENTS.md](EXPERIMENTS.md).
Alle Hauptexperimente laufen in der GNU-Screen-Sitzung `pm`
(`scripts/start_screen.sh`). Jeder Lauf speichert seinen eigenen Code-Snapshot, Befehl,
Konfiguration, Umgebung, Rohdaten, Ressourcenspur und Terminalprotokolle.

### Rohdaten
Die Rohmessungen aller Experimente (EXP-000 bis EXP-017, 42 MB, CC BY 4.0) sind der
[v0.1.0-Veröffentlichung](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0) als
`torchclinic-rawdata-20261215.tar.gz` beigefügt. Um daraus jede Tabelle neu zu erzeugen:
```bash
python -m pip install -e ".[experiments]"
tar xzf torchclinic-rawdata-20261215.tar.gz --strip-components=1
python -m experiments.analysis.make_results
python -m experiments.analysis.make_results_v2
python -m experiments.analysis.make_results_v3
```
Maschinenpfade und Kontonamen in den Rohdateien wurden geschwärzt; siehe `DATA_README.md` im Archiv.

## Verwandte Werkzeuge

Siehe [docs/related_work.md](docs/related_work.md) für einen Vergleich mit PyTorch
Profiler, torchinfo, THOP, fvcore, dem DeepSpeed-FLOPs-Profiler, ptflops,
Torch-Pruning, TensorBoard und Nsight.

## Lizenz

MIT. Siehe [LICENSE](LICENSE).
