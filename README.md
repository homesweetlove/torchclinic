<div align="center">

# TorchClinic

**Measure a PyTorch model layer by layer, then diagnose runtime, memory, and activation bottlenecks with evidence-annotated recommendations.**

[![CI](https://github.com/homesweetlove/torchclinic/actions/workflows/ci.yml/badge.svg)](https://github.com/homesweetlove/torchclinic/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/pytorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Release v0.1.0](https://img.shields.io/badge/release-v0.1.0-blue.svg)](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)

[한국어](README.ko.md) · [ResNet-18 CPU report](https://homesweetlove.github.io/torchclinic.html) · [Quickstart example](examples/quickstart.py) · [Technical report](docs/technical_report.md)

![torchclinic demo](docs/demo.gif)

</div>

TorchClinic hooks `nn.Module` layers, times exclusive and inclusive work, counts FLOPs/MACs, tracks memory and saved activations, scores activation utilisation, and writes JSON / CSV / HTML diagnostics. Every finding carries an evidence level; weak findings are marked *needs verification*. Analysis restores weights, train/eval mode, `requires_grad`, `.grad`, and hooks.

Formerly developed as *ModelDoctor*. Current package version: **0.1.0**.

## Sample output

Published [ResNet-18 CPU report](https://homesweetlove.github.io/torchclinic.html): one GitHub Actions CPU run, random weights and inputs, `torch 2.16.0+cpu`. Timings depend on the host. Structure counts below match `examples/quickstart.py`.

| Quantity | Published CPU sample |
|---|---|
| Parameters | 11.69M total, 11.69M trainable |
| Parameter memory | 44.6 MiB |
| Forward FLOPs / MACs | 29.03G / 14.51G |
| Latency p50 / p95 / p99 (batch 8) | 114.854 ms / 118.024 ms / 124.995 ms |
| Throughput | 69.7 samples/s |
| Forward + backward p50 | 309.015 ms |
| Saved activations | 169.2 MiB |
| Flagged layer | `maxpool`, 20.1% of forward time, type `overhead`, evidence `strong` |
| What-if trial | bf16 autocast 1.72x vs fp32 (`output_rel_err` 4.10e-03) |
| Recommendations | 11 |
| Analysis time | 22.1 s |

Published bottleneck ranking, top rows:

| # | layer | share | 95% CI | excl. ms | type | evidence |
|---|---|---:|---|---:|---|---|
| 1 | maxpool | 20.1% | 20.0–20.3% | 20.7688 | overhead | strong |
| 2 | conv1 | 5.1% | 5.0–5.2% | 5.2568 | compute | strong |
| 3 | layer2.1.conv2 | 4.6% | 4.6–4.7% | 4.7847 | compute | strong |

Reproduce the report formats with:

```bash
python examples/quickstart.py --device cpu --out reports/resnet18
```

Open `reports/resnet18/report.html`. CI uploads the same JSON / CSV / HTML files as the `resnet18-cpu-example` artifact.

## Pipeline

```mermaid
flowchart LR
  A["nn.Module + sample input"] --> B["Doctor.analyze"]
  B --> C["Structure + operator census: params, FLOPs/MACs, copies"]
  B --> D["Layer hooks: exclusive / inclusive time"]
  B --> E["Memory: params, peaks, saved activations"]
  B --> F["Activations: dead / constant / redundant units"]
  C --> G["MMBD · CEA · DCE · OPR"]
  D --> G
  E --> G
  F --> G
  G --> H["What-if trials on a deep copy: AMP, channels_last, batch×2"]
  H --> I["Evidence-annotated recommendations"]
  I --> J["report.json · report.csv · report.html"]
```

`mode="detailed"` also records approximate backward layer times. Training stability uses a separate path: `doctor.monitor_training(...)` then `doctor.training_report()`.

## Features

| Area | What you get |
|---|---|
| Structure | Params (own/total, trainable, shared), FLOPs and MACs per module (`2 FLOPs = 1 MAC`), execution order, data-flow edges, repeated blocks, unsupported ops listed explicitly |
| Time | Forward time per module, exclusive vs inclusive, P50/P95/P99/CV. CUDA events with one sync per iteration; host dispatch time recorded alongside. CPU uses host timers |
| Memory | Parameters, gradients, optimizer state, saved activations, inference and training peaks, optional batch-size scaling. Unified-memory devices are detected and labelled. Values tagged *measured*, *estimated*, or *unavailable* |
| Utilisation | Dead, constant, and redundant units over many batches. Rule of three on a design-effect–corrected effective sample size. Returns *insufficient evidence* when samples are too few or correlated |
| Training stability | Exploding/vanishing gradients, NaN/Inf, abnormal update ratios, loss spikes, stagnation. Fixed thresholds and an adaptive robust baseline |
| Diagnosis | Bottleneck location with bootstrap CIs. Type is compute / memory / copy / transfer / overhead against *measured* device peaks |
| Recommendations | Problem, cause, evidence, action, expected effect, risk, evidence level, verification flag. Pareto order. AMP, `channels_last`, and batch×2 trials run on a deep copy |
| Reports | JSON, CSV, and one self-contained HTML file with inline SVG |

Algorithms: [MMBD, CEA, DCE, OPR](docs/algorithms.md).

## Verified sample results

Numbers below are copied from tables in this repository. Experiments ran on one NVIDIA GB10 (unified memory). Other hardware is unvalidated.

### EXP-016 · eight real architectures

Models: ResNet-50, ConvNeXt-T, MobileNetV3-L, EfficientNet-B0, Swin-T, ViT-B/16, Transformer-base, UNet-w64. Source: [`results/tables/exp016_hypotheses.md`](results/tables/exp016_hypotheses.md), [`results/tables/exp016_methods.md`](results/tables/exp016_methods.md).

| Method | Recall, saving ≥ 10% (n = 61) | Flag rate, saving < 3% (n = 197) |
|---|---:|---:|
| MMBD | 55/61 = 0.9016 | 0/197 = 0 |
| Mean time share, no CI | 0.8689 | 0 |
| FLOPs top-3 | 0 | 0 |
| Params top-3 | 0 | 0 |

Detected true injections were typed correctly in 52/52 cases.

![EXP-016 MMBD exclusive time share vs ablation saving](results/figures/exp016_share_vs_saving.png)

### EXP-015 · synthetic typing

Source: [`results/tables/exp015_h2v3_type_accuracy.md`](results/tables/exp015_h2v3_type_accuracy.md). Type accuracy on physically unambiguous injected bottlenecks: **226/228 = 0.9912**. H2v3 is reported as not supported because the loop-kind Clopper-Pearson lower bound is 0.48 ([technical report §5.11](docs/technical_report.md)).

### EXP-011 · confirmatory bottleneck split

Source: [`results/tables/exp011_mmbd_vs_baselines_primary.md`](results/tables/exp011_mmbd_vs_baselines_primary.md). Primary ground truth, 200 scenarios: MMBD F1 **0.800**, top-1 **0.9424**; FLOPs-only F1 **0.3717**; params-only F1 **0.3717**.

![Bottleneck detection methods compared in EXP-011](results/figures/exp011_mmbd_vs_baselines.png)

### Recommendations and overhead

| Result | Number | Source |
|---|---|---|
| Trial-backed recommendations effective | 148/150 | [`exp012_posthoc_trial_vs_rule.md`](results/tables/exp012_posthoc_trial_vs_rule.md) |
| Rule-based recommendations effective | 62/71 | same table |
| EXP-017 clipping specificity | 0.1667 (precision 10/35) | [`exp017_discrimination.md`](results/tables/exp017_discrimination.md) |
| EXP-017 checkpointing precision | 17/17 | same table |
| EXP-017 data-movement precision | 23/25 | same table |
| Activation-hook overhead, EXP-014 | 1.916× Transformer-base to 6.401× ResNet-50 | [`exp014_overhead.md`](results/tables/exp014_overhead.md) |
| Layer-timer overhead, EXP-014 | ≤ 1.237% on ResNet-50, ViT-B/16, Transformer-base, UNet-w64 | [`exp014_layer_timer_overhead_by_scale.md`](results/tables/exp014_layer_timer_overhead_by_scale.md) |

Known limits from the same runs: a fixed 10% share threshold over-flags ordinary blocks in small networks; forward hooks disable PyTorch's fused `nn.TransformerEncoderLayer` eval path; the gradient-clipping rule fires too often. Full protocol: [docs/technical_report.md](docs/technical_report.md). All figures: [results/figures/](results/figures/).

EXP-001 ResNet-18 layer times on GB10:

![ResNet-18 top layers by exclusive time, EXP-001](results/figures/exp001_layers_resnet18.png)

## Quickstart

Requirements: Python ≥ 3.10, PyTorch ≥ 2.2. CUDA is optional.

```bash
git clone https://github.com/homesweetlove/torchclinic.git && cd torchclinic
python -m pip install -e ".[examples]"   # torchvision for the ResNet-18 example and CLI
python -m pip install -e ".[monitor]"    # optional: psutil / NVML resource sampling
python -m pip install -e ".[dev]"        # optional: tests, lint, build
```

Models that do not need torchvision can use `python -m pip install -e .`.

```bash
python examples/quickstart.py --device cpu --out reports/resnet18
```

### Python API

```python
import torch, torchvision
from torchclinic import Doctor, AnalysisConfig

model = torchvision.models.resnet18()
x = torch.randn(8, 3, 224, 224)

doctor = Doctor(model, AnalysisConfig(mode="standard", iterations=50))
result = doctor.analyze(x, extra_batches=[torch.randn(8, 3, 224, 224) for _ in range(8)])

result.summary()
result.recommendations()
result.export_all("report")  # report.json / report.csv / report.html
```

If one stage fails, the error is stored in `result["errors"]` and the remaining report is still produced.

Training monitor ([full example](examples/training_monitor.py)):

```python
with doctor.monitor_training(loss):
    loss.backward()
    optimizer.step()
doctor.training_report().recommendations()
```

Dataset batches:

```python
result = doctor.analyze_dataset(dataloader, max_batches=50)
```

### CLI

```bash
torchclinic analyze --model torchvision:resnet18 --input-shape 8,3,224,224 --out reports/r18
torchclinic analyze --model mypkg.models:build --weights w.pt --input-shape 4,128 --input-dtype long --mode detailed
torchclinic env
```

`--model` is `torchvision:<name>` or `package.module:factory`. `--weights` loads a state dict with `torch.load(..., weights_only=True)`. Pickled full-model files are rejected.

### CUDA tests

On a GPU host with development dependencies and CUDA-enabled PyTorch:

```bash
python -m pytest -q -m cuda --require-cuda
```

This covers end-to-end diagnosis, LSTM backward stages, and device transfers. The command errors when CUDA is unavailable.

## Repository structure

```text
src/torchclinic/          library: Doctor, analyzers, profilers, algorithms, CLI, HTML reports
examples/quickstart.py    ResNet-18 JSON / CSV / HTML report
examples/training_monitor.py
experiments/              EXP-000 to EXP-017 configs, runners, analysis scripts
results/tables/           tables rebuilt from experiment raw data
results/figures/          experiment figures
docs/                     algorithms, technical report, related work, preregistrations
tests/                    unit, integration, regression
scripts/                  Screen-based experiment launchers
```

## Measurement notes

* Module times come from forward hooks. Work outside module boundaries is attributed to the parent's exclusive time. Custom CUDA extensions and compiled graphs are opaque to the FLOP census and listed under `unsupported_ops`.
* Hook overhead is measured and stored in `result["hook_overhead"]`.
* Forward hooks turn off PyTorch's fused `nn.TransformerEncoderLayer` eval path, so those models are profiled on the unfused path.
* Gradient-explosion advice from the training monitor over-fires in EXP-017; confirm with a short trial.
* Unified-memory devices share one pool for host and GPU memory. TorchClinic reports allocator statistics and labels the memory model.
* Evidence levels summarise resampling stability (DCE).
* Low utilisation alone does not mark units as unnecessary. Pruning recommendations carry risk and *needs verification* flags.

## Experiments

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [EXPERIMENTS.md](EXPERIMENTS.md). Main runs use the GNU Screen session `pm` (`scripts/start_screen.sh`). Each run stores its code snapshot, command, config, environment, raw data, resource trace, and logs.

Raw measurements for EXP-000 to EXP-017 (42 MB, CC BY 4.0) are attached to the [v0.1.0 release](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0) as `torchclinic-rawdata-20261215.tar.gz`:

```bash
python -m pip install -e ".[experiments]"
tar xzf torchclinic-rawdata-20261215.tar.gz --strip-components=1
python -m experiments.analysis.make_results
python -m experiments.analysis.make_results_v2
python -m experiments.analysis.make_results_v3
```

Machine paths and account names in the raw files were redacted; see `DATA_README.md` inside the archive.

## Related tools

[docs/related_work.md](docs/related_work.md) compares PyTorch Profiler, torchinfo, THOP, fvcore, the DeepSpeed FLOPs profiler, ptflops, Torch-Pruning, TensorBoard, and Nsight.

## License

MIT. See [LICENSE](LICENSE). Citation metadata: [CITATION.cff](CITATION.cff).
