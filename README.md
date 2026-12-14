# TorchClinic

[한국어](README.ko.md)

TorchClinic runs measurement-based diagnostics on PyTorch models.

It tells you **where** time and memory go, **why**, how sure it is, and
**what to try next**. Every finding states its evidence level, and anything
not backed by enough evidence is labelled *needs verification*.

> **Status: 0.1.0, pre-release.** Formerly developed as *ModelDoctor*. The
> experiments EXP-000 to EXP-010 were run on one NVIDIA GB10 (unified memory)
> with seven small models; results, including the hypotheses that were **not**
> supported, are in [docs/technical_report.md](docs/technical_report.md).
> In short: recommendations it marked as beneficial were effective in 26/26
> applied runs; the adaptive stability detector found 59/60 injected anomalies
> with no false alarms; the bottleneck ranking (MMBD) was precise (0.88) but did
> not beat simple baselines on F1. Results on other hardware are not validated.

## What it measures

| Area | What you get |
|---|---|
| Structure | Params (own/total, trainable, shared), FLOPs and MACs per module (operator census, `2 FLOPs = 1 MAC`), execution order, data-flow edges, repeated blocks, unsupported ops listed explicitly |
| Time | Forward (and optionally backward) time per module, **exclusive vs. inclusive**, P50/P95/P99/CV over many iterations. Uses CUDA events with one sync per iteration, and also records host (dispatch) time |
| Memory | Parameters, gradients, optimizer state, saved activations, inference and training peaks, growth across iterations, batch-size scaling. Unified-memory devices (e.g. GB10) are detected and labelled. Each value is tagged *measured*, *estimated* or *unavailable* |
| Utilisation | Dead, constant and redundant neurons/channels, decided statistically over many batches. Uses the rule of three on a design-effect–corrected effective sample size, and returns *insufficient evidence* when the data are too few or correlated |
| Training stability | Exploding/vanishing gradients, NaN/Inf, abnormal update ratios, loss spikes, stagnation. Fixed thresholds **and** an adaptive robust baseline |
| Diagnosis | Bottleneck location with bootstrap CIs, and bottleneck type (compute / memory / copy / transfer / overhead) against *measured* device peaks |
| Recommendations | Problem, cause, evidence, action, expected effect, risk, evidence level and verification flag. Ordered by Pareto front, with no weighted score. What-if trials (AMP, channels_last, batch×2) run on a deep copy |
| Reports | JSON, CSV, and a single self-contained HTML file (inline SVG, no network access) |

The four analysis algorithms are documented in
[docs/algorithms.md](docs/algorithms.md):

* Multi-Metric Bottleneck Detection (MMBD)
* Compute Efficiency Analysis (CEA)
* Diagnostic Confidence Estimation (DCE)
* Optimization Priority Ranking (OPR)

## Install

```bash
git clone https://github.com/homesweetlove/torchclinic.git && cd torchclinic   # clone first
pip install -e .                 # core: torch, numpy
pip install -e ".[monitor]"      # + psutil / NVML resource sampling
pip install -e ".[dev]"          # + tests, lint, build
```

Requirements: Python ≥ 3.10 and PyTorch ≥ 2.2. CUDA is optional; on CPU,
host timers are used.

## Quick start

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

`analyze` leaves the model exactly as it found it: weights, train/eval mode,
`requires_grad`, `.grad` and hooks are all restored. Each analysis stage is
isolated, so if one stage fails it is recorded in `result["errors"]` and the
rest of the report is still produced.

Training monitoring:

```python
with doctor.monitor_training(loss):
    loss.backward()
    optimizer.step()
...
doctor.training_report().recommendations()
```

Datasets:

```python
result = doctor.analyze_dataset(dataloader, max_batches=50)
```

## CLI

```bash
torchclinic analyze --model torchvision:resnet18 --input-shape 8,3,224,224 --out reports/r18
torchclinic analyze --model mypkg.models:build --weights w.pt --input-shape 4,128 --input-dtype long --mode detailed
torchclinic env
```

`--weights` is loaded with `torch.load(..., weights_only=True)`.

## Measurement notes and limits

* Module times come from forward hooks. Work done outside module boundaries is attributed to the parent's *exclusive* time. Custom CUDA extensions and compiled graphs are opaque to the FLOP census and are listed under `unsupported_ops`.
* Hook overhead is measured and reported (`result["hook_overhead"]`); see EXP-008.
* On unified-memory devices, "GPU memory" and host memory share one pool. TorchClinic reports allocator statistics and labels the memory model, and does not claim a separate dedicated-memory budget.
* Evidence levels are **not probabilities**. They summarise the stability of a finding under resampling (DCE).
* Low utilisation is never reported as "unnecessary" by itself. Pruning recommendations carry risk and *needs verification* flags.

## Reproducing the experiments

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [EXPERIMENTS.md](EXPERIMENTS.md).
All main experiments run inside the GNU Screen session `pm`
(`scripts/start_screen.sh`). Each run stores its own code snapshot, command,
config, environment, raw data, resource trace and terminal logs.

## Related tools

See [docs/related_work.md](docs/related_work.md) for a comparison with PyTorch
Profiler, torchinfo, THOP, fvcore, the DeepSpeed FLOPs profiler, ptflops,
Torch-Pruning, TensorBoard and Nsight.

## License

MIT. See [LICENSE](LICENSE).
