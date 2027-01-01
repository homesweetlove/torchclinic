<p align="center">
  <strong>English</strong> |
  <a href="./README.ko.md">한국어</a> |
  <a href="./README.ja.md">日本語</a> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <a href="./README.es.md">Español</a> |
  <a href="./README.de.md">Deutsch</a> |
  <a href="./README.fr.md">Français</a>
</p>

# TorchClinic

[Open the ResNet-18 CPU report](https://homesweetlove.github.io/torchclinic.html) · [Example source](examples/quickstart.py)

TorchClinic runs measurement-based diagnostics on PyTorch models.

It tells you **where** time and memory go, **why**, how sure it is, and
**what to try next**. Every finding states its evidence level, and anything
not backed by enough evidence is labelled *needs verification*.

> **[v0.1.0 · First public release](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)**. Formerly developed as *ModelDoctor*. Three
> rounds of experiments (EXP-000 to EXP-017) were run on one NVIDIA GB10
> (unified memory); rounds 2 and 3 were pre-registered with frozen code. All
> results, including the hypotheses that were **not** supported, are in
> [docs/technical_report.md](docs/technical_report.md). In short:
>
> * On eight real architectures (ResNet-50, ConvNeXt-T, MobileNetV3, EfficientNet,
>   Swin-T, ViT-B/16, Transformer, UNet) the bottleneck detector found 90 % of
>   injected problems that cost ≥ 10 % of runtime, flagged none of 197 harmless
>   ones, and typed every detected one correctly. FLOPs or parameter rankings
>   found none of them.
> * Bottleneck type (compute / memory / copy / transfer / overhead) was correct
>   for 99 % of synthetic bottlenecks whose regime is physically unambiguous.
> * Recommendations backed by the tool's own measured trials were effective in
>   148/150 cases. Rule-only advice is reliable for activation checkpointing and
>   data movement, but the gradient-clipping rule fires far too often.
> * Known weak spots: a fixed 10 % threshold over-flags blocks in small networks;
>   hooks disable PyTorch's fused Transformer path, so that path is not profiled;
>   activation hooks cost 1.9–6.4x. Results on other hardware are not validated.

![Bottleneck detection methods compared in EXP-011](results/figures/exp011_mmbd_vs_baselines.png)

[Protocol and limitations](docs/technical_report.md) · [All figures](results/figures/)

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
python -m pip install -e ".[examples]"  # includes torchvision for the ResNet-18 example and CLI
pip install -e ".[monitor]"      # + psutil / NVML resource sampling
pip install -e ".[dev]"          # + tests, lint, build
```

Requirements: Python ≥ 3.10 and PyTorch ≥ 2.2. CUDA is optional; on CPU,
host timers are used.

For models that do not use torchvision, the minimal install is `python -m pip install -e .`.

### Verify CUDA on a GPU host

With the development dependencies and CUDA-enabled PyTorch installed, run the following from the repository root. This checks end-to-end diagnosis, LSTM backward stages and device transfers. The command reports an error when CUDA is unavailable.

```sh
python -m pytest -q -m cuda --require-cuda
```

## Quick start

Run the CPU example and open `reports/resnet18/report.html` in a browser. The `resnet18-cpu-example` artifact in [CI](https://github.com/homesweetlove/torchclinic/actions/workflows/ci.yml) contains the same report formats. This example uses random weights and inputs. Timings depend on the host.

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
* Attaching forward hooks turns off PyTorch's fused fast path of `nn.TransformerEncoderLayer` in eval mode, so for those models the profiled path is the unfused one.
* Gradient-explosion advice from the training monitor is conservative to the point of over-firing (EXP-017); treat it as a hint and confirm with a short trial.
* On unified-memory devices, "GPU memory" and host memory share one pool. TorchClinic reports allocator statistics and labels the memory model, and does not claim a separate dedicated-memory budget.
* Evidence levels are **not probabilities**. They summarise the stability of a finding under resampling (DCE).
* Low utilisation is never reported as "unnecessary" by itself. Pruning recommendations carry risk and *needs verification* flags.

## Reproducing the experiments

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [EXPERIMENTS.md](EXPERIMENTS.md).
All main experiments run inside the GNU Screen session `pm`
(`scripts/start_screen.sh`). Each run stores its own code snapshot, command,
config, environment, raw data, resource trace and terminal logs.

### Raw data
The raw measurements of all experiments (EXP-000 to EXP-017, 42 MB, CC BY 4.0) are attached to the
[v0.1.0 release](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0) as
`torchclinic-rawdata-20261215.tar.gz`. To rebuild every table from them:
```bash
python -m pip install -e ".[experiments]"
tar xzf torchclinic-rawdata-20261215.tar.gz --strip-components=1
python -m experiments.analysis.make_results
python -m experiments.analysis.make_results_v2
python -m experiments.analysis.make_results_v3
```
Machine paths and account names in the raw files were redacted; see `DATA_README.md` inside the archive.

## Related tools

See [docs/related_work.md](docs/related_work.md) for a comparison with PyTorch
Profiler, torchinfo, THOP, fvcore, the DeepSpeed FLOPs profiler, ptflops,
Torch-Pruning, TensorBoard and Nsight.

## License

MIT. See [LICENSE](LICENSE).
