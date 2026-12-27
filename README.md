# TorchClinic

[한국어](README.ko.md)

Find where a PyTorch forward pass spends time and decide what to profile next, with an offline report you can share.

![TorchClinic · ImageClassifier · CPU](docs/assets/report.png)

[Watch the walkthrough](docs/assets/walkthrough.gif) · [Demo source](examples/diagnose.py) · [Measured JSON](docs/assets/demo.json) · [HTML file](docs/demo.html) · [Earlier ResNet-18 report](https://homesweetlove.github.io/torchclinic.html)

## Install the 0.2 candidate

Start with a [PyTorch build for your device](https://pytorch.org/get-started/locally/). With Git installed, run

```bash
python -m pip install "git+https://github.com/homesweetlove/torchclinic.git@feature/clinic-quickstart"
```

From a local checkout use `python -m pip install .` or `python -m pip install ".[rss]"` for optional process memory readings. The core needs only torch and numpy. **Unpublished on PyPI.** Use `pip install torchclinic` only after the maintainers confirm an official release.

## 30-second quick start

```python
import torch
from torch import nn
import torchclinic

model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 10))
sample_input = torch.randn(32, 128)
report = torchclinic.diagnose(model, sample_input)
report.show()
report.save("report.html")
report.save("report.json")
```

Open report.html locally. Replace the model and input with your own. A tuple or list supplies positional arguments. A dictionary supplies keyword arguments. Use a representative batch. Runtime depends on hardware and model size.
For long runs, pass `verbose=True` to `diagnose` to see each stage.

For a first look, use `torchclinic.diagnose(model, sample_input, fast=True)` or `torchclinic analyze --fast` with your model and input shape. Fast mode runs inference only, with 3 warm-ups and 10 timed passes **per stage**. Standard Python diagnosis uses 30 passes. Explicit counts take precedence. Confirm rankings and tail latency with a standard run.

The hook delta compares the median hooked root duration with the median unhooked latency. Its 95% interval resamples contiguous blocks independently in each series (at least 10 valid timings each and 100 resamples). It excludes drift between runs and cannot establish a speedup. With insufficient evidence, exported removal fractions are `null`. Raw observations remain in `report.data`.

### Adaptive ranking

Use `torchclinic.diagnose(model, sample_input, adaptive=True)` or CLI `--adaptive` without fast mode or an explicit iteration count. Latency always uses 10 measured passes. Module timing starts at 10 and adds 20 passes once if there is no unique leading candidate. The pilot samples are retained. Check `report["adaptive"]` for the actual count. Treat intervals after this selection as exploratory.

In all modes, `bottlenecks.rank_candidates` includes the leader and positive-share modules within 5% of its mean share or whose paired bootstrap gap has a nonpositive 2.5th percentile. The container root is excluded when children run. This shortlist does not change alerts. A hook interval spanning 50 percentage points triggers a warning. Both cutoffs are heuristics. Confirm findings with fixed-length runs.

## Reading the result

The screenshot comes from the [CNN demo](examples/diagnose.py), seed 42, batch 8, 30 measured CPU passes. The tiny MLP above will produce different numbers.

```text
latency (batch 8): p50 13.176 ms  p95 25.988  p99 30.356
features.1   72.6% [71.9,73.4]   9.4324 ms   hypothesis=compute   FLAG evidence=strong
```

The convolution accounts for 72.6% of the instrumented forward pass. Inspect it with torch.profiler. The interval describes time share. It says nothing about the speedup you could achieve.

## What you get

- Separate unhooked latency and hooked exclusive module timing, bootstrap intervals and a hook overhead estimate.
- Tensor sizes, optional host RSS, CUDA allocator readings where available, activation distributions and unsupported operators.
- Ranked actions with evidence and risk. The inference shortcut skips backward, channel correlation and copy trials. Save HTML, JSON or CSV.
- Existing `Doctor` API for dataset analysis, training monitoring and measured what-if trials. Run `torchclinic env` to check your runtime.

## Choosing a tool

| Tool | Start here for |
|---|---|
| [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) | Operator traces, device activity and allocation events |
| [torchinfo](https://github.com/TylerYep/torchinfo) | A compact architecture, shape and parameter summary |
| [DeepSpeed Flops Profiler](https://deepspeed.readthedocs.io/en/latest/flops-profiler.html) | Module FLOPs, MACs, parameters and latency |
| TorchClinic | Repeated inference measurements, share uncertainty and a shortlist of checks |

## Evidence

Ten architectures ran on Linux CPU with three seeds. In a separate test on 27 synthetic chains, the alert filter retained 18/18 injected delays and reduced false alerts from 10 to 0. This does not establish accuracy on natural models. The initial MLP diagnosis got slower (35.94 → 44.77 ms). After disabling single-batch correlation the follow-up measured 33.71 → 17.48 ms, with a larger hook delta. ViT ranked a different module first on each seed. [Protocol, raw runs and regressions](benchmarks/README.md).

The original EXP-000–017 used a single GB10 for GPU runs. EXP-003 did not establish an F1 advantage over the traffic baseline. EXP-017 found excessive clipping advice. [Historical results](EXPERIMENTS.md) · [Original data](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0).

## Compatibility and limits

Declared minimums are Python 3.10, PyTorch 2.2 and NumPy 1.24. This run used Linux x86-64, Python 3.12.16 and PyTorch 2.16.0+cpu. Windows and macOS are CI targets. This run did not validate CUDA or the minimum versions.

Use trusted eager models on a single CPU or CUDA device. Hooks can disable fused Transformer paths. Functional work may land on the parent. Evidence describes stability, and type is a hypothesis. One batch cannot establish dead units. CPU allocator peaks are unavailable. RSS overlaps other allocations. CUDA peak counters reset during analysis. Model code runs repeatedly and may have side effects.

## Documentation and contributing

[API guide](docs/guide.md) · [Algorithms](docs/algorithms.md) · [Research report](docs/technical_report.md) · [Reproduction](REPRODUCIBILITY.md) · [Roadmap](docs/roadmap.md)

[Contribute](CONTRIBUTING.md) with a minimal reproduction, a test and the measurement conditions. [Security](SECURITY.md) · [Conduct](CODE_OF_CONDUCT.md)

## License

[MIT](LICENSE) for the code. The historical raw data archive is CC BY 4.0.
