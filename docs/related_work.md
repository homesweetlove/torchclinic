# Related work and positioning

The version, license and last-release data below were read from PyPI's public
JSON API on **2026-12-08**. Capability statements describe what each tool
*documents*; the measured comparison is in EXP-002. "Not checked" means we did
not verify it.

## Existing tools

| Tool | Latest version (PyPI) | Last release | License (PyPI metadata) | What it does | What it does not do (relative to TorchClinic's scope) |
|---|---|---|---|---|---|
| PyTorch Profiler (`torch.profiler`) | torch 2.15.0 | 2026-10-28 | BSD-3-Clause (PyTorch repository). The PyPI license field also lists Apache-2.0 expressions, probably for bundled components; we did not reconcile the two. | Operator- and kernel-level CPU/CUDA traces, memory events, FLOPs for some ops, TensorBoard/Chrome trace export | No module-level exclusive/inclusive aggregation with uncertainty, no utilisation statistics, no diagnosis or recommendations |
| torchinfo | 1.8.0 | 2023-05-14 | MIT | Keras-style summary: output shapes, params, mult-adds, size estimate | No timing, no measured memory, no statistics, no diagnosis |
| THOP | 0.1.1.post2209072238 | 2022-09-07 | MIT | Per-module MACs/params with hooks | No timing; modifies the model (adds buffers); counts only supported module types |
| fvcore `FlopCountAnalysis` | 0.1.5.post20221221 | 2022-12-21 | Apache 2.0 | JIT-trace-based FLOP counting per operator/module, unsupported-op reporting | No timing or memory; tracing can fail on dynamic control flow |
| DeepSpeed FLOPs Profiler | deepspeed 0.20.2 | 2026-11-28 | Apache 2.0 | Per-module FLOPs/MACs/params/latency during a forward pass | Latency per module without repeated-measurement statistics; no utilisation or stability analysis |
| ptflops | 0.7.5 | 2025-08-20 | MIT | MACs/params via hooks or an aten backend | No timing or diagnosis |
| Torch-Pruning | 1.6.1 | 2025-09-07 | MIT | Dependency-graph–aware structural pruning with several importance criteria | A pruning *method*, not a diagnostic; does not measure whether pruning helps on the target device |
| TensorBoard | 2.22.0 | 2026-12-03 | Apache 2.0 | Logging and visualisation of scalars and histograms, profiler plugin | Visualises what you log; detects nothing by itself |
| PyTorch Benchmark (`torch.utils.benchmark`) | (part of torch) | – | – | Reliable whole-statement timing (`blocked_autorange`), comparison tables | Whole-statement only |
| NVIDIA Nsight Systems / Compute | not on PyPI | not checked | proprietary (NVIDIA EULA) | System timelines; per-kernel hardware counters and roofline | NVIDIA-only, external tool; not module-aware without NVTX ranges; no ML-level diagnosis |

## What TorchClinic adds

TorchClinic measures with standard PyTorch mechanisms: hooks, CUDA events,
`TorchDispatchMode`, and `torch.utils.flop_counter`. Its contribution is the
*analysis layer* on top of those measurements, which none of the tools above
combines:

1. **Module-level exclusive vs. inclusive time with uncertainty.** The bootstrap uses contiguous blocks of iterations, and a module is flagged as a bottleneck only if its CI lower bound clears the threshold (MMBD, [algorithms.md](algorithms.md#1-multi-metric-bottleneck-detection-mmbd)).
2. **Bottleneck typing against measured device peaks.** Types are compute, memory, copy, transfer and overhead/host-bound. A layer is never typed from FLOPs alone.
3. **Statistical utilisation analysis.** Dead, constant and redundant units are decided by the rule of three on a design-effect–corrected effective sample size. The analysis can say *insufficient evidence* instead of guessing (CEA).
4. **Training-stability detection** that combines fixed thresholds with a robust adaptive baseline.
5. **Evidence-annotated, Pareto-ordered recommendations.** Each recommendation records problem, cause, evidence, action, expected effect, risk, evidence level, and whether it still needs verification (DCE + OPR). What-if trials (AMP, channels_last, batch size) are run on a copy of the model.

## Closest prior work (methods)

* **Roofline model.** Williams, Waterman, Patterson, *CACM* 2009. MMBD's floors are roofline lower bounds, using *measured* rather than datasheet peaks.
* **Moving/block bootstrap for dependent data.** Künsch, *Ann. Stat.* 1989; Lahiri, *Resampling Methods for Dependent Data*, 2003.
* **Rule of three.** Hanley & Lippman-Hand, *JAMA* 1983. **Design effect.** Kish, *Survey Sampling*, 1965.
* **Dead ReLU / dying ReLU analysis.** Lu et al., "Dying ReLU and initialization", 2019.
* **Redundant filter/neuron detection.** Correlation- and similarity-based pruning criteria, e.g. the criteria implemented in Torch-Pruning; network slimming (Liu et al., ICCV 2017).
* **Gradient pathologies.** Exploding and vanishing gradients (Bengio et al. 1994; Pascanu et al., ICML 2013). Update/weight-ratio heuristics are widely used in practice.

These references give the background. TorchClinic does not claim to improve on
the underlying statistical methods. Its claims are about combining them for
model diagnosis, and they are tested in EXP-003 to EXP-009.

## Name check

The project was developed as *ModelDoctor*. On 2026-12-08 PyPI already had an
unrelated project named `modeldoctor` (v0.1.0, uploaded 2026-07-03, MIT), so
the distribution was renamed to **`torchclinic`**. On 2026-12-09 `torchclinic`
returned *not found* on PyPI and a GitHub repository-name search returned no
repositories. Trademarks were not checked.

Other candidates that were free on PyPI on 2026-12-08/09: `nnclinic`,
`modelclinic`, `torch-diagnose`, `netclinic`, `torchmedic`. `torchdiag`
exists on PyPI (v0.1.0, 2026-05-24).
