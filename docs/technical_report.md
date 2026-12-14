# TorchClinic: measurement-based diagnostics for PyTorch models — technical report (draft)

[한국어](technical_report.ko.md)

> **Name.** The project was developed and evaluated as *ModelDoctor* and renamed
> to TorchClinic before release (the PyPI name was taken). Stored raw data and
> derived tables label the tool `modeldoctor`; it is the same code.
>
> **Status (2026-12-09).** Sections 5–7 are written from the final runs listed
> in [EXPERIMENTS.md](../EXPERIMENTS.md). Every number below comes from a table
> in `results/tables` (rebuilt by `experiments/analysis/make_results.py` from
> `results/raw`). Exploratory and contended runs are not used. One device only
> (NVIDIA GB10, unified memory); see §6.

## 1. Problem

Existing tools each measure something useful:

* PyTorch Profiler measures kernels and operators.
* torchinfo, THOP and fvcore count parameters and FLOPs.
* Nsight reads hardware counters.

None of them decides *which* module is the bottleneck under measurement
noise, *what kind* of bottleneck it is, *whether* low activation utilisation
is real or a small-sample artefact, or *which* change to try first and how
sure one can be. A full comparison is in [related_work.md](related_work.md).

## 2. Design

* **Measurement layer.**
  * Forward/backward hooks with CUDA events, synchronised once per iteration, with host timers alongside.
  * A `TorchDispatchMode` operator census: FLOPs, bytes, copies, transfers.
  * Saved-tensor hooks.
  * Allocator statistics, with unified memory detected via `is_integrated`.
  * Streaming activation statistics.
  * Batched gradient and update norms.
* **Analysis layer.**
  * MMBD, CEA, DCE and OPR ([algorithms.md](algorithms.md)).
  * What-if trials on a deep copy.
* **Safety.**
  * The model's state is restored after analysis.
  * Each stage is isolated.
  * State dicts are loaded with `weights_only`.
  * The report does not use the network.

## 3. Hypotheses

| ID | Hypothesis | Experiment |
|---|---|---|
| H1 | MMBD finds injected bottlenecks with higher F1 than single-metric rankings (FLOPs, params, traffic, single-iteration time) on held-out scenarios | EXP-003 / EXP-006 |
| H2 | MMBD types injected bottlenecks (compute/memory/copy/transfer/overhead) correctly | EXP-003 / EXP-006 |
| H3 | The statistical utilisation rule has a lower FPR than single-batch and fixed-1 % rules, at equal or higher recall, and abstains when samples are insufficient | EXP-004 |
| H4 | The adaptive stability detector detects scale-relative anomalies that fixed thresholds miss, without more false alarms on normal runs | EXP-005 |
| H5 | Evidence levels are ordered: the precision of findings increases with the level | EXP-006 |
| H6 | Recommendations that TorchClinic marks as beneficial give a measured gain ≥ 5 % on the target device, within the stated accuracy tolerance | EXP-009 |
| H7 | OPR puts realised-beneficial items above harmful or no-gain items more often than benefit-only ordering | EXP-006 / EXP-007 |
| H8 | Analysis overhead is bounded and reported (hook overhead, full-analysis wall time) | EXP-008 |

## 4. Protocol

* **Separate dev and validation splits.** See [REPRODUCIBILITY.md §6](../REPRODUCIBILITY.md).
* **No final GPU runs while the GPU is shared.** Contended data are exploratory only.
* **Statistics.**
  * Seeds: 5 for model-level experiments.
  * Bootstrap 95 % CIs, using block bootstrap over iterations.
  * McNemar's test for paired top-1 comparisons.
  * Paired bootstrap for ablation deltas.
  * Spearman and Kendall correlations for rankings.

## 5. Results

### 5.1 Summary against the hypotheses

| ID | Verdict | Key number (final run) |
|---|---|---|
| H1 | **Not supported** | MMBD F1 0.48 [0.37, 0.63]; traffic-only 0.57 [0.43, 0.70], mean time 0.50. CIs overlap |
| H2 | Partly supported | Type accuracy 0.77 (47/61); compute is typed as memory in 10 of 16 cases |
| H3 | Supported on ReLU units, in distribution | FPR 0 in every in-distribution condition (fixed 1 %: 0.041–0.14); 0.024–0.040 under input shift. Abstained in 360/360 runs with < 3 000 samples, with 0 false positives |
| H4 | Supported | Adaptive: recall 59/60, 0/20 false-alarm runs. Fixed: 50/60, 10/20 |
| H5 | Ordered, small n | Precision strong 0.89 (n=61) > moderate 0.60 (n=5) > weak 0.33 (n=3) |
| H6 | Supported | 26/26 recommended (model, intervention, seed) runs effective, in 9 (model, intervention) cells; exact one-sided 95 % lower bound 0.72 on cells |
| H7 | **Not supported / not testable** | OPR ordering equals benefit-only ordering in every case; only 2–3 measurable items per model |
| H8 | Reported | Layer timer +5 % (Transformer) to +270 % (MobileNetV3-S); full analysis 0.4–2.8 s |

### 5.2 Measurement layer (EXP-001, EXP-002, EXP-010)

* **Baseline (EXP-001, 7 models × 5 seeds, 35/35 without stage errors; re-run on 2026-12-09, §5.9).**
  FLOPs and parameter counts were identical across seeds for every model.
  Median latency ranges from 0.068 ms (MLP) to 5.8 ms (UNet). The across-seed
  CV of median latency is 0.4–5.3 % for all 7 models. (In the superseded run
  of 2026-12-08 one MLP seed measured 0.100 ms instead of 0.067 ms, a CV of
  20 %; this did not recur.) Memory is reported both
  process-wide and model-attributable (`inference_activation_MiB`,
  `train_above_base_MiB`).
* **Agreement with existing tools (EXP-002).** TorchClinic's MAC count is
  identical to DeepSpeed's on 6 of 7 models and within 0.3 % of the PyTorch
  profiler's on 6 of 7 (UNet: 4.4 %). On the Transformer, DeepSpeed and
  fvcore report 50–62 % more MACs, because they count attention differently;
  TorchClinic agrees with THOP and the profiler within 0.3 % there. On the LSTM, THOP and torchinfo report about 130× more MACs than
  the other four tools. TorchClinic's per-model latency is within −7 % to
  +17 % of an un-instrumented CUDA-event reference; the PyTorch profiler's
  latency is +1 % to +58 % off, as expected from its own instrumentation.
* **Reproducibility (EXP-010).** 56/56 conditions ran on CPU and 56/56 on
  CUDA, with no stage errors and a single unique FLOPs/params value per model
  across 5 seeds. Across-seed latency CV: CPU 2–8 %; CUDA 0.4–1.3 % for the
  MLP and CNN, but 14 % (ResNet-18) and 16 % (Transformer).

### 5.3 Bottleneck detection and typing — MMBD (EXP-003 validation, EXP-006, EXP-007)

60 held-out scenarios (seeds 5000–5059, unseen sizes, LayerNorm+GELU blocks).
Ground truth is the measured ablation saving ≥ 10 % (frozen before the run).

| Method | Precision | Recall | F1 [95 % CI] | Top-1 (n=49) | Spearman |
|---|---|---|---|---|---|
| **MMBD** | **0.88** | 0.33 | 0.48 [0.37, 0.63] | **0.86** | 0.21 |
| Mean time, no CI | 0.84 | 0.36 | 0.50 [0.39, 0.64] | **0.86** | 0.21 |
| Single-iteration time | 0.73 | 0.38 | 0.50 [0.39, 0.62] | 0.78 | 0.23 |
| Traffic only | 0.62 | 0.52 | **0.57** [0.43, 0.70] | 0.76 | **0.32** |
| FLOPs only | 0.54 | 0.43 | 0.48 [0.31, 0.63] | 0.59 | 0.17 |
| Params only | 0.49 | 0.46 | 0.47 [0.32, 0.62] | 0.47 | −0.07 |

* MMBD has the highest precision and ties for the best top-1, but its recall
  is the lowest. **H1 is not supported:** its F1 is not higher than the
  baselines'.
* A large part of the low recall comes from the ground-truth definition. In a
  10-block model of equal blocks each block is close to 10 % of latency, so
  many uninjected blocks cross the 10 % threshold (e.g. scenario 5042: all 10
  blocks are "true"). MMBD flags only blocks that stand out with confidence.
  The definition was frozen, so it is reported as is, not changed after the
  fact.
* **Ablation (paired bootstrap).** Removing timing (FLOPs location) lowers
  top-1 by 0.27 [−0.43, −0.10]; using parameters lowers it by 0.39
  [−0.55, −0.22]. Removing the confidence gate raises recall and F1 by
  0.024 [−0.006, 0.059] and lowers precision from 0.88 to 0.84: the gate
  trades recall for precision, and the F1 difference is not significant.
* **Typing (H2).** 47/61 correct (0.77). Copy (10/10) and transfer (7/7)
  are always right, memory 13/14, overhead 11/14 (3 typed as compute). Compute
  is the weak class: 10 of 16 injected compute blocks are typed as memory.
  Without the memory metrics, type accuracy falls to 0.34; without host time
  it is unchanged.

### 5.4 Activation utilisation (EXP-004 validation)

* For ReLU units, TorchClinic's statistical rule had **FPR 0** in every
  in-distribution condition (batch size, sample count, input order), against
  0.041–0.14 for the fixed 1 % rule and 0.008–0.22 for the single-batch rule. With ≥ 4 096 samples precision and recall are 1.0
  (CNN and MLP, all batch sizes).
* **Abstention.** With 256, 1 024 or 2 000 samples (below the rule-of-three
  requirement of 3 000 effective samples for a 0.1 % bound) the tool reported
  *insufficient evidence* in all 360 runs and made no false claim. Scored as
  misses, that gives F1 0.17 in those rows. The class-sorted MLP input has a
  design effect of 21.6 (191 effective samples out of 4 096), so the tool
  abstained there too, as designed.
* **Distribution shift.** On noise inputs or another dataset, FPR rises to
  0.024–0.040 and precision falls to 0.69–0.74. Units really are inactive on
  that distribution, but the ground truth is defined on the training set
  (§6).
* GELU and tanh MLPs: precision and recall 1.0 for TorchClinic and the
  single-batch rule; the fixed 1 % rule has precision 0.76–0.81.
* Redundancy: pair recall ≥ 0.999; 0–4 false redundant pairs per run for
  MLPs, 0 for the CNN.

### 5.5 Training stability (EXP-005)

| Detector | Recall | False-alarm runs | Median delay |
|---|---|---|---|
| Fixed thresholds | 50/60 | 10/20 | 0 steps |
| Adaptive (median/MAD) | **59/60** | **0/20** | 1 step |

The fixed rule misses all layer-scale anomalies (`layer_grad_scale`) and
alarms on deep normal runs. The adaptive detector is slower on slow
failures: 14 steps for high LR and 29 steps for stagnation, against 0 and 4
for fixed thresholds. Exact one-sided 95 % lower bound on adaptive recall:
0.92.

### 5.6 Evidence levels — DCE (EXP-006, H5)

Precision of findings by level: strong 0.89 (n=61), moderate 0.60 (n=5),
weak 0.33 (n=3), insufficient — (n=0). The order is as predicted, but only
the strong level has a usable sample size.

### 5.7 Do recommendations help? (EXP-009, H6, CEA, OPR)

Interventions were applied to copies of trained models, 3 seeds each.
"Effective" means a target gain ≥ 5 % with an accuracy drop ≤ 0.5 pp.

| Model | Intervention | Recommended | Gain (mean ± CI) | Verdict |
|---|---|---|---|---|
| CNN | bf16 / fp16 autocast | yes | 52 % / 47 % latency | effective 3/3, 3/3 |
| MLP | bf16 / fp16 autocast | yes | 45 % / 44 % latency | effective 3/3, 3/3 |
| MLP | batch × 4 | yes | +58 % throughput | effective 3/3 |
| copy/transfer model | remove copies and transfers | yes | 50 % latency | effective 3/3 |
| unstable MLP | gradient clipping | yes | accuracy 9.8 % → 11.6 % (+18.5 % relative) | effective 3/3, but both near chance |
| Transformer | activation checkpointing | yes | 77 % train peak memory | effective 3/3 |
| CNN | channels_last alone | 2 of 3 seeds | 9.7 % latency | effective 3/3 (missed in 1 seed) |
| CNN | batch × 4 | no | −5.2 % throughput | harmful or ineffective |
| MLP | CEA pruning and its 3 controls | no | −9.0 % to −9.7 % latency (mean) | harmful 8/12, ineffective 4/12 |

* **H6 is supported.** Every recommended intervention was effective
  (26/26 runs). One of them is weak: gradient clipping on the diverging MLP
  meets the ≥ 5 % rule only as a relative gain; accuracy stays close to
  chance (10 classes) with or without it. The two harmful interventions (CNN batch × 4 and pruning)
  were *not* recommended. One effective change was missed once: channels_last
  alone on the CNN was recommended in 2 of 3 seeds.
* **CEA.** CEA removed 2–15 units of the MLP with ≤ 0.02 pp accuracy change,
  so the units it marks as removable really are removable. But removing the
  same number of random units or the least active units also leaves accuracy
  unchanged, and every variant made latency 3–19 % *worse*. A plausible cause
  (not tested) is that the new layer widths are no longer multiples of 8.
  TorchClinic did not recommend pruning in any of these runs. At this scale
  the experiment cannot tell CEA from its controls.
* **OPR (H7).** With 2–3 measurable recommendations per model, OPR produced the
  same order as benefit-only ordering in every case (Kendall τ −0.82 for
  both on the MLP; +0.82 for both on the CNN in 2 seeds, undefined in the
  third). Ablation: dropping evidence changes the order in 3 of 9
  recommendation lists and dropping risk/effort in 5 of 9, but the top item
  never changed. H7 cannot be confirmed with
  this data.

### 5.8 Overhead (EXP-008, H8)

Median forward-time overhead relative to no instrumentation:

| Model | Layer timer | Timer, sync per layer | Census | Activation hooks | Train monitor (every step) |
|---|---|---|---|---|---|
| MLP (0.08 ms) | +186 % | +300 % | +179 % | +1 480 % | +77 % |
| LSTM | +11 % | +25 % | +30 % | +143 % | +93 % |
| ResNet-18 | +36 % | +131 % | +46 % | +720 % | +98 % |
| MobileNetV3-S | +270 % | +403 % | +262 % | +1 637 % | +181 % |
| Transformer | +5 % | +38 % | +1 % | +406 % | +34 % |

Overhead is a roughly fixed per-module cost, so it is large for tiny or
many-module models and small for heavy ones. Per-layer exclusive times summed
exactly to the root time in every model (`sum_excl_over_root` = 1). A full
analysis took 0.38–2.8 s per model.

### 5.9 Defect found after the final runs, and re-run

The structural rule `unused_module` flagged `encoder.layers` of the
Transformer. `nn.ModuleList` is never called itself, and built-in modules
such as `nn.MultiheadAttention` and the Transformer fast path read their
children's weights without calling them. The false item appeared in the
EXP-001 Transformer report and as the top item of the EXP-009 Transformer
recommendation list. The rule was fixed (a module is unused only if neither
it nor any descendant ran, and children of fused built-ins are not judged)
with a regression test. With the maintainer's approval EXP-001 and EXP-009
were re-run on 2026-12-09 (GPU free of other processes), followed by EXP-006,
EXP-007 and the tables; all numbers in this report come from these re-runs.
The false item no longer appears; the Transformer's top recommendation is now
activation checkpointing, which EXP-009 measured as effective (−77 % train
peak memory). The superseded runs are kept in `results/raw`.

## 6. Limitations

* **Hook attribution.** Work done outside module boundaries goes to the parent module's exclusive time.
* **Opaque ops.** Fused or opaque ops are census-unsupported.
* **Roofline floors.** These are lower bounds against measured peaks of a single device.
* **Evidence levels.** They reflect measurement stability, not systematic error.
* **Utilisation depends on the input distribution.** Results hold only for data that represent the deployment workload.
* **Hardware coverage.** Development and experiments use one unified-memory device (GB10). Results on discrete GPUs remain to be validated.
* **Small models.** The models are small (0.1–11 M parameters, 0.07–6 ms). Overhead percentages and the pruning results would differ on large models.
* **EXP-003 ground truth.** The 10 % ablation-saving threshold marks many ordinary blocks of uniform models as bottlenecks, which caps every method's recall (§5.3).
* **Few measurable recommendations.** OPR and DCE (below the strong level) were evaluated on 2–5 items per group; the data cannot support conclusions about them.
* **EXP-010 CPU run.** Another researcher's GPU process was present during part of the CPU reproducibility run. It is a CPU-only experiment and is kept as final, but its CPU timings may include that interference.

## 7. Conclusion

On one unified-memory GPU and seven small models, TorchClinic's measurement
layer was reproducible (identical FLOPs/params across seeds, 112/112
conditions without errors) and agreed with existing counters. Two of the
statistical components did what they were designed to do: the utilisation
rule made no false dead-unit claim and abstained when samples were too few,
and the adaptive stability detector found 59/60 anomalies with no false
alarms where fixed thresholds raised them in half the normal runs. Every
recommendation it made was effective when applied (26/26), and it did not
recommend the two changes that turned out harmful.

The bottleneck algorithm (MMBD) is precise (0.88) and tied for the best
top-1, but did **not** beat simple baselines on F1. Compute-bound blocks are
often typed as memory-bound. CEA and OPR could not be distinguished from
their baselines at this scale. These are the parts to improve and re-test,
on larger models and on discrete GPUs.
