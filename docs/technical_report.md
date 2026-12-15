# TorchClinic: measurement-based diagnostics for PyTorch models — technical report (draft)

> **Name.** The project was developed and evaluated as *ModelDoctor* and renamed
> to TorchClinic before release (the PyPI name was taken). Stored raw data and
> derived tables label the tool `modeldoctor`; it is the same code.
>
> **Status (2026-12-15).** Three rounds of experiments. Round 1 (EXP-001 to
> EXP-010, §5.1–5.9) was exploratory-then-final; rounds 2 and 3 (EXP-011 to
> EXP-017, §5.10–5.11) were pre-registered before any of their data existed
> ([preregistration_v2.md](preregistration_v2.md),
> [preregistration_v3.md](preregistration_v3.md), with SHA-256-frozen code and
> configs). Every number below comes from a table in `results/tables`, rebuilt
> by `experiments/analysis/make_results*.py` from `results/raw`. Exploratory and
> contended runs are not used. One device only (NVIDIA GB10, unified memory);
> see §6.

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

### 5.1 Summary against the hypotheses (round 1)

Round 1 used the v1 ground truth and small models; several verdicts were revisited in rounds 2 and 3 (§5.10, §5.11), whose results supersede the round-1 numbers where they overlap.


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
* **Top-1, paired (McNemar exact test, Holm-adjusted over the 6 comparisons;
  this test was in the protocol but missing from the first version of this
  report).** On the 49 scenarios with a true bottleneck, MMBD's top-1 is
  better than FLOPs-only (MMBD-only correct 16, baseline-only 3; p = 0.0044,
  Holm 0.022) and params-only (22 vs 3; p = 0.00016, Holm 0.0009). It does
  not differ from single-iteration time (5 vs 1; Holm 0.88), traffic-only
  (8 vs 3; Holm 0.88), the time+FLOPs composite (2 vs 0; Holm 1.0) or mean
  time without CI (identical; Holm 1.0). Table:
  `results/tables/exp006_mcnemar_top1`. No other v1 comparison in this
  report is corrected for multiple testing; the v2 round
  ([preregistration_v2.md](preregistration_v2.md)) applies Holm throughout.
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

### 5.10 Round 2 (pre-registered, EXP-011 to EXP-014, 2026-12-14)

Round 2 fixed the round-1 ground-truth problem (ordinary blocks of uniform
networks counted as bottlenecks), added seeds and moved to 25–90 M parameter
models. All four runs were uncontended.

| ID | Claim | Result | Verdict |
|---|---|---|---|
| H1' | MMBD F1 ≥ traffic-, FLOPs-, params-only (paired bootstrap, 200 new scenarios) | F1 0.800; differences +0.14 [0.09, 0.19], +0.43 [0.37, 0.49], +0.43 [0.37, 0.49] | Supported |
| H1'' | MMBD top-1 > FLOPs-only and params-only (McNemar, Holm over 6) | 0.942 vs 0.813 (p_holm 0.004) and 0.604 (p_holm 3e-11) | Supported |
| H2' | Type accuracy ≥ 0.7, CP lower bound > 0.5 | 164/205 = 0.80 [0.74, 0.85] | Supported |
| H6' | P(effective \| recommended) CP lower bound ≥ 0.8 | 210/221 = 0.95 [0.91, 0.97] | Supported |
| H6'' | CEA pruning drops less accuracy than random **and** lowest-activity pruning | vs random p_holm 0.047; vs lowest-activity p_holm 0.94 | Half supported |

Caveats that motivated round 3:

* **MMBD ≈ time ranking.** Against a plain mean-time ranking MMBD had the same
  top-1 (0.942, identical cases) and a similar F1 (0.800 vs 0.773). The
  supported H1' says that *time* beats static metrics, not that MMBD's
  statistics add much.
* **Compute typing.** Blocks injected as "compute" were typed correctly in 0 %,
  0 % and 86 % of cases at batch 48, 192 and 384 (exploratory re-analysis,
  `exp011_posthoc_regime_by_batch`). An analytic roofline check showed that at
  small batch these blocks are not compute-bound on this device; scored against
  the physical regime, accuracy was 111/111. The design label, not MMBD, was
  wrong.
* **H6' is inflated by measured trials.** Recommendations backed by the tool's
  own trial runs (AMP, channels-last, larger batch) were effective in 148/150
  cells; rule-based ones in 62/71 = 0.87 [0.77, 0.94]
  (`exp012_posthoc_trial_vs_rule`). H6' also measures only P(effective |
  recommended), not whether the rules discriminate.
* **Pruning effects are tiny** (mean accuracy drop 0.0015 pp for CEA vs 0.0355 pp random).
* **Overhead on large models.** Layer timing cost ≤ 1.2 % on ResNet-50, ViT-B/16,
  a 12-layer Transformer and a UNet (EXP-014, vs 5–270 % on round-1 models), but
  activation hooks still cost 1.9× (Transformer) to 6.4× (ResNet-50).
* **Attention FLOPs** were not counted by the census (fused SDPA / MHA ops).

### 5.11 Round 3 (pre-registered, EXP-015 to EXP-017, 2026-12-15)

Before round 3 the census was extended to count attention FLOPs (fused
multi-head attention equals the decomposed computation exactly; ViT-B/16 35.1
GFLOPs, ResNet-50 8.18 GFLOPs at batch 1) and norms/pooling/data movement, so
no op of the evaluated models is left unsupported.

| ID | Claim | Result | Verdict |
|---|---|---|---|
| H2v3 | Type accuracy on true, physically unambiguous injected bottlenecks ≥ 0.8 (CP lower ≥ 0.7) **and** every kind's CP lower bound > 0.5 | 226/228 = 0.991 [0.969, 0.999]; compute 45/45, memory 70/70, copy 67/67, transfer 35/35, loop 9/11 [0.48, 0.98] | **Not supported** (loop lower bound 0.48) |
| H3 | Precision(MMBD) − precision(time ranking without CI) > 0 | +0.029 [0.011, 0.049]; recall equal (0.956) | Supported |
| H4 | Real architectures: recall on injections with saving ≥ 10 % (excl. host_sync) ≥ 0.8, CP lower ≥ 0.7 | 55/61 = 0.902 [0.798, 0.963] | Supported |
| H4b | Flag rate on injections with saving < 3 %: CP upper ≤ 0.2 | 0/197, upper 0.019 | Supported |
| H5 | Type accuracy of detected true injections ≥ 0.7, CP lower > 0.5 | 52/52 = 1.0 [0.932, 1] | Supported |
| H7 | Rule-based recommendations discriminate: pooled balanced accuracy, bootstrap lower > 0.5 | 0.660 [0.576, 0.743] | Supported |
| H7b | P(effective \| recommended) CP lower ≥ 0.7 | 50/77 = 0.649 [0.532, 0.755] | **Not supported** |

**EXP-015 (typing, 150 synthetic scenarios).** With batch sizes at which
compute blocks are compute-bound by a factor of 3, all compute, memory, copy
and transfer bottlenecks were typed correctly; two Python-loop blocks were
typed as compute. H2v3 fails only because 11 loop blocks became true
bottlenecks, too few for the per-kind bound (10/11 would have passed); we
report it as not supported. MMBD's precision was 0.777: of its 68 false
positives, 24 were weak injections below the ground-truth threshold and 44 were
ordinary blocks, 42 of them in 8-block networks, where an ordinary block
naturally takes ~12 % of the time and crosses the fixed τ = 0.10 (median share
of those blocks 0.109).

**EXP-016 (real architectures, 8 models × 25 scenarios, 404 injections).**
ResNet-50, ConvNeXt-T, MobileNetV3-L, EfficientNet-B0, Swin-T, ViT-B/16, a
d768×12 Transformer and a UNet, each with 1–3 removable anti-patterns
(`.item()` syncs, Python loops, layout copies, unfused element-wise chains,
host round trips, redundant compute) wrapped around real leaf modules.

| Method | Recall, saving ≥ 10 % (n = 61) | Flag rate, saving < 3 % (n = 197) |
|---|---|---|
| MMBD | 0.902 | 0 |
| Mean time share, no CI | 0.869 | 0 |
| Single-iteration time | 0.738 | 0 |
| Time top-3 | 0.934 | 0.020 |
| Traffic top-3 | 0.541 | 0.107 |
| FLOPs top-3 / params top-3 | 0 / 0 | 0 / 0 |

Only 61 of 404 injections (15 %) saved ≥ 10 % of end-to-end time, 28 of them
host round trips; most injected anti-patterns cost a few percent in these
models. No `.item()` sync became a true bottleneck, so the known blind spot
(its cost lands outside the module's time window) could not be tested.
Static rankings (FLOPs, parameters) found none of the runtime problems.

The first EXP-016 run stopped after 150 scenarios on an experiment-code bug:
`nn.TransformerEncoderLayer` in eval mode takes a fused fast path that reads its
children's weights directly, which broke the injection wrapper. PyTorch turns
that path off whenever a forward hook is attached, so the profiler and the
hook-free ground truth timed different code. Under amendment A1-v3 (written
after the partial data had been seen; hypotheses, thresholds, models and seeds
unchanged) the fast path is switched off for models containing such layers,
and only the two models that had not run were run with their original seeds;
the analysis merges both runs. The six completed models contain no such layer.

**EXP-017 (recommendation discrimination, 3 families × 40 cells).** Each
intervention was applied in every cell, recommended or not; trial runs were
disabled so only the rules were tested.

| Family | Sensitivity | Specificity | Precision | Balanced accuracy |
|---|---|---|---|---|
| Activation checkpointing (peak memory) | 0.68 | 1.00 | 17/17 | 0.84 |
| Remove copy / transfer block (latency) | 0.82 | 0.83 | 23/25 | 0.83 |
| Gradient clipping (test accuracy) | 1.00 | 0.17 | 10/35 | 0.58 |

The clipping rule fires from learning rate 0.05 upward, but clipping helped
only at 0.2–0.8 (accuracy ~10 % → ~90 %); below that training was already
stable, above it training diverged even with clipping. This rule alone causes
H7b to fail; without it precision is 40/42 (post hoc). The checkpointing rule
is conservative (8 missed cells with 10–50 % savings), and the data-movement
rule misses copies costing 5–10 %, below the detector's 10 % threshold. Three
checkpointing cells recorded a negative peak memory (baseline taken before the
previous model was fully freed); excluding them gives the same conclusions
(balanced accuracy 0.663, precision 0.64 [0.52, 0.75]).

## 6. Limitations

* **Hook attribution.** Work done outside module boundaries goes to the parent module's exclusive time.
* **Opaque ops.** Fused or opaque ops are census-unsupported.
* **Roofline floors.** These are lower bounds against measured peaks of a single device.
* **Evidence levels.** They reflect measurement stability, not systematic error.
* **Utilisation depends on the input distribution.** Results hold only for data that represent the deployment workload.
* **Hardware coverage.** Development and experiments use one unified-memory device (GB10). Results on discrete GPUs remain to be validated.
* **Small models (round 1).** Round-1 models are small (0.1–11 M parameters, 0.07–6 ms). Rounds 2–3 add 5–90 M parameter models (ResNet-50, ConvNeXt-T, Swin-T, ViT-B/16, a 12-layer Transformer, UNet); the pruning results were measured on small models only.
* **EXP-003 ground truth.** The 10 % ablation-saving threshold marks many ordinary blocks of uniform models as bottlenecks, which caps every method's recall (§5.3).
* **Few measurable recommendations.** OPR and DCE (below the strong level) were evaluated on 2–5 items per group; the data cannot support conclusions about them.
* **EXP-010 CPU run.** Another researcher's GPU process was present during part of the CPU reproducibility run. It is a CPU-only experiment and is kept as final, but its CPU timings may include that interference.
* **Multiple comparisons.** Apart from the McNemar table in §5.3, v1 comparisons are not corrected for multiple testing.
* **EXP-009 config text.** `exp009_recommendations.yaml` lists "ResNet18-CIFAR10 (short training)" among the trained models, but the code trained MLP-MNIST, SmallCNN-CIFAR10 and a TinyTransformer (plus the unstable MLP and the copy/transfer network); no ResNet was used in EXP-009. The numbers in §5.7 are for the models the code ran.
* **Single developer.** The tool, the baselines and the evaluation were written by the same team; there is no independent replication.

* **Fixed bottleneck threshold.** τ = 0.10 is absolute; in networks with few blocks an ordinary block exceeds it (EXP-015: 44 false positives in 8-block networks). A threshold relative to the other blocks is planned.
* **Fused paths are invisible to hooks.** Attaching a forward hook disables PyTorch's fused Transformer fast path, so for such models TorchClinic profiles the unfused path, not the one used in deployment (§5.11).
* **Injected anti-patterns were mostly small in real models.** Only 61 of 404 EXP-016 injections were true bottlenecks, about half of them host round trips; per-kind and per-model samples are small.
* **Gradient-clipping rule over-fires** (EXP-017 specificity 0.17). Recommendations backed by trial runs are reliable (148/150); rule-only recommendations are reliable for checkpointing and data movement but not for clipping.
* **Rounds 2–3 amendments.** Round 2 had amendment A1 (code fixes before any v2 data); round 3 had A1-v3 (EXP-016 resumed after an experiment-code bug, after partial data had been seen). Both are documented in the pre-registrations.

## 7. Conclusion

On one unified-memory GPU, TorchClinic's measurement layer was reproducible
and agreed with existing counters, and its statistical utilisation and
stability rules did what they were designed to do (round 1).

The pre-registered rounds sharpen the picture of the bottleneck algorithm.
Time-based detection clearly beats static metrics (FLOPs, parameters,
traffic): on real architectures FLOPs and parameter rankings found none of the
injected runtime problems, while on eight real models MMBD found 90 % of injected
anti-patterns that cost ≥ 10 % of end-to-end time, with no false flags on
harmless ones, and typed every one it found correctly. On synthetic scenarios
whose labels match the physical regime it typed 99 % of bottlenecks
correctly; the low round-1/2 compute accuracy came from mislabelled
scenarios. MMBD's confidence-interval rule adds only a small precision gain
(+3 pp) over a plain time ranking, and its fixed threshold over-flags blocks
in small networks.

Recommendations backed by the tool's own measured trials were almost always
effective. Rule-only recommendations discriminate better than chance overall;
the checkpointing and data-movement rules are precise, but the
gradient-clipping rule fires far too often and must be revised before its
advice can be trusted. All results are from one device; discrete GPUs remain
to be tested.
