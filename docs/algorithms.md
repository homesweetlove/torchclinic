# TorchClinic algorithms

This document defines the four algorithms that TorchClinic adds on top of
plain measurement. Each section gives the definition, inputs, pseudocode,
complexity, the assumptions it relies on, and the experiment that validates it.
The source of truth is the code in `src/torchclinic/algorithms/`. If this text
and the code disagree, the code is correct and this document is out of date.

Notation:

* L is the number of modules timed.
* N is the number of timed iterations.
* B is the number of bootstrap replicates (`AnalysisConfig.bootstrap`, default 500).
* t_l is the exclusive device time of module l: its own time, not counting time already attributed to its timed children.

---

## 1. Multi-Metric Bottleneck Detection (MMBD)

`torchclinic.algorithms.bottleneck.detect / classify`

**Question.** Which modules really dominate step time, and why: arithmetic,
memory traffic, copies, host-to-device transfers, or launch/host overhead?

**Inputs.**

* Per-iteration exclusive-time **shares** s_{i,l} = t_{i,l} / Σ_l t_{i,l}. These come from CUDA events with one synchronisation per iteration (`LayerTimer`), or from host timers on CPU.
* Host-side exclusive time per module.
* An operator census per module (`OpCensus`). It records FLOPs (matmul/conv plus pointwise ops), bytes read and written, bytes copied on the same device, and bytes moved across devices.
* *Measured* device peaks (`profilers/device.py`): dense matmul FLOP/s, copy bandwidth, and H2D bandwidth.

**Location.**

```
boots[b, l] = mean_i s[idx_b(i), l]      # moving-block bootstrap, block = round(N^(1/3))
CI_l        = percentile(boots[:, l], [2.5, 97.5])
flagged(l)  = CI_l.low >= tau             # tau = AnalysisConfig.bottleneck_share (0.10)
p_topk(l)   = P_b[l in top-k of boots[b]]
```

Iterations are serially correlated (clocks, allocator state, other tenants), so
the bootstrap resamples contiguous blocks rather than single iterations.

**Type (roofline floors).**

```
floor_compute  = FLOPs / peak_flops
floor_memory   = (bytes_read + bytes_written) / peak_bw
floor_transfer = cross_device_bytes / h2d_bw
floor_copy     = 2 * copy_bytes / peak_bw
kind      = argmax floor
explained = floor[kind] / t
if cross_device_bytes > 0 and floor_transfer >= 0.3 * floor[kind]:  kind = transfer
elif 2 * copy_bytes >= 0.5 * traffic:                                kind = copy
host_bound = host_time >= 0.7 * t   (asynchronous devices only)
if kind != transfer and (explained < 0.3 or (host_bound and explained < 0.7)):
    kind = overhead
```

A module whose timing CV is above 0.3 is marked `unstable`. If the census
failed, the type is reported as `unknown` rather than guessed.

**Complexity.** Detection costs O(B·N·L) for the bootstrap plus O(L) for
classification. Collecting the shares costs one CUDA event pair per module per
iteration and **one** synchronisation per iteration. The census needs a single
extra forward pass under a `TorchDispatchMode`.

**Assumptions and limitations.**

* Exclusive time is attributed to module boundaries. Work inside a module's own `forward` that is not in a child module is counted as that module's exclusive time.
* Roofline floors are lower bounds. A kernel can reach neither floor, for example a poorly tiled GEMM, and this shows up as a small `explained` value.
* Fused or opaque kernels (custom CUDA extensions, `torch.compile` graphs) are census-unsupported. They are listed in `unsupported_ops`, and their type becomes `unknown` or `overhead`.
* The `overhead` type is a residual category. It means "not explained by arithmetic or traffic", not "proven to be launch overhead".

**Validation.**

* EXP-003 tests detection on synthetic models with ground truth from ablation. Each injected block is replaced by identity, and the saving is measured.
* EXP-006 compares MMBD against single-metric rankings (FLOPs, params, traffic, single-iteration time, mean time without CI, and a time+FLOPs composite) on the *validation* split.
* EXP-007 ablates timing, the bootstrap, repeats, and the host/memory type rules.

---

## 2. Compute Efficiency Analysis (CEA)

`torchclinic.algorithms.efficiency.analyze_efficiency`

**Question.** Where is measured time spent on units (neurons or channels) whose
outputs carry no information?

**Activation statistics** (`analyzers/activation.py`) are streaming and
collected over many batches. For each unit the analyzer records the rate of
exact zeros (or saturation, depending on the activation family), mean,
variance, and pairwise correlation on a reservoir.

* **Dead unit** (ReLU family). The unit was never non-zero in n samples. An unseen event is ruled out at rate ≥ 1e-3 using the *rule of three*, applied to the effective sample size: n_eff = n / deff. Here deff is the Kish design effect estimated from between-batch variance of the per-unit rate, `deff = median_u var_b(rate_u) / (p(1-p)/s_b)`, clipped at ≥ 1. The test is `3 / n_eff < dead_rate_bound`; if n_eff is too small the unit is reported as **insufficient evidence**. Reason: samples within a batch, or from a class-sorted stream, are not independent. The design effect corrects the nominal n. It needs at least 5 batches and at least 3 partially active units; otherwise samples are assumed independent, and the report says so in the `independence_check` field. Positions inside one sample, such as the spatial positions of a conv feature map, are treated as fully correlated, which is the conservative choice.
* **Constant unit.** Std ≤ 1e-3 × the median std of the layer.
* **Redundant unit.** The lower Fisher-z bound of |r| is ≥ 0.98, with at least 30 samples.

**Group cost.**

```
group g = producer P -> activation A -> consumers C_1..C_m   (BatchNorm between P and A is included)
r_g      = removable_units(A) / units(A)
saving_g = r_g * (t_P + t_A + sum_i t_{C_i})      # estimate, labelled "estimated"
```

**Complexity.** Per batch, the cost is O(U) per layer for the moments and
O(R·U²) for correlation, where U is capped by `max_channels_for_similarity`
and R is the reservoir size.

**Assumptions and limitations.**

* Cost is assumed to be proportional to the channel count of the pruned dimension. This holds to first order for dense GEMM/conv, but not for memory- or launch-bound layers. The saving is therefore an *estimate*, and EXP-009 tests it by physically removing units in a copy and re-measuring.
* Dead or constant depends on the input distribution. EXP-004 tests input shift and class-sorted order.
* Low utilisation is never reported as "unnecessary" without the evidence check.

**Validation.**

* EXP-004 measures precision, recall and FPR for injected dead/constant/duplicate units against decoys, and compares to single-batch and fixed-1% rules. The validation split uses a different dataset, architecture and seeds from development.
* EXP-009 measures realised latency and accuracy after pruning, against random and lowest-activity pruning.

---

## 3. Diagnostic Confidence Estimation (DCE)

`torchclinic.algorithms.confidence`

TorchClinic does **not** output probabilities. It reports the *stability* of a
finding under resampling and maps that stability to an ordinal evidence level:

| level          | rule                                                        |
|----------------|-------------------------------------------------------------|
| `strong`       | stability ≥ 0.95, n ≥ 30, and independent metrics agree     |
| `moderate`     | stability ≥ 0.80 and n ≥ 10                                 |
| `weak`         | stability ≥ 0.50                                            |
| `insufficient` | otherwise (the finding goes to "needs verification")        |

How stability is defined depends on the finding:

* For a flagged bottleneck, it is the fraction of bootstrap replicates whose share is ≥ τ.
* For an unflagged layer, it is the bootstrap top-k probability.
* For activation findings, it is agreement across disjoint folds of batches.

**Validation (EXP-006).**

* Precision of findings per evidence level. The precision should be monotone in the level.
* A reliability diagram and ECE of stability against ground truth. These are reported to show whether stability can be read as a probability; this is not assumed.

**Limitations.** Stability measures *measurement noise only*. It says nothing
about systematic errors: a wrong roofline peak, attribution error from
asynchronous execution, or a workload that is not representative.

---

## 4. Optimization Priority Ranking (OPR)

`torchclinic.algorithms.priority.prioritize`

Each recommendation carries four values:

* benefit: a conservative fraction of time or memory, measured by a what-if trial when one exists
* effort: ordinal, 1 to 3
* risk: ordinal, 1 to 3
* evidence: an ordinal level from DCE

```
verified   = [r for r in recs if r.evidence != insufficient]
fronts     = non-dominated sorting of verified on (benefit↑, effort↓, risk↓, evidence↑)
order      = concat(sorted(front, by benefit desc) for front in fronts)
             + sorted(unverified, by benefit desc)      # shown as "needs verification"
```

There is deliberately no weighted sum: the weights would be arbitrary and would
hide trade-offs.

**Complexity.** O(R²) per front, where R is the number of recommendations (tens).

**Validation.**

* EXP-006 compares against benefit-only ranking, using EXP-009's realised gains, by Kendall τ and by whether harmful or no-gain items rank above helpful ones.
* EXP-007 removes the risk, effort and evidence axes one at a time.

**Limitations.** Effort and risk are coarse, rule-assigned ordinals. They are
not measured.

## 0.2 inference alert policy

The 0.1 equations above still define raw MMBD. Only the quick inference path qualifies alerts. Let L count observed non-root modules, including containers. For 2 ≤ L ≤ 10 use max(tau, 1.5 / L), otherwise tau. Require the lower share bound to meet this threshold and the mean exclusive time to exceed max(0, hooked median − plain median) / max(1,L). Suppress the container root when children ran. Retain raw flags and all ranks. Root-only models can still report a whole-model hotspot. The floor assumes uniform instrumentation cost and may miss real work. Dynamic paths affect L. A change from 10 to 11 participants is discontinuous. DCE still describes the raw measurement. CEA and OPR remain research heuristics. Quick reports suppress pruning recommendations, correlation and estimated speedups. See [paired evaluation](../benchmarks/README.md).
