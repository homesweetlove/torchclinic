# Pre-registration: v2 confirmatory round (EXP-011 to EXP-014)

Written on 2026-12-09, **before any data of these experiments existed**. The configs listed at the end
are frozen; their SHA-256 hashes are recorded below and every raw run also stores
`source_manifest.json`, so any later change is visible. Results of this round are reported whatever
they are, including negative ones.

## Why a second round

The v1 round (EXP-000 to EXP-010, `docs/technical_report.md`) has known weaknesses:

1. The EXP-003 ground truth ("ablation saves >= 10 %") counts ordinary blocks of shallow, uniform
   networks as bottlenecks, which caps every method's recall.
2. EXP-009 used 3 seeds. The 26/26 effective runs give a Clopper-Pearson 95% lower bound of 0.87 only
   when runs are pooled; they come from 9 distinct (model, intervention) cells, and with cells as the
   unit the one-sided 95% bound is about 0.72.
3. All models were 0.1-11 M parameters.
4. The McNemar test promised by the v1 protocol was computed but not reported, and no correction
   for multiple comparisons was applied.
5. The CUDA unit tests were not re-run after the last code change.

This round addresses 1-5 on the same device. It does **not** address single-device generality
(only one GB10 is available) or independent replication.

## What is frozen

* All TorchClinic algorithms and thresholds (MMBD tau = 0.10, CI rule, type thresholds; DCE levels;
  CEA rules; OPR weights; recommendation rules) are exactly the v1 code. No parameter is tuned on v2 data.
* Verdict rule for interventions (v1): effective = target metric improves >= 5 % and accuracy drop
  <= 0.5 pp; harmful = accuracy drop > 0.5 pp or target metric worse by > 5 %; otherwise ineffective.

## EXP-011: bottleneck detection, confirmatory split

* **Data**: 200 new scenarios, seeds 9000-9199. Conditions not used before: L in {8,12,16,24},
  D in {640,1280,2560}, B in {48,192,384}, Linear+RMSNorm+SiLU normal blocks, new severities,
  0-3 injected blocks. Ablation latency = median of 5 x 60 runs (v1: 3 x 60).
* **Primary ground truth (relative)**: block i is a bottleneck iff s_i >= 0.10 and s_i >= 2.0 x median_j s_j
  (s = relative latency saving when the block is replaced by identity).
  Secondary: the v1 absolute definition (s_i >= 0.10). Sensitivity: factor 1.5 and 3.0.
* **H1'**: MMBD F1 >= F1 of traffic-only, FLOPs-only and params-only. Supported for a baseline when the
  95% paired scenario-bootstrap CI of F1(MMBD) - F1(baseline) has lower bound >= 0.
* **H1''**: MMBD top-1 accuracy > FLOPs-only and params-only: exact McNemar test, Holm-adjusted over all
  6 baselines, p < 0.05.
* **H2'**: MMBD type accuracy on true injected bottlenecks >= 0.7; reported with a Clopper-Pearson 95% interval;
  supported if the point estimate >= 0.7 and the interval lower bound > 0.5.
* Also reported (no hypothesis): DCE precision by evidence level with Clopper-Pearson intervals; all
  methods under all ground-truth variants.

## EXP-012: recommendation validation, more seeds and larger models

* **Data**: seeds 100-119 (20, none used before) for MLP-MNIST, SmallCNN-CIFAR10, TinyTransformer,
  unstable MLP, copy/transfer network; seeds 100-109 additionally for ResNet-50-CIFAR10 (2 epochs) and a
  12-layer d=768 Transformer.
* **H6'**: over all (seed, model, intervention) cells where TorchClinic recommended the intervention and a
  verdict exists, the Clopper-Pearson 95% lower bound of P(effective) is >= 0.8.
* **H6''**: CEA pruning has a smaller accuracy drop than random and lowest-activity pruning of the same
  number of units: Wilcoxon signed-rank paired over seeds, Holm-adjusted over the 2 comparisons, p < 0.05.
* Also reported: outcome of interventions that were *not* recommended (to see whether recommendations
  discriminate, not only whether they work).

## EXP-013 / EXP-014: larger models

* Models: ResNet-50 (224 px), ViT-B/16 (224 px), Transformer d=768 x 12 (seq 256), UNet width 64 (128 px);
  3 seeds; random initialisation, no downloads.
* **EXP-013**: analysis completes with zero stage errors for every model and seed; FLOP counts identical
  across seeds; P50 latency CV across seeds < 10 %.
* **EXP-014** (descriptive): relative overhead of each component; hypothesis that the layer-timer overhead is
  lower than on the EXP-008 models.

## Statistics and exclusions

* Units: scenario (EXP-011), seed (EXP-012/013/014). Bootstrap 2000 resamples, seed 0.
* A run during which another GPU compute process appeared is marked `contended` and excluded; it is re-run
  only after the user's approval. No other exclusions.
* Interpretation: a hypothesis is "supported" only by the rule written above; otherwise it is reported as
  not supported, with the effect size.

## Notes written before the final runs

* The first CPU code-path check (`scripts/smoke_v2.sh`, exploratory, `results/exploratory/EXP-011/...d00ace`)
  generated confirm-split scenarios 9000-9002 on CPU (where transfer blocks are disabled, so the
  scenarios differ from the GPU ones). Only the progress lines and pass/fail were seen; nothing was tuned. Quick mode was then changed to use
  seeds outside every split (900000 + base), and these three seeds stay in the confirm split.

## Amendment A1 (2026-12-11, before any v2 data)

Written while the v2 runs were still waiting for the GPU; no EXP-011 to EXP-014 data existed.
A line-by-line code review found the defects below. They were fixed, each with a regression
test in `tests/unit/test_review_fixes.py` that fails on the previous code. Hypotheses, decision
rules, seeds, splits, models and statistics are unchanged.

Experiment code:

* `exp009_recommendations.py`: the ResNet-50 analysis ran with `trials=False`, so the precision,
  layout and batch recommendations that the three ResNet-50 interventions are matched against
  could never be produced (every cell would have been "not recommended"). It now runs with trials,
  as the v1 CNN does.

Library (`src/torchclinic`):

* activation: the unit axis follows the producing layer (convolution: dim 1; linear/recurrent:
  last dim), matched by output shape. Before, a ReLU after Conv1d/Conv3d and a Linear on
  `N,H,W,C` tensors used the wrong axis, and RNN outputs with `batch_first=False` counted time
  steps as samples. A module called several times per forward (torchvision ResNet's shared
  `relu`) now counts its samples and one batch once per forward; before they were counted once
  per call, which halved the rule-of-three bound and the Fisher-z sample size.
* structure: data-flow edges are no longer matched through the memory address of an output that
  was already freed (spurious edges, e.g. in the transformer models), and edges whose tensor was
  changed in place between two modules are excluded from the `consecutive_linear` and
  `bias_before_batchnorm` rules.
* census: source and destination of `aten::_copy_from` were swapped (a cross-device copy was
  counted as a same-device copy). Not used on CUDA, which copies through `copy_`/`_to_copy`.
* `ModelStateGuard` also restores buffers; `extra_batches` of multi-input models are passed whole;
  `batch_scaling` no longer fails when the memory stage failed; the batch-headroom
  recommendation needs an estimate larger than the analysed batch; the explosion text names the
  detector that fired; `classify` returns "unknown" for invalid peaks and uses an explicit
  `async` flag for host-bound typing (identical result for measured CUDA and CPU peaks);
  `LayerTimer` keeps modules first reached in a later iteration; `AnalysisConfig` requires
  `iterations >= 2`; the training monitor records only the current step's loss and handles frozen
  models and `warmup_steps <= 1`; non-finite values are skipped in report charts.

Effect on the pre-registered analyses, checked by running the old and new code on CPU over
mlp, cnn, resnet18, lstm, transformer, unet, resnet50 and vit_b_16 (structure candidates, census
totals, activation statistics, recommendations):

* EXP-011 (H1', H1'', H2'): no change. The scenario networks call each module once with fixed
  control flow, use measured device peaks, and the census and bottleneck typing paths give
  identical numbers.
* EXP-012 (H6', H6''): the MLP pruning path is unchanged (identical activation statistics and
  edges). The ResNet-50 cells change as described above (now able to be recommended).
* EXP-013 / EXP-014 (descriptive): ResNet activation statistics change for the shared `relu`
  (samples per layer halved, fewer redundant units; with few samples the redundancy test no
  longer runs). Transformer / ViT data-flow edge lists lose spurious edges. Overhead numbers
  include the activation-hook change (one shape lookup per hooked call).

Not changed, reported as limitations: the Fisher-z redundancy test does not use the design-effect
sample size, and fixed-threshold explosion events still trigger the stability recommendation.

Hashes replaced by this amendment: `exp009_recommendations.py`
94e2183159e41bdf12294a3041f0ee828b9ead13d50ced0529a5430a835b7cbc and `src/torchclinic/**/*.py`
e9d9715f5c5309a792f7722fdbcf27d6d63a1048cb5553716a4b0cace861493e.

## Frozen files (SHA-256, after amendment A1)

```
cd27c82004e47907cc0e1ff00414e39d159ec3256515698eaba1fc4797519d7d  experiments/configs/exp011_bottleneck_confirm.yaml
cede3fbb8ad14d89751f6f6f958646639a138af18af6ad3e9764aaacbe3300e2  experiments/configs/exp012_recommendations_v2.yaml
63b4271c4f8b6a131603c9f522339cf1059ee03188a2d26b4da1c7ff90606b6d  experiments/configs/exp013_baseline_large.yaml
c3ae05c278f5a44e14b72a18e0078d469596b970f6301c614af4503a912ddf59  experiments/configs/exp014_overhead_large.yaml
7e89f8c31bbc644f94c6ae9a26e688cdf99c6ea9dbb07e6645fa932a01a8cb1d  experiments/bottleneck/exp003_bottleneck.py
5a5adabc74bb54121197cddc85cac8eaa9cb6293cb262542c98571fba4caeb92  experiments/algorithms/exp009_recommendations.py
6b12f20759db9c092d99f1eb8f13a7d33fd2afde8aeb5a7d456137a114ffd1e6  experiments/baseline/exp001_baseline.py
621332d65b0bd21e4963f77a19b073ac4663fbeb354083cb64448307d9b96c7d  experiments/profiling/exp008_overhead.py
6b6cb8feb0ea26841ceffd2aa4a7aae68a364598c9f5f1e046bdd9d7cc836390  experiments/common/evalbn.py
cf3d776dd8fe68f9c19e45b139d6702848f9cb53a7444e43887d908db5201e6c  experiments/common/models.py
14389eafdbacfb85950cb580aa55f8176d1b08726e03e6591223728ca664211a  experiments/analysis/make_results_v2.py
11a3bcf07f89d01e707de85326a96198f891c3f40e4fa371cf279557760505e4  scripts/run_v2.sh
c1008e7cc7847f629512b01e8f876851d67bc93cda88e257ee10f5fa0a7b1a1c  src/torchclinic/**/*.py (sha256 of the sorted per-file sha256 list)
```
