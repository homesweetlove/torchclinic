# Pre-registration: v3 confirmatory round (EXP-015 to EXP-017)

Written on 2026-12-15, **before any GPU data of these experiments existed**. The files listed at the
end are frozen; their SHA-256 hashes are recorded below and every raw run also stores
`source_manifest.json`, so any later change is visible. Results are reported whatever they are,
including negative ones. v2 (`docs/preregistration_v2.md`) is complete and is not re-tested here.

## Why a third round

The v2 results (`results/tables/exp01[1-4]_*`) passed their pre-registered rules, but reading them
against the claims we want to make showed four gaps:

1. **Typing ground truth.** EXP-011 typed only 19/60 injected "compute" blocks as compute. An
   exploratory re-analysis (`exp011_posthoc_regime_by_batch`, below) shows why: at batch sizes 48 and
   192, and for 3 of the 22 blocks at 384, the "compute" blocks had an arithmetic intensity below the
   measured machine balance (84.8 FLOP/byte), so by the roofline definition the classifier
   implements they were memory-bound. Against the regime computed analytically from block shapes,
   111/111 true compute and memory blocks were typed correctly. The design label was the wrong
   ground truth; this has to be confirmed on new data, with compute blocks that are compute-bound
   by a clear margin.
2. **Synthetic networks only.** EXP-003/011 used stacks of identical blocks. Nothing shows that
   MMBD finds slow code inside real architectures.
3. **Recommendations did not have to discriminate.** In EXP-012 almost every cell was recommended,
   and the precision, layout and batch recommendations come from the analysis' own measured trials
   (`exp012_posthoc_trial_vs_rule`: trial-backed 148/150 effective, rule-based 62/71). Whether the
   rule-based recommendations fire where the intervention helps and stay quiet where it does not
   was never tested.
4. **What the CI rule adds.** MMBD's top-1 equals the plain time ranking (EXP-011: 0 discordant
   pairs). The only plausible advantage of the CI rule is fewer false flags; v2 showed precision
   0.688 vs 0.645 without a test.

Not addressed: other devices (one GB10 only), independent replication, training-time profiling.

## Code changes before this round (no v3 data existed)

* `profilers/census.py`: FLOPs for ops outside PyTorch's `flop_counter` registry.
  `_native_multi_head_attention` (the eval fast path of `nn.MultiheadAttention` /
  `TransformerEncoderLayer`) and the CPU flash-attention kernel get matmul FLOPs (projections,
  `QK^T`, `AV`); on a test model the fused and the decomposed (training-mode) paths give identical
  totals. Normalisation, reduction, softmax and pooling ops add 1 FLOP per input element to
  `flops_pointwise`; pure data movement (cat, embedding, index, pad) has 0 FLOPs. EXP-013 had listed
  `_native_multi_head_attention` x12, `native_layer_norm` x25, `cudnn_batch_norm` x53 and others as
  uncounted; ViT-B/16 and ResNet-50 now give 35.1 and 8.18 GFLOPs at 224 px, batch 1, matching
  published values, with no uncounted ops. Effect on MMBD typing: a small increase of the compute
  floor of blocks with normalisation (`flops_pointwise` is part of the compute floor).
* `experiments/bottleneck/exp003_bottleneck.py`: optional partial ablation (injected blocks + a few
  normal blocks, `ablation_normal_blocks`) and the `typing` split; the default behaviour is unchanged.
* `experiments/common/evalbn.py`: `truth_of` accepts partial ablation (NaN savings; the relative
  reference median then comes from the ablated normal blocks). v2 EXP-011 numbers recomputed with the
  new code are identical (F1, top-1, type accuracy under both ground truths).
* `experiments/common/models.py`: `convnext_tiny`, `swin_t`, `efficientnet_b0` builders.
* New: `exp016_real_models.py`, `exp017_rec_discrimination.py`, `make_results_v3.py`,
  `scripts/run_v3.sh`, `scripts/smoke_v3.sh`, three configs.

No MMBD threshold (tau = 0.10, CI rule, explained < 0.3 -> overhead, host-bound rule, copy/transfer
rules) and no recommendation rule was changed. Nothing was tuned on v2 or v3 outcomes.

## EXP-015: typing against the roofline regime (`exp015_typing_regime.yaml`)

* **Data**: 150 new synthetic scenarios, seeds 15000-15149: L in {8, 12}, D in {1536, 3072},
  B in {512, 2048} (2048 with probability 2/3, so that compute blocks can be compute-bound by a
  margin), Linear+RMSNorm+SiLU normal blocks, 1-3 injected blocks, severities unseen before.
  Ablation of the injected blocks and 3 reference normal blocks, median of 3 x 50 runs.
* **Bottleneck ground truth**: injected block with s >= 0.10 and s >= 2 x the median saving of the
  ablated normal blocks. Normal blocks are identical, so they are negatives by construction.
* **Type ground truth**: design label (loop -> overhead). For compute and memory blocks the analytic
  arithmetic intensity AI (from shapes, in `make_results_v3.py`, independent of TorchClinic's census)
  is compared with MB = measured peak FLOP/s / peak bandwidth; a block is *unambiguous* if
  AI >= 3 MB (compute) or AI <= MB / 3 (memory).
* **H2v3**: type accuracy on true, unambiguous injected bottlenecks >= 0.8 with Clopper-Pearson 95%
  lower bound >= 0.7, **and** for each of the five kinds the lower bound > 0.5.
* **H3**: precision(MMBD) - precision(time ranking without the CI rule, flag = mean share >= tau),
  scenario-level paired bootstrap 95% CI lower bound > 0.
* Reported: ambiguous blocks scored against the regime label; recall and precision of all three
  time-based methods.

## EXP-016: real architectures with injected anti-patterns (`exp016_real_models.yaml`)

* **Models** (torchvision / local, random init, fp32 eval inference): ResNet-50 (B32), ConvNeXt-T
  (B32), MobileNetV3-L (B64), EfficientNet-B0 (B64), Swin-T (B16), ViT-B/16 (B16) at 224 px;
  Transformer d768x12 (B8, seq 256); UNet w64 (B8, 128 px). 25 scenarios each, seeds 16000+.
* **Injection**: 1-3 leaf modules called once per forward are wrapped; the wrapper runs the module
  and then one anti-pattern, returning the original output unchanged: `host_sync` (.item() n times),
  `py_loop` (n tiny kernels), `layout_copy` (n transpose().contiguous() round trips),
  `unfused_elementwise` (n full-tensor y*1.0), `host_roundtrip` (n .cpu().to(device)),
  `redundant_compute` (module re-run n times, result discarded). Sites, kinds and n are drawn from
  the seed before anything is measured.
* **Ground truth**: s_j = (t_all - t_without_j) / t_all (hook-free latency, median of 3 x 50 runs).
  True: s >= 0.10. Clear negative: s < 0.03.
* **Detected**: the wrapper is flagged by MMBD (for `redundant_compute` also the wrapped module,
  because the re-run is timed there).
* **`host_sync` is excluded from H4/H4b by design, stated now**: a synchronisation stalls the
  *following* kernels, so its cost falls outside the module's own time window, which is what MMBD
  measures. Its recall is reported as a limitation probe.
* **H4**: recall on true injections (excluding host_sync) >= 0.8 with CP lower bound >= 0.7.
* **H4b**: flag rate on clear negatives (excluding host_sync): CP upper bound <= 0.2.
* **H5**: type accuracy on detected true injections with a defined expected type (`host_sync`,
  `py_loop` -> overhead; `layout_copy` -> copy; `unfused_elementwise` -> memory if the output is
  >= 8 MiB, else undefined; `host_roundtrip` -> transfer; `redundant_compute` undefined) >= 0.7 with
  CP lower bound > 0.5.
* Reported: time ranking without CI, single iteration, FLOPs / traffic / params top-3; per model and
  per kind; natural (non-injected) modules flagged; share vs saving.

## EXP-017: discrimination of rule-based recommendations (`exp017_rec_discrimination.yaml`)

* **Families** (40 cells each; the intervention is applied in every cell, recommended or not):
  activation checkpointing on Transformer encoders spanning the rule's trigger region (target: total
  peak memory of one Adam training step); gradient clipping on MLP-MNIST over learning rates
  0.02-1.6 (target: test accuracy after 300 steps); removal of one injected Copy / Transfer block of
  severity 1-32 (target: latency, outputs identical).
* **Verdict**: frozen v1 rule; effective = target improves >= 5 %.
* **H7**: pooled balanced accuracy of "recommended" for "effective": cell-bootstrap 95% CI lower
  bound > 0.5.
* **H7b**: pooled P(effective | recommended): CP lower bound >= 0.7.
* Reported per family: sensitivity, specificity, precision, balanced accuracy, and checkpointing
  step-time cost.

## Statistics and exclusions

Same rules as v2: bootstrap 2000 resamples with seed 0; a run during which another GPU compute
process appears is marked `contended`, excluded, and re-run only with the user's approval; no other
exclusions. A hypothesis is "supported" only by the rule written above; otherwise it is reported as
not supported with the effect size. No correction across hypotheses (each answers a separate claim);
all are reported.

## Exploratory analyses already seen (v2 data, before this document)

* `exp011_posthoc_regime_by_batch`: design-label accuracy of compute blocks 0 / 0 / 0.86 at
  B = 48 / 192 / 384; regime-label accuracy 1.0 for every compute and memory group.
* `exp012_posthoc_trial_vs_rule`: P(effective | recommended) trial-backed 148/150 (0.987,
  CP 0.953-0.998), rule-based 62/71 (0.873, CP 0.773-0.940).
* CPU code-path checks (`scripts/smoke_v3.sh`, seeds 900000+, results/exploratory only). Only
  pass/fail, progress lines and the table layout were looked at; CPU timing is not meaningful for
  the hypotheses. The B weighting of EXP-015 was set from the analytic intensity at the v2 GPU
  machine balance, not from any outcome.

## Frozen files (SHA-256)

```
40cc234c20a173cf933289ea42f77a59e66c49630383f37c4d98986b82c57857  experiments/configs/exp015_typing_regime.yaml
fef32b22147051db85ad29689aae28da3cd82f45d9a4c10c3fdb37c59e1a054e  experiments/configs/exp016_real_models.yaml
4bd6b8caf5ab55d295c0ca6dd3cdcac2378af93bc4f39f8299749872a0fe1c85  experiments/configs/exp017_rec_discrimination.yaml
a4aa020d480d06f310383d9a68f31c993fec014ebc8a894175719316cdc3e940  experiments/bottleneck/exp003_bottleneck.py
1b4a249812a8ce8882cf786aad51d1fc7ab2389a4d183ea411ab2066cf3e9281  experiments/bottleneck/exp016_real_models.py
1ef67229cf4cfd35da7df0cf66cc8bd70072576a4a3afccf94876cf20238217a  experiments/algorithms/exp017_rec_discrimination.py
5a5adabc74bb54121197cddc85cac8eaa9cb6293cb262542c98571fba4caeb92  experiments/algorithms/exp009_recommendations.py
a47631a2305fdcaeef7faa4e7d07ad25831f6e41aeeec242030ed21eb180d0f8  experiments/common/evalbn.py
b8b22d1eb7e8f599d5dbcb7308211489556219abd339d1e81e298af6e2e93d20  experiments/common/models.py
561ff8996a3fc359567db28d1f45668ae5f1e617ec876c0e34ffcd9ff2c2fe36  experiments/analysis/make_results_v3.py
b4f75edcecc3ee1f155d4d65c3ddf6cbadf8a02491d95885b805891b59346616  scripts/run_v3.sh
b180db06697958acfd400e8d0d94fb95cd45e8f7877141010e85475c08c11819  src/torchclinic/**/*.py (sha256 of the sorted per-file sha256 list)
```

## Amendment A1-v3 (2026-12-15, after EXP-016 stopped)

**What happened.** The EXP-016 run `EXP-016_20261215-151435_311a4a` stopped after 150 of 200
scenarios (six models complete: ResNet-50, ConvNeXt-T, MobileNetV3-L, EfficientNet-B0, Swin-T,
ViT-B/16) with `AttributeError: 'Inject' object has no attribute 'weight'` in the first scenario of
the 7th model (Transformer d768x12). Cause, an experiment-code bug: `nn.TransformerEncoderLayer` in
eval mode takes a fused fast path that reads `self.linear1.weight` etc. directly. Candidate sites are
found with forward hooks attached, which turns the fast path off, so encoder-internal modules became
sites; the hook-free ablation latency then took the fast path and failed on the wrapper. The run
was not contended; its 150 per-scenario JSON files are complete and checksummed.

**Disclosure.** The 150 stored scenarios were analysed exploratorily before this amendment
(`results/exploratory/exp016_partial/`, reported in `docs/report_v3_ko.md`). Nothing below
depends on those numbers: hypotheses, thresholds, models, seeds and the configuration are unchanged.

**Changes.**
1. For models that contain `nn.TransformerEncoderLayer`/`DecoderLayer`, the MHA fast path is switched
   off for the whole scenario (site search, profiling and ablation latency), so that the profile and
   the ground truth time the same code; this is recorded per scenario (`mha_fastpath`). None of the
   six completed models contains such a layer (checked), so their scenarios are unaffected.
   Limitation to report: a hook-based per-layer profiler cannot observe the fused path at all.
2. `--only transformer_base,unet_w64 --resume-of EXP-016_20261215-151435_311a4a` runs only the two
   models that never ran; seeds keep their position in the full model list (22000-22024,
   23000-23024), i.e. the originally planned seeds.
3. Analysis: for a resume run, the injection rows are rebuilt from the per-scenario JSON files of
   the stopped run (models not re-run) and of the resume run, with the same fields as
   `injections.csv`; H4, H4b and H5 are then evaluated on all 200 scenarios exactly as written above.
4. EXP-015 and EXP-017 are not re-run. (A separate measurement issue in EXP-017, three
   checkpointing cells with negative peak memory, is reported with a sensitivity analysis and not
   fixed by re-running.)

**Frozen files for the resume (SHA-256).**

```
fef32b22147051db85ad29689aae28da3cd82f45d9a4c10c3fdb37c59e1a054e  experiments/configs/exp016_real_models.yaml (unchanged)
5f94f6d21003134c8e7160f0fef923b1eec65bf58c5b7320c379aa6f3e07d361  experiments/bottleneck/exp016_real_models.py
e5d462dad6814463cf54d64507dff8acd1d863f28eb05ad939db2f550deae174  experiments/analysis/make_results_v3.py
de6fd3193bff5b437ee17bb6f7c41898b5249c05ad0915698b2a1a3f390e8240  scripts/run_v3_resume.sh
b180db06697958acfd400e8d0d94fb95cd45e8f7877141010e85475c08c11819  src/torchclinic/**/*.py (unchanged)
```
