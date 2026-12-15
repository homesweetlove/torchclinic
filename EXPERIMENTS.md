# Experiments

Each experiment has a config file `experiments/configs/expNNN_*.yaml`. The
config states the research question, hypothesis, independent, dependent and
controlled variables, ground truth, success and stop criteria, seeds and
statistical tests. This page tracks **execution status only**. Results are
reported in `results/tables` and in `docs/technical_report.md`, and only after
the final runs exist.

## Status (2026-12-09)

All final runs are complete. GPU runs were started only after the GPU was
free of other processes and the maintainer approved (2026-12-08 for
EXP-000/001, 2026-12-09 for the rest). In every final GPU run the resource
log shows **no other GPU process** (`other_gpu_procs` = 0 throughout), and
every run directory passes its SHA-256 checksum file. Results:
[docs/technical_report.md §5](docs/technical_report.md).

| ID | Topic | Script | Final run | Superseded / exploratory runs |
|---|---|---|---|---|
| EXP-000 | Smoke test | `experiments/baseline/exp000_smoke.py` | **done** `EXP-000_20261208-142235_aa1d15` (0 stage errors) | 1 aborted attempt (waited on busy GPU); 1 dry run (contended GPU) |
| EXP-001 | Baseline, 7 models × 5 seeds | `baseline/exp001_baseline.py` | **done** `EXP-001_20261209-114955_a747ab` (35/35; re-run after the `unused_module` fix) | `..145247_366547` (complete, superseded by the re-run), `..142742_2e901a` (cuDNN LSTM backward in eval mode), `..143521_cb66cc` (MobileNetV3 histogram), `..144254_012927` (census memory leak) — bugs fixed with regression tests |
| EXP-002 | Comparison with existing tools | `profiling/exp002_tools.py` | **done** `EXP-002_20261209-102713_8a634a` | `..151405_6dce2d` failed at start (torch version not YAML-serialisable; fixed) |
| EXP-003 | Controlled bottleneck injection (validation split) | `bottleneck/exp003_bottleneck.py --split validation` | **done** `EXP-003_20261209-103251_validation_924404` (60 scenarios) | `..151906_validation_b63f32` aborted at 53/60 (contended, excluded); 3 dev-split dry runs |
| EXP-004 | Controlled dead/constant/redundant units (validation split) | `activation/exp004_activation.py --split validation` | **done** `EXP-004_20261209-105600_validation_2e7023` | 1 failed config load (YAML syntax, fixed); 1 dev dry run (contended); 2 CPU quick code-path checks (not results) |
| EXP-005 | Training-stability detection | `gradient/exp005_gradient.py` | **done** `EXP-005_20261209-110330_5243c5` | 1 attempt stopped by me (datasets loaded on GPU before the guard; fixed); 2 dry runs (contended) |
| EXP-006 | Own algorithms vs. existing methods | `algorithms/exp006_algorithms.py` (CPU) | **done** `EXP-006_20261209-115834_f4211a` (re-analyses the final EXP-003/009) | `..112423_277b49` (superseded with EXP-009); evaluator checked on dev dry-run data |
| EXP-007 | Ablation | `ablation/exp007_ablation.py` (CPU) | **done** `EXP-007_20261209-115835_439840` | `..112424_225c7f` (superseded with EXP-009) |
| EXP-008 | Overhead | `profiling/exp008_overhead.py` | **done** `EXP-008_20261209-110951_7df150` | – |
| EXP-009 | Do recommendations help? | `algorithms/exp009_recommendations.py` | **done** `EXP-009_20261209-115646_4d3b37` (re-run after the `unused_module` fix) | `..111711_6416b8` (complete, superseded) |
| EXP-010 | Reproducibility / compatibility | `reproducibility/exp010_reproducibility.py --device cpu\|cuda` | **done** cpu `EXP-010_20261208-102554_cpu_b1db9f` (56/56), cuda `EXP-010_20261209-112358_cuda_155120` (56/56) | – |

Note on EXP-010 cpu: another researcher's GPU process was present during part
of this CPU-only run (`other_gpu_procs` = 1 in some samples). It is kept as
final because it uses no GPU, but its CPU timings may include interference.

### Hypotheses at a glance

| ID | Verdict |
|---|---|
| H1 MMBD F1 > single-metric baselines | **not supported** (precision 0.88, top-1 0.86, but F1 0.48 vs traffic-only 0.57; CIs overlap) |
| H2 bottleneck typing | partly (0.77; compute often typed as memory) |
| H3 statistical utilisation rule | supported on ReLU in distribution (FPR 0; abstains correctly) |
| H4 adaptive stability detector | supported (59/60, 0 false-alarm runs) |
| H5 evidence levels ordered | ordered, but only `strong` has n > 5 |
| H6 recommended changes deliver ≥ 5 % | supported (26/26 runs in 9 cells; the harmful changes were not recommended) |
| H7 OPR ordering | not supported / not testable (same as benefit-only) |
| H8 overhead reported | reported (+5 % to +270 % layer timer) |

### Defect found after the final runs (resolved)

`unused_module` falsely flagged `encoder.layers` of the Transformer
(`nn.ModuleList` is never called itself; fused built-ins such as
`nn.MultiheadAttention` read child weights without calling them). It affected
only stored recommendation lists, not measurements. Fixed in
`analyzers/structure.py` with the regression test
`test_unused_module_ignores_containers_and_fused_builtins`. With approval,
EXP-001 and EXP-009 were re-run on 2026-12-09 (`scripts/run_rerun_structfix.sh`,
GPU free of other processes), then EXP-006, EXP-007 and the tables. The false
item is gone from all new reports.

While re-checking, I found that my first summary of the superseded EXP-009 run
counted 27 recommended runs; the correct count was 24 (8 cells). The re-run
has 26 (9 cells), all effective.

Exploratory data are in `results/exploratory/`. They were collected while
another process was using the GPU, or in quick mode, and are **excluded** from
every final table.

## v2 confirmatory round (run 2026-12-14; results: technical report §5.10)

Pre-registered in [docs/preregistration_v2.md](docs/preregistration_v2.md) on 2026-12-09, before any
data existed. Algorithms and thresholds are the frozen v1 code.

| ID | What | Config | Approx. GPU time |
|---|---|---|---|
| EXP-011 | Bottleneck detection on a fresh 200-scenario split (seeds 9000-9199, RMSNorm+SiLU blocks), primary ground truth = saving >= 10 % and >= 2x the network's median block saving | `exp011_bottleneck_confirm.yaml` | ~2 h |
| EXP-012 | Recommendation validation with 20 new seeds (100-119) + ResNet-50-CIFAR10 and a d768x12 Transformer (seeds 100-109) | `exp012_recommendations_v2.yaml` | ~1-1.5 h |
| EXP-013 | Baseline analysis on ResNet-50, ViT-B/16, Transformer-base, UNet-w64 (3 seeds) | `exp013_baseline_large.yaml` | ~20 min |
| EXP-014 | Profiling overhead on the same large models (3 seeds) | `exp014_overhead_large.yaml` | ~20 min |

`scripts/run_v2.sh` also re-runs the unit tests on CUDA and builds the tables with
`experiments/analysis/make_results_v2.py` (McNemar + Holm, paired bootstrap, Clopper-Pearson, Wilcoxon).
CPU code-path check: `bash scripts/smoke_v2.sh` (exploratory output only).

```bash
MD_USER_APPROVED=1 MD_WAIT_PIDS="<pid of the job to wait for>" bash scripts/start_screen.sh scripts/run_v2.sh
```

## v3 confirmatory round (run 2026-12-15; results: technical report §5.11)

Pre-registered in [docs/preregistration_v3.md](docs/preregistration_v3.md) before any v3 data existed.

| ID | What | Config | GPU time (actual) |
|---|---|---|---|
| EXP-015 | Bottleneck typing against the roofline regime, 150 synthetic scenarios (seeds 15000-15149) | `exp015_typing_regime.yaml` | 3 h 42 min |
| EXP-016 | Real architectures (8 models x 25 scenarios) with injected, removable anti-patterns | `exp016_real_models.yaml` | 2 h 7 min + 23 min (resume) |
| EXP-017 | Discrimination of rule-based recommendations (checkpointing, clipping, data movement; 3 x 40 cells) | `exp017_rec_discrimination.yaml` | 7 min |

`scripts/run_v3.sh` runs the CUDA unit tests, the three experiments and
`experiments/analysis/make_results_v3.py`. EXP-016 stopped after 150 scenarios on an experiment-code bug and
was resumed for the two remaining models with `scripts/run_v3_resume.sh` (amendment A1-v3 in the
pre-registration). CPU code-path check: `bash scripts/smoke_v3.sh`.

## Changes to the protocol made before the final runs

These are recorded so that it is clear what was decided on which data.

1. **Bottleneck typing.** The copy rule, the tiny-op "loop" injection and host-bound overhead detection were changed after dev-split dry runs of EXP-003. The validation split (seeds 5000+, unseen sizes, LayerNorm+GELU blocks) has not been run since.
2. **Rule of three.** The rule now counts samples rather than positions and applies the Kish design effect. This was decided from unit tests and the dev-split dry run of EXP-004.
3. **EXP-004 ground truth.** ReLU units that are already below `dead_rate_bound` on the full training set are now excluded from scoring, in the same way as naturally dead units. Flagging them is a correct claim. I noticed this during a CPU quick code-path check on the *validation* split; it is a scoring definition fix. The detector, its rule and its thresholds were not changed.
4. **Stagnation occurrence check (EXP-005).** The check now uses the median update ratio instead of the loss alone. This was changed on dev dry-run data.
5. **Gradient monitor.** `observe` now uses batched `torch._foreach_norm`, which is about 4 ms/step instead of 78 ms/step under contention. This is a performance change and does not affect detection.

## Running

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Short version:

```bash
MD_USER_APPROVED=1 bash scripts/start_screen.sh scripts/run_all.sh   # only after GPU is free and approved
screen -x pm
```
