# Changelog

## 0.2.0 (unreleased)

- Add adaptive module timing, ranking candidates, wide hook interval warnings and stage-specific out-of-memory errors.

- Add opt-in fast inference (`fast=True`, CLI `--fast`) and within-run bootstrap intervals for median hook overhead.
- Export null removal estimates when evidence is insufficient. Python callers can inspect original observations in `report.data`.
- Include resized inputs in batch memory peaks and withhold extrapolation after allocation failure or flat measurements.

- Add diagnose, show and save. The new inference path omits backward, copy trials and quadratic channel similarity. Doctor remains available.
- Preserve raw MMBD flags and qualify quick alerts using share and estimated instrumentation cost. See benchmarks/README.md for tradeoffs, including regressions.
- Restore random states and gradient references, reduce bootstrap scratch memory, and record events on the selected CUDA stream.
- Add a local interactive HTML report, bilingual onboarding, benchmark replay, distribution smoke tests and manual Trusted Publishing.

## 0.1.0

* Ran the pre-registered v3 round (EXP-015 to EXP-017, `docs/preregistration_v3.md`, `scripts/run_v3.sh`): bottleneck typing against the roofline regime, real architectures with injected anti-patterns, and discrimination of rule-based recommendations; 5 of 7 hypotheses supported (technical report §5.11). EXP-016 stopped on an experiment-code bug (wrapped children of `nn.TransformerEncoderLayer` break its fused fast path) and was resumed for the two remaining models (`scripts/run_v3_resume.sh`, amendment A1-v3); `make_results_v3.py` merges the two runs.
* census: FLOPs for fused attention (`_native_multi_head_attention`, CPU flash attention), estimated FLOPs for normalisation / reduction / softmax / pooling, and zero FLOPs for pure data movement, so transformer and CNN totals no longer omit these ops (`tests/unit/test_census_extra_flops.py`).
* Ran the pre-registered v2 experiment round (EXP-011 to EXP-014, `docs/preregistration_v2.md`, `scripts/run_v2.sh`; technical report §5.10). Experiment scripts accept `--config`; the model zoo adds ResNet-50, ViT-B/16 and a 12-layer Transformer; evaluation supports a relative ground truth and Holm correction.
* Code review fixes before the v2 runs (amendment A1 in `docs/preregistration_v2.md`; regression tests in `tests/unit/test_review_fixes.py`):
  * activation analysis: unit axis follows the producing layer (Conv1d/Conv3d, Linear on `N,H,W,C`, RNN with `batch_first=False`); shared activation modules count samples once per forward
  * structure: no data-flow edges through reused memory of freed outputs; in-place changes between modules exclude the edge from adjacency rules
  * census: `aten::_copy_from` source/destination order
  * buffers restored after analysis; multi-input `extra_batches`; `batch_scaling` independent of the memory stage; batch-headroom and explosion recommendation texts; `classify` with invalid peaks and an explicit `async` flag; timer call order over all iterations; `iterations >= 2`; training-monitor edge cases; non-finite values in report charts; `ResourceMonitor` restart
  * EXP-012: ResNet-50 analysis now runs the what-if trials its interventions are matched against
* Report: v2/v3 results and limitations (§5.10, §5.11, §6, §7); README summaries updated.
* Report: added the McNemar top-1 tests (with Holm correction) that the v1 protocol promised but the first report omitted; noted that the EXP-009 config text lists a ResNet-18 the code never trained.

* Renamed from ModelDoctor to TorchClinic (`pip install torchclinic`, `import torchclinic`, CLI `torchclinic`); the PyPI name `modeldoctor` belongs to an unrelated project.

* First implementation:
  * structure and FLOP census
  * exclusive/inclusive layer timing with CUDA events
  * memory analysis that is aware of unified memory
  * statistical activation utilisation (rule of three with design effect)
  * fixed and adaptive training-stability detectors
  * the MMBD, CEA, DCE and OPR algorithms
  * what-if trials
  * JSON/CSV/HTML reports
  * the CLI
* Experiment framework EXP-000 to EXP-010, with GNU Screen automation, GPU-contention guard and approval gate.
* Final experiments EXP-000 to EXP-010 run on one GB10 (2026-12-08/09); results in `docs/technical_report.md`.
* Fix: `unused_module` no longer flags `nn.ModuleList`/`ModuleDict` containers whose children ran, or children of built-in modules that read their weights directly (`nn.MultiheadAttention.out_proj`, Transformer fast path).
