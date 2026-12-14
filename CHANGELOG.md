# Changelog

## 0.1.0 (unreleased)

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
