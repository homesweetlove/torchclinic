# Contributing

1. `pip install -e ".[dev,monitor]"`
2. Run `ruff check src tests experiments` and `ruff format src tests experiments`.
3. Run `pytest -q`. CUDA tests are skipped automatically when no GPU is visible.
4. A new diagnostic needs:
   * a unit test with a constructed ground truth;
   * its evidence rule documented in `docs/algorithms.md`;
   * a `needs_verification` path for when evidence is insufficient.
5. Do not add claims to the README that are not backed by a documented run and traceable raw results.
6. Never commit data, checkpoints, logs, `.env` files, keys or machine-specific paths.

## Local check before submitting

Install `python -m pip install -e ".[dev,monitor,examples,experiments]"` on top of a compatible PyTorch install. Use `python -m pytest -q -rs --cov=torchclinic`, `mypy src`, and Ruff check and format checks on src, tests, experiments, examples and benchmarks. Explicit CUDA validation uses `python -m pytest -m cuda --require-cuda` on an authorized device. For browser work install the browser extra and Chromium, then run `python scripts/check_report.py`. See [benchmark instructions](benchmarks/README.md) for versioned CPU evidence and [starter issues](docs/roadmap.md).

Use synthetic inputs in public issues. Include device, versions, seed, repetitions and a minimal example. Keep PRs focused, preserve historical research and report regressions. Follow the [code of conduct](CODE_OF_CONDUCT.md) and [security policy](SECURITY.md).
