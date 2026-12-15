# Contributing

1. `pip install -e ".[dev,monitor]"`
2. Run `ruff check src tests experiments` and `ruff format src tests experiments`.
3. Run `pytest -q`. CUDA tests are skipped automatically when no GPU is visible.
4. A new diagnostic needs:
   * a unit test with a constructed ground truth;
   * its evidence rule documented in `docs/algorithms.md`;
   * a `needs_verification` path for when evidence is insufficient.
5. Do not add claims to the README that are not backed by a final run in `results/raw`.
6. Never commit data, checkpoints, logs, `.env` files, keys or machine-specific paths.
