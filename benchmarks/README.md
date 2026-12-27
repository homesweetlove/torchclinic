# Reproduce CPU measurements

Use a fresh output directory and a checkout of main at 352b7ab alongside this repository. The measured engine commit is 8946b01. Python 3.12.16, torch 2.16.0+cpu, torchvision 0.29.2+cpu, numpy 2.5.5. Install matching CPU wheels before installing the project. Run on an idle host.

```sh
git worktree add --detach ../baseline 352b7ab
python -m pip install -e '.[monitor,examples]'
mkdir rerun
PYTHONPATH=../baseline/src python benchmarks/run.py rerun/old.jsonl.gz old
python benchmarks/run.py rerun/new.jsonl.gz new
python benchmarks/run.py rerun/suite.jsonl.gz suite
PYTHONPATH=../baseline/src python benchmarks/replay.py rerun/suite.jsonl.gz
python benchmarks/summarize.py rerun > rerun/summary.json
```

See [protocol](PROTOCOL.md) and [results](cpu/summary.json). Each gzip stream holds one JSON record per run. The first MLP run in each process includes initial peak calibration, reused by the next two. RSS series start and end with boundary snapshots. Median sampled increments are coarse and zero does not imply zero allocation. The delay is a requested sleep duration, subject to OS scheduling. A rank change may reflect multiple similar layers or a different execution path. Negative hook deltas are possible because samples are collected separately. Times are specific to the host. Natural models here have random weights and no independently established bottleneck labels.

## Post-protocol follow-up

The initial ViT median sampled RSS increment was 1891 MiB. The single-batch path creates quadratic float64 correlation matrices even when n=1. Repeat the entire protocol after disabling correlation only for diagnose. Keep the same thresholds and seeds. Treat the repeat as exploratory and paired by workload only, never as independent replication. The primary result remains in cpu/. Use followup/ for the final inference path.
