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

## Observed results

Both runs replayed 57/57 raw flag lists exactly against 0.1.0. Neither had a stage error. There were 18 injected and 234 negative leaf positions across 27 synthetic runs. These observations share models, and scheduled sleeps can greatly exceed their nominal duration. Do not infer real-world accuracy from the perfect score here.

| Run | TP / FP / TN / FN | Accuracy | Precision | Recall | F1 | FPR | FNR |
|---|---|---:|---:|---:|---:|---:|---:|
| Primary raw | 18 / 10 / 224 / 0 | .960 | .643 | 1 | .783 | .043 | 0 |
| Primary qualified | 18 / 0 / 234 / 0 | 1 | 1 | 1 | 1 | 0 | 0 |
| Follow-up raw | 18 / 9 / 225 / 0 | .964 | .667 | 1 | .800 | .038 | 0 |
| Follow-up qualified | 18 / 0 / 234 / 0 | 1 | 1 | 1 | 1 | 0 | 0 |

The initial MLP workflow **regressed** from 35.94 to 44.77 ms median diagnosis wall time. In the [follow-up](followup/summary.json), the corresponding medians were 33.71 and 17.48 ms, but hook delta increased from +23.27% to +69.77% and median within-run latency CV from .163 to .688. These are separate processes with only three seeds each and unequal analysis scope. No general speed claim is warranted. ViT's sampled median RSS increment fell from 1891 to 11.96 MiB after the single-batch correlation change. The model itself was already resident. The allocator and OS affect this difference.

Follow-up (engine 82a2e74), medians over three seeds. CV is across forward medians. Agreement is the frequency of the modal top-ranked module. Raw and qualified alerts are totals, including root. Later presentation edits suppress single-batch pruning advice and adapt CPU wording. Measurements precede those presentation changes.

| Architecture | p50 ms | Hook Δ % | Diagnosis s | Δ RSS MiB | CV | Agreement | Raw → qualified |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN | 1.388 | +1.89 | 0.066 | 0.004 | 0.177 | 100% | 6 → 3 |
| LSTM | 0.637 | -1.38 | 0.031 | 0.004 | 0.010 | 100% | 3 → 3 |
| MLP | 0.055 | +21.14 | 0.012 | 0.004 | 0.003 | 100% | 9 → 1 |
| TransformerEncoder | 2.615 | +16.48 | 0.134 | 0.004 | 0.041 | 100% | 9 → 9 |
| UNet | 4.922 | +2.84 | 0.205 | 0.004 | 0.068 | 100% | 12 → 12 |
| efficientnet_b0 | 26.941 | +15.08 | 1.784 | 3.949 | 0.032 | 67% | 0 → 0 |
| mobilenet_v3_small | 9.451 | +18.30 | 0.596 | 0.004 | 0.062 | 67% | 0 → 0 |
| resnet18 | 49.298 | +3.42 | 1.840 | 0.004 | 0.031 | 67% | 0 → 0 |
| resnet50 | 119.938 | +1.71 | 4.639 | 0.004 | 0.069 | 67% | 0 → 0 |
| vit_b_16 | 467.987 | -5.15 | 16.105 | 11.961 | 0.003 | 33% | 0 → 0 |
