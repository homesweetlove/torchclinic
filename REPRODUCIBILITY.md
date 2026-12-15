# Reproducibility

## 1. Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # pick the wheel for your CUDA / CPU
pip install -e ".[experiments,monitor,dev,compare]"
torchclinic env                         # prints torch / CUDA / device / driver info
```

The exact package versions used during development are in
`environment/requirements-lock.txt`. Every run also stores its own
`environment.json`.

Development hardware: NVIDIA GB10 (unified memory, `is_integrated=True`),
aarch64, CUDA 13.0, torch 2.14.1. Results on other hardware will differ. The
measured device peaks (`device_peaks`) are recorded in each run so that bottleneck
typing can be checked.

## 2. Data

```bash
bash scripts/setup.sh     # venv + packages, then MNIST / FashionMNIST / CIFAR-10 into data/raw with data/manifests/*.json (sha256)
```

All other inputs (synthetic models and tensors) are generated from seeds
recorded in the configs.

## 3. Running

All main experiments run inside the GNU Screen session **`pm`**:

```bash
bash scripts/start_screen.sh scripts/run_all.sh     # creates `pm` if missing, else adds a window
screen -x pm                                        # watch live (Ctrl-a d to detach)
bash scripts/status.sh                              # per-step state
bash scripts/stop.sh                                # stops only processes verified as TorchClinic runs
bash scripts/resume.sh                              # re-runs steps not yet successful
```

| Script | Steps | Device |
|---|---|---|
| `run_smoke.sh` | EXP-000 | GPU |
| `run_baseline.sh` | EXP-001 | GPU |
| `run_benchmark.sh` | EXP-002, EXP-003 (validation), EXP-004 (validation), EXP-005, EXP-008 | GPU |
| `run_validation.sh` | EXP-009, EXP-010 (cpu), EXP-010 (cuda) | GPU / CPU |
| `run_ablation.sh` | EXP-006, EXP-007 (re-analyse raw data) | CPU |
| `run_analysis.sh` | tables and figures from `results/raw` | CPU |
| `run_cpu_only.sh` | tests + EXP-010 (cpu) | CPU, CUDA hidden |

Safety gates:

* A GPU step runs only if `MD_USER_APPROVED=1` is set. Without it the step is reported as `BLOCKED`.
* Before starting, a GPU run waits for the GPU to be free of other users' compute processes. It polls `nvidia-smi` every 120 s, waits indefinitely and **never** starts on a timeout.
* If another process appears during a *final* run, the run aborts and is marked `contended`. Contended data never enter the final tables.
* CPU steps run with `CUDA_VISIBLE_DEVICES=""` and `nice`.

Environment variables:

| Variable | Meaning |
|---|---|
| `MD_USER_APPROVED=1` | allow GPU steps |
| `MD_EXPLORATORY=1` | write to `results/exploratory` instead of `results/raw`; skips the approval gate (exploration only) |
| `MD_QUICK=1` | tiny code-path check; never a result |
| `MD_FORCE=1` | rerun a step that already succeeded |
| `MD_CPU_THREADS` | thread count for CPU steps (default 4) |

## 4. What each run stores

Raw data go in `results/raw/<EXP>/<run_id>/`:

* `command.txt`
* `config.yaml`
* `environment.json` (devices, versions, and other GPU processes at start)
* `git_commit.txt`
* `source_manifest.json` and `source_snapshot.tar.gz` (the exact code that ran)
* `metadata.json`
* `status.json`
* `resource_usage.csv` (GPU/CPU/memory sampled during the run)
* the experiment's metrics files
* `checksums.sha256`

Terminal logs go in `logs/runs/<EXP>/<run_id>/stdout.log` and `stderr.log`.
Step logs go in `logs/<step>.log`, and every command issued is appended to
`logs/commands/commands.log`.

Exploratory runs (contended, quick, or dev-split) go in `results/exploratory/`
and `logs/runs_exploratory/`.

Tables and figures are always regenerated from raw data:

```bash
python -m experiments.analysis.make_results              # -> results/{processed,tables,figures}
MD_ANALYSIS_SOURCE=exploratory python -m experiments.analysis.make_results   # -> results/exploratory/derived only
```

## 5. Seeds and determinism

* Seeds are listed in each config (`experiments/configs/*.yaml`).
* FLOP and parameter counts are deterministic.
* Timing is not deterministic. It is reported as P50/P95/P99 with bootstrap CIs over iterations and with the spread across seeds.
* `torch.backends.cudnn.benchmark` keeps the PyTorch default and is recorded.

## 6. Development vs. validation data

The detection rules of MMBD and CEA were tuned on the **dev** split:

* EXP-003: 20 scenarios, seeds 0–19.
* EXP-004: MNIST MLP 256-256.

They are evaluated only on the **validation** split:

* EXP-003: 60 scenarios, seeds 5000+, with depths, widths, batch sizes, normalisation and severities that were not seen in development.
* EXP-004: FashionMNIST MLP 512-512 and a CIFAR-10 CNN with a BN producer, using different seeds.

No rule or threshold may be changed after looking at validation results. If one
is changed, the validation result must be reported as development data.
