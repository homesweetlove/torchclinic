# Diagnosing your own model

Install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) first. From this checkout, install with `python -m pip install .`. Add `.[rss]` for process RSS, `.[examples]` for torchvision factories or `.[monitor]` for resource sampling. The CLI imports user factories and therefore executes Python. Only use trusted code and weights.

## Choose an input

```python
import torch
import torchclinic as tc
from torch import nn

attention = nn.MultiheadAttention(32, 4, batch_first=True)
x = torch.randn(2, 16, 32)
r = tc.diagnose(attention, (x, x, x), warmup=3, iterations=30)
r.show()
r.save("attention.html")
by_name = tc.diagnose(attention, {"query": x, "key": x, "value": x})
print(by_name["latency"]["p95"])
```

Use a one-element tuple to pass an entire list or dictionary as one argument. The first tensor's first axis is interpreted as batch size. Ignore throughput for sequence-first or unbatched inputs. Keep dtypes appropriate for the model, especially integer token IDs. Move the model to the intended device first. Inputs are moved to the model device. For parameterless, bufferless models the quick API uses the first input device.

## Read from the top down

1. Check stage errors, device, batch and unhooked p50/p95. Default quick analysis performs one input check, three warm-ups and thirty samples for each timing path, plus separate diagnostic passes.
2. Check hook delta before interpreting exclusive time. A parent loses the duration of direct timed children. Shared calls aggregate under their first registered name. Absent paths contribute zero to that iteration. Root includes functional and dispatch work.
3. Inspect both `r["bottlenecks"]["raw_flagged"]` and `["flagged"]` on a quick report. Each ranking row includes a confidence interval and any withheld reason. A stable share does not validate the inferred cause.
4. Repeat with a representative batch, then measure one proposed change at a time without hooks. Verify outputs and accuracy. Never prune based on one batch. For large models the quick path skips channel correlation. RSS needs psutil. CPU tensor sizes and RSS cannot substitute for an allocator peak.
5. Use `r.to_dict()`, `r.layer_table()` and `r.export_all("reports")` for automation. Avoid sharing unsanitized exports. Open HTML in a browser to inspect the distribution, search modules or filter alerts.

## Advanced analysis

```python
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
doctor = tc.Doctor(model, tc.AnalysisConfig(warmup=3, iterations=20))
result = doctor.analyze(torch.randn(4, 8), trials=False)
result.summary()
result.recommendations()
result.export("full.html")
```

Doctor can run backward and defaults to copy-based trials. Pass a scalar `loss_fn` for a meaningful backward workload. `doctor.analyze_dataset(loader, max_batches=20, trials=False)` times the first batch and gathers activation evidence over additional batches. Use `input_fn` to distinguish labels from model arguments. Wrap a training step with `with doctor.monitor_training(loss):`, then call `doctor.training_report()`. For CLI examples see [the original quick start](../examples/quickstart.py).

## Boundaries

Use eager execution on one CPU or CUDA device. Timing CUDA events on the selected stream assumes work is ordered on that stream. Multi-stream, distributed, compiled and fused paths need independent tracing. CUDA memory measurement resets process peak counters. Keep other workloads out of the process. Analyze serially. Mode flags, existing gradient references, registered buffer values and Python, NumPy, Torch CPU and selected CUDA default RNG states are restored for ordinary modules. Custom generators, external state, changed buffer shapes, input mutation, parameter mutation, lazy initialization and concurrent calls are outside the guard. Use an isolated copy for stateful code. A failed auxiliary stage is recorded in `errors`. Check it before drawing conclusions.
