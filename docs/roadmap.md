# Roadmap

**Before release** · Validate a current CUDA stack on approved hardware, test the declared version floor, review packaging advisories, and collect feedback on uncertainty wording.

**Next** · Measure natural bottlenecks with blinded interventions, compare fused and instrumented execution, and test sensitivity around the alert threshold. Check time and memory costs on large models. Do not tune on the published evaluation.

**Later** · Consider per-input traces for dynamic models, an opt-in comparison viewer, and additional backends only after synchronization and memory semantics are tested.

## Good first issue candidates

1. Add an embedding example using integer token IDs and check the output shape.
2. Document a list passed as one positional argument with an executable test.
3. Test report export in a non-ASCII directory on all three CI platforms.
4. Add a test for read-only output directories with a platform-aware skip.
5. Provide a CPU example with a frozen backbone and verify gradient state.
6. Add a CLI help example for selecting an existing model factory.
7. Show the count of skipped activation calls beside each histogram.
8. Include units in every CSV column description in the guide.
9. Add a test for keyboard focus on the latency bins.
10. Translate the multi-input example and troubleshooting notes into Korean.

## Suggested repository topics

pytorch, python, deep-learning, model-profiling, performance-analysis, neural-networks, benchmarking, inference, cuda, machine-learning, developer-tools, model-optimization
