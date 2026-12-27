# Engineering log • 0.2 candidate

## Audit before implementation
Base 352b7ab, 337 tracked files, 7 main commits. The separate cursor/redesign-readme-564c branch changes README and a GIF only. Coordinate those edits before merging.
Reviewed the Python package, tests, experiment inventory, reports and history. The v0.1.0 release archive SHA-256 was 7ee1bff7b561e77217339b19ddeeecdbbe3fbbae8469d89331e8756734cca01d. All 1,344 entries in its internal checksum lists matched. This checks file consistency only. No historical experiment is counted as a new observation.

Priority findings:
1. Doctor always performs backward passes for trainable weights and defaults to copy trials. A minimal inference API should skip both. Preserve the existing entry points.
2. Hooks already aggregate shared modules and union dynamic paths. Hooked execution can disable fused paths. A 10% share can be ordinary for short chains. Preserve raw MMBD and test a separate alert policy. Avoid treating roofline class, CEA linear savings, DCE rank stability or OPR ordering as verified causal effects. EXP-003 F1 0.48 vs traffic 0.57 and EXP-017 clipping false alarms remain limitations.
3. RNG, existing gradient aliases, event device, failed forward handling, unbounded bootstrap temporary and unavailable CPU peaks need explicit handling. Exports should use UTF-8, escape supplied strings and avoid external resources.
4. Installation currently emphasizes source and torchvision. Keep torch and numpy (used throughout), isolate RSS, provide an installed-wheel smoke test, add cross-platform CI and protect releases.
5. The old static report has SVGs but lacks a latency distribution, module filter and explicit uncertainty overview. Reuse its detailed tables.

## Inference API and engine
Baseline CPU 66 passed, 3 CUDA skips. The five public API tests failed before implementation and passed afterwards. Engine suite 74 passed, 3 CUDA skips. mypy found no errors in 32 package files. Existing MMBD remains the comparator. The quick path adds alert qualification, state restoration and a bounded bootstrap temporary.
