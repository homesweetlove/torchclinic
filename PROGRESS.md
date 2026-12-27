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

## Paired evaluation
See benchmarks/README.md for the original run and the separate memory follow-up. The measured GitHub commits are b38bf28 for the original candidate and b0c77d1 for the follow-up. Local commit IDs differ because the GitHub connector creates its own commit metadata. All corresponding Git tree hashes were checked. No lab server or external GPU was used.

## Report and distribution
Chromium 158 opened the file offline. At 320, 390, 768 and 1280 CSS pixels the document fit the viewport. The theme, search, alert filter and recommendation disclosure worked without script errors or external requests. The static Pages entry point was opened locally. No site was deployed. The demo JSON preserves the measured values and its CPU recommendation wording was updated after capture.

Wheel and source installs were exercised separately with CPU PyTorch in isolated virtual environments. The first Windows CI attempt failed on redirected cp1252 output (≥). Added an encoding regression test and safe terminal fallback. Windows, Linux and macOS distribution jobs subsequently passed in [run 52088532130](https://github.com/homesweetlove/torchclinic/actions/runs/52088532130). No minimum-PyTorch, CUDA or MPS compatibility claim.

## Quality and launch
Local Python 3.12.16 and torch 2.16.0+cpu. 77 passed, 3 CUDA skips, one intentional stage-error warning. The explicit CUDA requirement rejected the CPU runner. Ruff check and format passed on 89 files. mypy passed on 33 package files under the repository configuration. Coverage 84%. Both README examples and the API guide ran against the installed wheel. A tracked-file pattern scan and detect-secrets found no candidates. Neither guarantees absence of secrets.

pip-audit flagged the initial build environment's setuptools 78.1.0 and optional Pillow 13.0.0. Updated setuptools to 84.2.1 and raised the build floor to 84.1. Public-version audit (local +cpu suffix removed for advisory lookup only) still reported Pillow CVE-2026-137940. A fixed release was not listed. Pillow is pulled by optional torchvision. No ImageMath use was found in TorchClinic. Recheck before release. The CPU wheels themselves could not be audited by local version string.

Seven launch briefs are held outside this repository. Check current community rules before use. The HN author must write their submission personally. No messages, registrations, merges, tags, releases, publisher configuration or promotion were performed.
