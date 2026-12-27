# Security policy

For a suspected vulnerability use [GitHub private vulnerability reporting](https://github.com/homesweetlove/torchclinic/security/advisories/new) if enabled. If unavailable, request a private channel from the maintainer without posting technical details. Include the affected version, impact and minimal sanitized reproduction privately. Initial fixes target the current development line. No response deadline is guaranteed.

Use only trusted models, factories, checkpoints and inputs. CLI factory imports execute Python. The CLI uses torch.load with weights_only=True. This is not a sandbox. Install a maintained patched PyTorch build. Keep experiments and unfamiliar model code isolated.

Reports include environment information, names, shapes and possibly exception text. Review them before sharing. HTML contains local scripts for filtering, with escaped labels. Treat received reports as active content. Import untrusted CSV as plain text with formulas disabled. TorchClinic does not need a remote reporting service. User model code may perform I/O.

Release jobs use scoped OIDC authentication. Never put tokens in issues, CI logs or example files.
