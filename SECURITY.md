# Security policy

* `--weights` / state-dict loading uses `torch.load(weights_only=True)`. Never load untrusted pickles with `weights_only=False`.
* The CLI imports the model factory given by `--model pkg.mod:fn`. This executes that module's code, so only pass modules you trust.
* Reports are self-contained HTML with no scripts fetched from the network. Layer names are HTML-escaped.
* TorchClinic makes no network requests at analysis time.

To report a vulnerability, contact the maintainers privately. A contact address
will be added before the first public release. Please do not open a public issue.
