"""Exercise the installed distribution, outside the repository."""

import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

import torchclinic

assert version("torchclinic") == torchclinic.__version__
assert "site-packages" in Path(torchclinic.__file__).parts
torch.set_num_threads(2)
torch.manual_seed(42)
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
report = torchclinic.diagnose(model, torch.randn(4, 8))
report.show()
assert not report.get("errors")
with TemporaryDirectory() as root:
    paths = report.export_all(root)
    assert all(path.stat().st_size for path in paths.values())
    assert json.loads(paths["json"].read_text())["latency"]["n"] == 30
    assert "Latency distribution" in paths["html"].read_text(encoding="utf-8")
print("Installed workflow OK", torchclinic.__version__, torch.__version__)
