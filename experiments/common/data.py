"""Dataset download / loading with provenance records (source, version,
licence, sha256 checksums) in ``data/manifests``."""

from __future__ import annotations

import json

import torch
import torchvision

from experiments.common.runner import ROOT, sha256_file

RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"

INFO = {
    "MNIST": {
        "source": "http://yann.lecun.com/exdb/mnist/ (torchvision mirror)",
        "license": "CC BY-SA 3.0 (as stated by torchvision/Yann LeCun & Corinna Cortes)",
    },
    "FashionMNIST": {"source": "https://github.com/zalandoresearch/fashion-mnist", "license": "MIT"},
    "CIFAR10": {
        "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "license": "no explicit licence; free for research use, redistribution not assumed",
    },
}


def _manifest(name: str) -> dict:
    root = RAW / name
    files = {str(p.relative_to(RAW)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}
    m = {
        "dataset": name,
        **INFO[name],
        "torchvision": torchvision.__version__,
        "files": files,
        "download": f"torchvision.datasets.{name}(root='data/raw/{name}', download=True)",
    }
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / f"{name}.json").write_text(json.dumps(m, indent=1))
    return m


def verify(name: str) -> bool:
    mp = MANIFESTS / f"{name}.json"
    if not mp.exists():
        return False
    m = json.loads(mp.read_text())
    return all((RAW / f).exists() and sha256_file(RAW / f) == h for f, h in m["files"].items())


def load_tensors(name: str, train: bool = True, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Return (x float32 normalised, y int64) tensors; downloads on first use."""
    cls = getattr(torchvision.datasets, name)
    root = RAW / name
    ds = cls(root=str(root), train=train, download=True)
    if not (MANIFESTS / f"{name}.json").exists():
        _manifest(name)
    x = torch.as_tensor(ds.data)
    y = torch.as_tensor(ds.targets).long()
    x = x.float() / 255.0
    if x.dim() == 3:
        x = x.unsqueeze(1)
    else:
        x = x.permute(0, 3, 1, 2).contiguous()
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    std = x.std(dim=(0, 2, 3), keepdim=True)
    return ((x - mean) / std).to(device), y.to(device)


def prepare_all() -> dict:
    out = {}
    for n in ("MNIST", "FashionMNIST", "CIFAR10"):
        load_tensors(n, True)
        load_tensors(n, False)
        out[n] = _manifest(n)
        out[n]["verified"] = verify(n)
    return out


if __name__ == "__main__":
    res = prepare_all()
    print(json.dumps({k: {"files": len(v["files"]), "verified": v["verified"]} for k, v in res.items()}, indent=1))
