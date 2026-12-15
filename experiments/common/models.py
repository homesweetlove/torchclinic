"""Model zoo used by the experiments (all randomly initialised unless trained in
the experiment itself; no pretrained weights are downloaded)."""

from __future__ import annotations

from typing import Any

import torch
import torchvision
from torch import nn


class MLP(nn.Module):
    def __init__(
        self, d_in: int = 784, hidden: tuple[int, ...] = (512, 256), n_out: int = 10, act: type[nn.Module] = nn.ReLU
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        d = d_in
        for h in hidden:
            layers += [nn.Linear(d, h), act()]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self, c_in: int = 3, n_out: int = 10, width: int = 32) -> None:
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(c_in, w, 3, padding=1),
            nn.BatchNorm2d(w),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(w, 2 * w, 3, padding=1),
            nn.BatchNorm2d(2 * w),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(2 * w, 4 * w, 3, padding=1),
            nn.BatchNorm2d(4 * w),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(4 * w, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).flatten(1))


class LSTMClassifier(nn.Module):
    def __init__(self, d_in: int = 16, hidden: int = 128, layers: int = 2, n_out: int = 5) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(torch.relu(self.proj(x)))
        return self.head(h[:, -1])


class TinyTransformer(nn.Module):
    def __init__(
        self, vocab: int = 1000, d: int = 256, heads: int = 4, layers: int = 4, n_out: int = 4, max_len: int = 512
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.emb(tokens) + self.pos[:, : tokens.shape[1]]
        h = self.encoder(h)
        return self.head(self.norm(h).mean(1))


class _DoubleConv(nn.Sequential):
    def __init__(self, a: int, b: int) -> None:
        super().__init__(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, c_in: int = 3, n_out: int = 2, w: int = 32) -> None:
        super().__init__()
        self.d1, self.d2, self.d3 = _DoubleConv(c_in, w), _DoubleConv(w, 2 * w), _DoubleConv(2 * w, 4 * w)
        self.bott = _DoubleConv(4 * w, 8 * w)
        self.u3, self.c3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), _DoubleConv(8 * w, 4 * w)
        self.u2, self.c2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), _DoubleConv(4 * w, 2 * w)
        self.u1, self.c1 = nn.ConvTranspose2d(2 * w, w, 2, 2), _DoubleConv(2 * w, w)
        self.out = nn.Conv2d(w, n_out, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.d1(x)
        x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2))
        b = self.bott(self.pool(x3))
        y = self.c3(torch.cat([self.u3(b), x3], 1))
        y = self.c2(torch.cat([self.u2(y), x2], 1))
        y = self.c1(torch.cat([self.u1(y), x1], 1))
        return self.out(y)


def build(name: str, **kw: Any) -> tuple[nn.Module, Any]:
    """Return (model, input_factory(batch_size, generator, device))."""

    def img(c: int, h: int) -> Any:
        return lambda b, g, dev: torch.randn(b, c, h, h, generator=g).to(dev)

    if name == "mlp":
        return MLP(), lambda b, g, dev: torch.randn(b, 1, 28, 28, generator=g).to(dev)
    if name == "cnn":
        return SmallCNN(), img(3, 32)
    if name == "resnet18":
        return torchvision.models.resnet18(weights=None, num_classes=kw.get("num_classes", 10)), img(3, kw.get("hw", 64))
    if name == "mobilenet_v3_small":
        return torchvision.models.mobilenet_v3_small(weights=None, num_classes=10), img(3, kw.get("hw", 64))
    if name == "mobilenet_v3_large":
        return torchvision.models.mobilenet_v3_large(weights=None, num_classes=10), img(3, kw.get("hw", 64))
    if name == "lstm":
        return LSTMClassifier(), lambda b, g, dev: torch.randn(b, 64, 16, generator=g).to(dev)
    if name == "transformer":
        return TinyTransformer(), lambda b, g, dev: torch.randint(0, 1000, (b, 128), generator=g).to(dev)
    if name == "unet":
        return UNet(w=kw.get("w", 32)), img(3, kw.get("hw", 64))
    # ---- larger models (v2 scaling experiments EXP-013/014; random init, no downloads)
    if name == "resnet50":
        return torchvision.models.resnet50(weights=None, num_classes=kw.get("num_classes", 10)), img(3, kw.get("hw", 224))
    if name == "vit_b_16":
        hw = kw.get("hw", 224)
        return torchvision.models.vit_b_16(weights=None, image_size=hw, num_classes=kw.get("num_classes", 10)), img(3, hw)
    if name in ("convnext_tiny", "swin_t", "efficientnet_b0"):
        hw = kw.get("hw", 224)
        return getattr(torchvision.models, name)(weights=None, num_classes=kw.get("num_classes", 10)), img(3, hw)
    if name == "transformer_base":
        seq = kw.get("seq", 256)
        m = TinyTransformer(d=768, heads=12, layers=12, max_len=max(512, seq))
        return m, lambda b, g, dev: torch.randint(0, 1000, (b, seq), generator=g).to(dev)
    raise KeyError(name)


def model_spec(entry: str | dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Config model entry -> (label, builder name, builder kwargs).

    An entry is either a builder name (``"resnet18"``) or a mapping such as
    ``{"name": "resnet50", "hw": 224, "batch": 16}``; ``batch`` and ``label`` are
    not passed to the builder."""
    if isinstance(entry, str):
        return entry, entry, {}
    kw = {k: v for k, v in entry.items() if k not in ("name", "label", "batch")}
    return str(entry.get("label", entry["name"])), str(entry["name"]), kw


MODELS = ["mlp", "cnn", "resnet18", "mobilenet_v3_small", "lstm", "transformer", "unet"]
