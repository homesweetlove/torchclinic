"""Offline demo. Run from the repository root after installing TorchClinic."""

import torch
from torch import nn

import torchclinic


class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.features = nn.Sequential(nn.ReLU(), nn.Conv2d(16, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        return self.classifier(self.features(self.stem(x)).flatten(1))


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = ImageClassifier()
    sample_input = torch.randn(8, 3, 64, 64)
    report = torchclinic.diagnose(model, sample_input)
    report.show()
    report.save("docs/demo.html")
    report.save("docs/assets/demo.json")
