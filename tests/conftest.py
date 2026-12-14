import pytest
import torch
from torch import nn

CUDA = torch.cuda.is_available()
cuda_only = pytest.mark.skipif(not CUDA, reason="CUDA not available")


class Block(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.fc = nn.Linear(d, d)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.fc(x)) + x


class Nested(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.inp = nn.Linear(8, d)
        self.b1 = Block(d)
        self.b2 = Block(d)
        self.out = nn.Linear(d, 4)

    def forward(self, x):
        return self.out(self.b2(self.b1(self.inp(x))))


@pytest.fixture
def nested():
    torch.manual_seed(0)
    return Nested()


def checksum(model):
    return {n: p.detach().clone() for n, p in model.state_dict().items()}
