import pytest
import torch
from torch import nn

CUDA = torch.cuda.is_available()


def cuda_only(test):
    marked = pytest.mark.cuda(test)
    return pytest.mark.skipif(not CUDA, reason="CUDA not available")(marked)


def pytest_addoption(parser):
    parser.addoption("--require-cuda", action="store_true", help="Fail before collection when CUDA is unavailable")


def pytest_configure(config):
    if config.getoption("--require-cuda") and not CUDA:
        raise pytest.UsageError("CUDA was required but torch.cuda.is_available() returned False")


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
