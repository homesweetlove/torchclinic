import torch
from conftest import cuda_only
from torch import nn

from torchclinic.profilers.census import OpCensus


def test_linear_flops_exact():
    m = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
    c = OpCensus(m)
    c.run(torch.randn(7, 10))
    s = c.summary()
    assert s["exclusive"]["0"]["flops"] == 2 * 7 * 10 * 20
    assert s["exclusive"]["2"]["flops"] == 2 * 7 * 20 * 5
    assert s["exclusive"]["1"]["flops_pointwise"] == 7 * 20
    assert s["inclusive"]["(root)"]["flops"] == 2 * 7 * (10 * 20 + 20 * 5)
    assert s["total"]["saved_bytes"] > 0


def test_conv_flops_exact():
    m = nn.Conv2d(3, 8, 3, padding=1, bias=False)
    c = OpCensus(m)
    c.run(torch.randn(2, 3, 16, 16))
    assert c.summary()["exclusive"]["(root)"]["flops"] == 2 * 2 * 8 * 16 * 16 * 3 * 3 * 3


class Copier(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(8, 8)

    def forward(self, x):
        y = x.t().contiguous().t().clone()
        return self.l(y)


def test_same_device_copies_detected():
    c = OpCensus(Copier())
    c.run(torch.randn(4, 8))
    ex = c.summary()["exclusive"]["(root)"]
    assert ex["copy_ops"] >= 2 and ex["copy_bytes"] >= 2 * 4 * 8 * 4


@cuda_only
def test_cross_device_transfer_detected():
    class Xfer(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(8, 8)

        def forward(self, x):
            return self.l(x.cpu().cuda())

    m = Xfer().cuda()
    c = OpCensus(m)
    c.run(torch.randn(4, 8, device="cuda"))
    ex = c.summary()["exclusive"]["(root)"]
    assert ex["xfer_ops"] == 2 and ex["xfer_bytes"] == 2 * 4 * 8 * 4


def test_census_does_not_keep_model_alive() -> None:
    """Regression (EXP-001): the saved-activation pass leaked the model via an
    autograd reference cycle."""
    import gc
    import weakref

    import torch
    from torch import nn

    from torchclinic.profilers.census import OpCensus

    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    ref = weakref.ref(m)
    c = OpCensus(m)
    c.run(torch.randn(4, 8), saved_activations=True)
    saved = c.summary()["total"]["saved_bytes"]
    del c, m
    gc.collect()
    assert ref() is None
    assert saved > 0
