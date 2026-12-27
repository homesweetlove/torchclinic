"""CPU tests. Stub allocator counters exercise bookkeeping only, never device performance."""

import pytest
import torch
from torch import nn

from torchclinic.profilers import memory


def test_shared_storage_and_optimizer():
    model = nn.Linear(4, 2, bias=False)
    model.register_buffer("view_a", model.weight.detach()[0])
    model.register_buffer("view_b", model.weight.detach()[1])
    opt = torch.optim.Adam(model.parameters())
    size = model.weight.untyped_storage().nbytes()
    before = memory.static_memory(model, opt)
    assert before["buffers"]["value"] == size
    assert before["optimizer_state"]["kind"] == "estimated"
    model(torch.ones(1, 4)).sum().backward()
    opt.step()
    after = memory.static_memory(model, opt)
    assert after["gradients_existing"]["value"] == size
    assert after["optimizer_state"]["kind"] == "measured"
    assert after["optimizer_state"]["value"] == 2 * size


def test_retained_attributes_and_memory_notes():
    class Cache(nn.Module):
        def forward(self, x):
            self.cache = x.clone()
            return x

    result = memory.dynamic_memory(Cache(), torch.ones(2, dtype=torch.float32), torch.device("cpu"))
    assert result["retained_tensor_attributes"] == {"(root).cache": 8}
    assert "must not be summed" in memory.memory_model_note({"integrated": True})
    assert "Dedicated" in memory.memory_model_note({"type": "cuda"})


@pytest.fixture
def allocator(monkeypatch):
    # All tensors and operators stay on CPU. No device probes or GPU allocations.
    counters = {"allocated": 10, "peak": 20}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: counters["allocated"])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: counters["peak"])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (100, 200))
    return counters


def test_allocator_bookkeeping_and_hook_cleanup(allocator):
    model = nn.Sequential(nn.Linear(4, 1))
    x = torch.ones(1, 4)
    device = torch.device("cuda")
    with pytest.raises(ValueError, match="positive integer"):
        memory.dynamic_memory(model, x, device, repeats=0)
    assert memory.dynamic_memory(model, x, device, train_step=False, repeats=1)["inference_alloc_growth"]["value"] is None
    out = memory.dynamic_memory(model, x, device, repeats=2)
    assert out["inference_activation_peak"]["value"] == 10
    assert out["inference_alloc_growth"]["value"] == 0
    assert out["train_peak_above_base"]["value"] == 10
    assert out["train_trace"][-1] == ("after_backward", 0)

    def broken_loss(output):
        raise RuntimeError("loss failed")

    with pytest.raises(RuntimeError, match="loss failed"):
        memory.dynamic_memory(model, x, device, loss_fn=broken_loss)
    assert not any(m._forward_hooks for m in model.modules())


@pytest.mark.parametrize("batches,flat", [([1, 2], False), ([1, 2], True), ([1, 1], False), ([1, 2, 4], False)])
def test_scaling_fit_guards(allocator, batches, flat):
    def make_inputs(n):
        if n == 4:
            raise torch.cuda.OutOfMemoryError("injected")
        allocator["allocated"] = 10 + n
        allocator["peak"] = 20 if flat else 10 + 2 * n
        return torch.ones(n, 1)

    def release_input(module, args, output):
        allocator["allocated"] = 10

    model = nn.Identity()
    model.register_forward_hook(release_input)
    result = memory.batch_scaling(model, make_inputs, batches, torch.device("cuda"))
    fit = result["fit"]
    if batches == [1, 1]:
        assert fit is None
    elif flat or 4 in batches:
        assert fit["est_max_batch_in_free_memory"] is None
        if 4 in batches:
            assert not result["rows"][-1]["ok"]
    else:
        assert fit["bytes_per_sample"] == pytest.approx(2)
        assert fit["est_max_batch_in_free_memory"] > 0
