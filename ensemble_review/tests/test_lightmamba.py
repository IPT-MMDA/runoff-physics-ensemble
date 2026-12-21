import io

import pytest
import torch

from complexity_ensemble.hydrology import build_hydrology_complex_expert
from complexity_ensemble.lightmamba import LightMamba, MultiPathMamba
from complexity_ensemble.mamba import MambaBlock


def test_paths_are_independent_and_smaller_than_full_width_mamba():
    torch.manual_seed(19)
    mixer = MultiPathMamba(16)
    inputs = torch.randn(2, 7, 16)
    changed = inputs.clone()
    changed[..., 8:] += torch.randn_like(changed[..., 8:])
    torch.testing.assert_close(mixer(inputs)[..., :8], mixer(changed)[..., :8])
    assert not torch.allclose(mixer(inputs)[..., 8:], mixer(changed)[..., 8:])
    assert sum(p.numel() for p in mixer.parameters()) < sum(p.numel() for p in MambaBlock(16).parameters())


@pytest.mark.parametrize("length", [1, 7])
@pytest.mark.parametrize("static_dim", [0, 3])
def test_training_gradients_and_checkpoint(length, static_dim):
    torch.manual_seed(7)
    kwargs = dict(hidden_dim=8, hidden_d_ff=12)
    model = build_hydrology_complex_expert("lightmamba", length, 6, kwargs, static_dim=static_dim)
    inputs = torch.randn(4, length, 6, requires_grad=True)
    static = torch.randn(4, static_dim, requires_grad=True) if static_dim else None
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    optimizer.zero_grad()
    loss = (model(inputs, static) - 1).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert torch.isfinite(inputs.grad).all()
    if static_dim:
        assert torch.isfinite(static.grad).all() and torch.count_nonzero(static.grad)
    optimizer.step()
    output = model(inputs, static)
    assert output.shape == (4, 1) and torch.isfinite(output).all()
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = build_hydrology_complex_expert("lightmamba", length, 6, kwargs, static_dim=static_dim)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(output, restored(inputs, static))
    if static_dim:
        with pytest.raises(ValueError, match="static_inputs"):
            model(inputs)


def test_constant_windows_preserve_level_and_static_context():
    torch.manual_seed(31)
    model = LightMamba(2, hidden_dim=8, hidden_d_ff=12, context_dim=3).double()
    inputs = torch.ones(2, 5, 2, dtype=torch.double, requires_grad=True)
    context = torch.zeros(2, 3, dtype=torch.double, requires_grad=True)
    baseline = model(inputs, context)
    assert torch.isfinite(baseline).all()
    assert not torch.allclose(baseline, model(inputs + 10, context))
    assert not torch.allclose(baseline, model(inputs, context + 10))
    baseline.sum().backward()
    assert torch.isfinite(inputs.grad).all() and torch.count_nonzero(inputs.grad)
    assert torch.isfinite(context.grad).all() and torch.count_nonzero(context.grad)


def test_forecasts_do_not_depend_on_other_batch_windows():
    torch.manual_seed(11)
    model = LightMamba(3)
    inputs = torch.randn(3, 7, 3)
    torch.testing.assert_close(model(inputs)[:1], model(inputs[:1]))


@pytest.mark.parametrize("kwargs", [
    {"hidden_dim": 7}, {"num_paths": 0}, {"num_paths": 3},
    {"num_layers": 0}, {"context_dim": -1},
])
def test_invalid_dimensions(kwargs):
    with pytest.raises(ValueError):
        LightMamba(3, **kwargs)


def test_invalid_input_shapes():
    model = LightMamba(3)
    for inputs in (torch.ones(2, 3), torch.ones(2, 0, 3), torch.ones(2, 5, 4)):
        with pytest.raises(ValueError, match="expects"):
            model(inputs)


def test_small_model_learns_a_sequence_target():
    torch.manual_seed(23)
    model = LightMamba(2, hidden_dim=8, hidden_d_ff=12)
    inputs = torch.randn(16, 5, 2)
    target = inputs[:, -1, :1] + inputs[:, :, 1:2].mean(1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    initial = (model(inputs) - target).square().mean().item()
    for _ in range(40):
        optimizer.zero_grad()
        loss = (model(inputs) - target).square().mean()
        loss.backward()
        optimizer.step()
    assert (model(inputs) - target).square().mean().item() < initial * 0.3
