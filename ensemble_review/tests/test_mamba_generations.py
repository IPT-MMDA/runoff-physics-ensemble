"""Check portable recurrences against independent dense/complex formulations."""
import io
import math
from dataclasses import asdict, replace

import pytest
import torch
from torch.nn import functional as F

from complexity_ensemble.hydrology import build_hydrology_complex_expert
from complexity_ensemble.mamba2 import Mamba2, Mamba2Block
from complexity_ensemble.mamba3 import Mamba3, Mamba3Block
from complexity_ensemble.configuration import config_from_mapping
from complexity_ensemble.regional import ForecastConfig, run_regional_experiment
from test_inference_noise import setup


def test_mamba2_matches_dense_ssd_formulation():
    torch.manual_seed(17)
    block = Mamba2Block(4, d_state=3, head_dim=2).double()
    inputs = torch.randn(2, 7, 4, dtype=torch.double, requires_grad=True)
    z, xbc, raw_dt = block.in_proj(inputs).split((8, 14, 4), -1)
    x, b, c = F.silu(block.conv1d(xbc.transpose(1, 2))[..., :7].transpose(1, 2)).split((8, 3, 3), -1)
    x = x.reshape(2, 7, 4, 2)
    dt = F.softplus(raw_dt + block.dt_bias)
    decay = torch.exp(-block.A_log.exp() * dt)
    expected = []
    for t in range(7):
        # Dense SSD: sum past values weighted by B_j dot C_t and intervening decay.
        y = block.D[:, None] * x[:, t]
        for j in range(t + 1):
            weight = decay[:, j + 1:t + 1].prod(1) * dt[:, j] * (b[:, j] * c[:, t]).sum(-1)[:, None]
            y = y + weight[:, :, None] * x[:, j]
        expected.append(y.flatten(1))
    gated = torch.stack(expected, 1) * F.silu(z)
    expected = block.out_proj(gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + 1e-5) * block.norm.weight)
    actual = block(inputs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs, retain_graph=True)[0],
                               torch.autograd.grad(expected.sum(), inputs)[0])


@pytest.mark.parametrize("rank", [1, 3])
def test_mamba3_matches_complex_state_dynamics(rank):
    torch.manual_seed(26)
    block = Mamba3Block(4, d_state=8, head_dim=2, mimo_rank=rank).double()
    inputs = torch.randn(2, 6, 4, dtype=torch.double, requires_grad=True)
    z, x, b, c, dt, a, trap, angles = block.in_proj(inputs).split((8, 8, rank * 8, rank * 8, 4, 4, 4, 2), -1)
    x, z = x.reshape(2, 6, 4, 2), z.reshape(2, 6, 4, 2)
    dt = F.softplus(dt + block.dt_bias)
    a = -torch.where(a >= 0, 1 + a, 1 / (1 - a)).clamp_min(1e-4)
    alpha, trap = (a * dt).exp(), trap.sigmoid()
    b, c = b.reshape(2, 6, rank, 1, 8), c.reshape(2, 6, rank, 1, 8)
    b = b * torch.rsqrt(b.square().mean(-1, keepdim=True) + 1e-5) * block.B_norm.weight + block.B_bias
    c = c * torch.rsqrt(c.square().mean(-1, keepdim=True) + 1e-5) * block.C_norm.weight + block.C_bias

    def complex_part(value):
        first = value[..., :4]
        real, imag = (first[..., ::2], first[..., 1::2]) if rank == 1 else first.chunk(2, -1)
        return torch.complex(real, imag)

    bc, cc = complex_part(b), complex_part(c)
    state = torch.zeros(2, 4, 2, 2, dtype=torch.cdouble)
    fixed_state = torch.zeros(2, 4, 2, 4, dtype=torch.double)
    old, fixed_old = torch.zeros_like(state), torch.zeros_like(fixed_state)
    outputs = []
    for t in range(6):
        value, gate = x[:, t, None], z[:, t, None]
        if rank > 1:
            value, gate = value * block.mimo_x, gate * block.mimo_z
        injection = torch.einsum("brhp,brhn->bhpn", value.to(torch.cdouble), bc[:, t])
        fixed = torch.einsum("brhp,brhn->bhpn", value, b[:, t, :, :, 4:])
        # Work in local complex coordinates, instead of rotating B/C by a prefix sum.
        phase = torch.exp(-1j * angles[:, t].tanh()[:, None] * dt[:, t, :, None] * math.pi)[:, :, None]
        scale = alpha[:, t, :, None, None]
        beta = ((1 - trap[:, t]) * dt[:, t] * alpha[:, t])[:, :, None, None]
        gamma = (trap[:, t] * dt[:, t])[:, :, None, None]
        state = scale * phase * state + beta * phase * old + gamma * injection
        fixed_state = scale * fixed_state + beta * fixed_old + gamma * fixed
        y = torch.einsum("bhpn,brhn->brhp", state, cc[:, t].conj()).real
        y = y + torch.einsum("bhpn,brhn->brhp", fixed_state, c[:, t, :, :, 4:])
        y = (y + block.D[None, None, :, None] * value) * F.silu(gate)
        outputs.append((y * block.mimo_o if rank > 1 else y).sum(1).flatten(1))
        old, fixed_old = injection, fixed
    expected = block.out_proj(torch.stack(outputs, 1))
    actual = block(inputs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs, retain_graph=True)[0],
                               torch.autograd.grad(expected.sum(), inputs)[0])


@pytest.mark.parametrize("model_class,kwargs", [(Mamba2, {}), (Mamba3, {}), (Mamba3, {"mimo_rank": 4})])
def test_causality_checkpoint_and_gradients(model_class, kwargs):
    torch.manual_seed(31)
    model = model_class(6, hidden_dim=8, num_layers=2, hidden_d_ff=12, **kwargs).double()
    inputs = torch.randn(2, 8, 6, dtype=torch.double, requires_grad=True)
    output = model(inputs)
    torch.testing.assert_close(output[:, :4], model(inputs[:, :4]))
    changed = inputs.detach().clone()
    changed[:, 4:] += 20
    torch.testing.assert_close(output[:, :4], model(changed)[:, :4])
    grad = torch.autograd.grad(output[:, :4].sum(), inputs, retain_graph=True)[0]
    assert torch.count_nonzero(grad[:, 4:]) == 0
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = model_class(6, hidden_dim=8, num_layers=2, hidden_d_ff=12, **kwargs).double()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(output, restored(inputs))


@pytest.mark.parametrize("architecture", ["mamba2", "mamba3"])
@pytest.mark.parametrize("static_dim", [0, 3])
def test_expert_regression_training_and_static_context(architecture, static_dim):
    torch.manual_seed(7)
    model = build_hydrology_complex_expert(architecture, 7, 6, {"hidden_dim": 8}, static_dim=static_dim)
    inputs = torch.randn(4, 7, 6)
    static = torch.randn(4, static_dim) if static_dim else None
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    loss = (model(inputs, static) - 1).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert model(inputs, static).shape == (4, 1)
    if static_dim:
        with pytest.raises(ValueError, match="static_inputs"):
            model(inputs)
        assert not torch.allclose(model(inputs, static), model(inputs, static + 1))


@pytest.mark.parametrize("architecture,updates", [("mamba2", {"mamba_head_dim": 3}),
    ("mamba3", {"mamba_state_size": 2}), ("mamba3", {"mamba3_mimo_rank": 0}),
    ("mamba2", {"mamba_state_size": 0}), ("mamba3", {"mamba_hidden_size": 0})])
def test_configuration_roundtrip_and_invalid_dimensions(architecture, updates):
    config, _, _ = setup()
    config = replace(config, model=replace(config.model, complex_expert=architecture))
    restored = config_from_mapping(asdict(config))
    restored.validate()
    assert restored.model == config.model
    with pytest.raises(ValueError):
        replace(config, model=replace(config.model, **updates)).validate()


@pytest.mark.parametrize("architecture", ["mamba2", "mamba3"])
def test_rolling_forecasts_and_inference_noise(architecture):
    config, catalog, series = setup()
    config = replace(config, model=replace(config.model, complex_expert=architecture, mamba3_mimo_rank=2),
                     hyperparameters=replace(config.hyperparameters, physics_weight=0., inference_noise_levels=(0., .2)),
                     forecast=ForecastConfig("rolling", 3))
    result = run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    assert not result.failures
    assert result.predictions
    assert set(result.forecast_metrics) == {"1", "2", "3"}
    assert len(result.inference_noise_evaluation["levels"]) == 2
    assert result.inference_noise_evaluation["levels"][0]["aggregate"] != result.inference_noise_evaluation["levels"][1]["aggregate"]
    assert result.resolved_config["model_implementation"]["backend"] == "portable_pytorch_sequential"
