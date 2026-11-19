import io

import pytest
import torch
from torch.nn import functional as F

from complexity_ensemble.mamba import Mamba, MambaBlock
from complexity_ensemble.hydrology import build_hydrology_complex_expert


@pytest.mark.parametrize("length", [1, 3, 9])
def test_causality_and_gradients(length):
    torch.manual_seed(31)
    model = Mamba(6, hidden_dim=8, num_layers=2, hidden_d_ff=12).double()
    inputs = torch.randn(2, length + 3, 6, dtype=torch.double, requires_grad=True)
    prediction = model(inputs)
    torch.testing.assert_close(prediction[:, :length], model(inputs[:, :length]))
    changed = inputs.detach().clone()
    changed[:, length:] += 20
    torch.testing.assert_close(prediction[:, :length], model(changed)[:, :length])
    grad = torch.autograd.grad(prediction[:, :length].sum(), inputs, retain_graph=True)[0]
    assert torch.count_nonzero(grad[:, length:]) == 0
    prediction.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_block_matches_token_by_token_convolution_and_ssm():
    torch.manual_seed(13)
    block = MambaBlock(4, d_state=3, d_conv=4).double()
    inputs = torch.randn(2, 7, 4, dtype=torch.double)
    x, z = block.in_proj(inputs).chunk(2, -1)
    history = x.new_zeros(2, block.d_inner, 4)
    state = x.new_zeros(2, block.d_inner, block.d_state)
    expected = []
    for index in range(inputs.shape[1]):
        history = torch.cat((history[:, :, 1:], x[:, index, :, None]), -1)
        current = F.silu((history * block.conv1d.weight[:, 0]).sum(-1) + block.conv1d.bias)
        dt, b, c = block.x_proj(current).split((block.dt_rank, block.d_state, block.d_state), -1)
        dt = F.softplus(block.dt_proj(dt))
        state = state * torch.exp(dt[:, :, None] * -block.A_log.exp()) + dt[:, :, None] * b[:, None] * current[:, :, None]
        y = (state * c[:, None]).sum(-1) + block.D * current
        expected.append(block.out_proj(y * F.silu(z[:, index])))
    torch.testing.assert_close(block(inputs), torch.stack(expected, 1))


@pytest.mark.parametrize("static_dim", [0, 3])
def test_hydrology_training_and_checkpoint(static_dim):
    torch.manual_seed(7)
    kwargs = dict(hidden_dim=8, hidden_d_ff=12)
    model = build_hydrology_complex_expert("mamba", 7, 6, kwargs, static_dim=static_dim)
    inputs = torch.randn(4, 7, 6)
    static = torch.randn(4, static_dim) if static_dim else None
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = (model(inputs, static) - 1).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    output = model(inputs, static)
    assert output.shape == (4, 1) and torch.isfinite(output).all()
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = build_hydrology_complex_expert("mamba", 7, 6, kwargs, static_dim=static_dim)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(output, restored(inputs, static))
    if static_dim:
        with pytest.raises(ValueError, match="static_inputs"):
            model(inputs)
