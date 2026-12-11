"""Discrete-time PINN residuals for the established KAN benchmark equations.

The network predicts boundary states, rather than obtaining states by running
a simulator. Published daily transition equations constrain those predictions
by soft residuals. Routing queues are states too. All operations retain torch
gradients; the existing NumPy simulators remain independent reference oracles.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .kan_benchmarks import HBV_PARAMETERS, GR4J_PARAMETERS


def hbv_weights(maxbas: torch.Tensor) -> torch.Tensor:
    t = torch.arange(8, device=maxbas.device, dtype=maxbas.dtype) / maxbas[..., None]
    cdf = torch.where(t < .5, 2 * t.square(), 1 - 2 * (1 - t).square())
    cdf = torch.where(t >= 1, torch.ones_like(cdf), cdf)
    return cdf[..., 1:] - cdf[..., :-1]


def gr4j_weights(x4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.arange(21, device=x4.device, dtype=x4.dtype) / x4[..., None]
    s1 = t.clamp(max=1).pow(2.5)
    s2 = torch.where(t <= 1, .5 * t.clamp(max=1).pow(2.5),
                     1 - .5 * (2 - t).clamp_min(0).pow(2.5))
    return s1[..., 1:] - s1[..., :-1], s2[..., 1:] - s2[..., :-1]


def route(queue: torch.Tensor, weights: torch.Tensor,
          inflow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    queued = queue + weights * inflow[..., None]
    return torch.cat((queued[..., 1:], torch.zeros_like(queued[..., :1])), -1), queued[..., 0]


def hbv_step(state: torch.Tensor, weather: torch.Tensor,
             parameters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """HBV-light equations; state = snow, liquid snow, soil, upper, lower, UH[7]."""
    tt, cfmax, scf, cfr, cwh, fc, lp, beta, perc, uzl, k0, k1, k2, maxbas = parameters.unbind(-1)
    snow, snow_water, soil, upper, lower = state[..., :5].unbind(-1)
    precip, temp, pet = weather.unbind(-1)
    snowfall = torch.where(temp < tt, precip * scf, 0.)
    rainfall = torch.where(temp < tt, 0., precip)
    snow = snow + snowfall
    melt = torch.minimum(snow, cfmax * (temp - tt).clamp_min(0))
    snow = snow - melt
    snow_water = snow_water + rainfall + melt
    freeze = torch.minimum(snow_water, cfr * cfmax * (tt - temp).clamp_min(0))
    snow, snow_water = snow + freeze, snow_water - freeze
    liquid = (snow_water - cwh * snow).clamp_min(0)
    snow_water = snow_water - liquid
    recharge = liquid * (soil / fc).clamp_min(1e-12).pow(beta)
    soil = soil + liquid - recharge
    recharge = recharge + (soil - fc).clamp_min(0)
    soil = torch.minimum(soil, fc)
    soil = soil - torch.minimum(soil, pet * (soil / (lp * fc)).clamp(max=1))
    upper = upper + recharge
    percolation = torch.minimum(upper, perc)
    upper, lower = upper - percolation, lower + percolation
    q0 = torch.minimum(upper, k0 * (upper - uzl).clamp_min(0))
    upper = upper - q0
    q1 = k1 * upper
    upper = upper - q1
    q2 = k2 * lower
    lower = lower - q2
    queue, discharge = route(state[..., 5:], hbv_weights(maxbas), q0 + q1 + q2)
    return torch.cat((torch.stack((snow, snow_water, soil, upper, lower), -1), queue), -1), discharge


def gr4j_step(state: torch.Tensor, weather: torch.Tensor, parameters: torch.Tensor,
              snow_threshold: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """GR4J + original single-layer CemaNeige; states include both UH queues."""
    x1, x2, x3, x4, ctg, kf = parameters.unbind(-1)
    snow, thermal, production, routing = state[..., :4].unbind(-1)
    precip, temp, pet = weather.unbind(-1)
    solid = precip * ((3 - temp) / 4).clamp(0, 1)
    snow = snow + solid
    thermal = (ctg * thermal + (1 - ctg) * temp).clamp(max=0)
    potential_melt = torch.where(thermal == 0, torch.minimum(snow, kf * temp.clamp_min(0)), 0.)
    melt = (.1 + .9 * (snow / snow_threshold).clamp(max=1)) * potential_melt
    snow = snow - melt
    liquid = precip - solid + melt
    pn, en = (liquid - pet).clamp_min(0), (pet - liquid).clamp_min(0)
    ratio = production / x1
    wet, dry = torch.tanh(pn / x1), torch.tanh(en / x1)
    ps = x1 * (1 - ratio.square()) * wet / (1 + ratio * wet)
    es = production * (2 - ratio) * dry / (1 + (1 - ratio) * dry)
    production = production + ps - es
    percolation = production * (1 - (1 + (production / (2.25 * x1)).pow(4)).pow(-.25))
    production = production - percolation
    effective = pn - ps + percolation
    w1, w2 = gr4j_weights(x4)
    queue1, q9 = route(state[..., 4:24], w1, .9 * effective)
    queue2, q1 = route(state[..., 24:44], w2, .1 * effective)
    exchange = x2 * (routing / x3).clamp_min(1e-12).pow(3.5)
    routing = (routing + q9 + exchange).clamp_min(0)
    qr = routing * (1 - (1 + (routing / x3).pow(4)).pow(-.25))
    routing = routing - qr
    discharge = qr + (q1 + exchange).clamp_min(0)
    return torch.cat((torch.stack((snow, thermal, production, routing), -1), queue1, queue2), -1), discharge


class HydrologyStatePINN(nn.Module):
    """Joint auxiliary state network and bounded physical coefficients.

    A causal GRU infers end-of-day states for the supplied history; a terminal
    head predicts the target-day states. The initial boundary is inferred from
    history, not forced empty. Parameters are constant in time: a regional
    vector, optionally adjusted by static basin attributes. State residuals are
    scaled by fixed reference magnitudes, not learned denominators.
    """

    def __init__(self, name: str, feature_count: int, static_dim: int = 0,
                 hidden_dim: int = 16) -> None:
        super().__init__()
        if name not in {"hbv", "gr4j_cemaneige"}:
            raise ValueError("State PINN must be hbv or gr4j_cemaneige")
        self.name, self.static_dim = name, static_dim
        self.specs = HBV_PARAMETERS if name == "hbv" else GR4J_PARAMETERS
        initial, low, high, logarithmic = [], [], [], []
        for _, lo, hi, default, is_log in self.specs:
            fraction = math.log(default / lo) / math.log(hi / lo) if is_log else (default - lo) / (hi - lo)
            fraction = min(max(fraction, 1e-5), 1 - 1e-5)
            initial.append(math.log(fraction / (1 - fraction)))
            low.append(lo); high.append(hi); logarithmic.append(is_log)
        self.raw_parameters = nn.Parameter(torch.tensor(initial))
        self.register_buffer("lower", torch.tensor(low))
        self.register_buffer("upper", torch.tensor(high))
        self.register_buffer("logarithmic", torch.tensor(logarithmic))
        self.parameter_context = nn.Linear(static_dim, len(self.specs), bias=False) if static_dim else None
        if self.parameter_context is not None:
            nn.init.zeros_(self.parameter_context.weight)
        scales = ([100., 10., 250., 50., 100.] + [10.] * 7 if name == "hbv" else
                  [100., 5., 350., 90.] + [10.] * 40)
        self.register_buffer("state_scale", torch.tensor(scales))
        self.encoder = nn.GRU(feature_count + static_dim, hidden_dim, batch_first=True)
        self.state_head = nn.Linear(hidden_dim, len(scales))
        self.terminal_head = nn.Linear(hidden_dim, len(scales))
        for head in (self.state_head, self.terminal_head):
            nn.init.normal_(head.weight, std=.01)
            nn.init.constant_(head.bias, -2.)

    def physical_parameters(self, inputs: torch.Tensor,
                            static_inputs: torch.Tensor | None = None) -> torch.Tensor:
        raw = self.raw_parameters.expand(inputs.shape[0], -1)
        if self.parameter_context is not None:
            if static_inputs is None or static_inputs.shape != (inputs.shape[0], self.static_dim):
                raise ValueError("State PINN requires the configured static_inputs")
            raw = raw + self.parameter_context(static_inputs)
        fraction = raw.sigmoid()
        # Avoid log of negative lower bounds in the unselected torch.where branch.
        log_low, log_high = self.lower.clamp_min(1e-12).log(), self.upper.clamp_min(1e-12).log()
        return torch.where(self.logarithmic,
                           torch.exp(log_low + fraction * (log_high - log_low)),
                           self.lower + fraction * (self.upper - self.lower))

    def predict_states(self, inputs: torch.Tensor, static_inputs: torch.Tensor | None = None
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        parameters = self.physical_parameters(inputs, static_inputs)
        context = inputs
        if self.static_dim:
            context = torch.cat((inputs, static_inputs[:, None].expand(-1, inputs.shape[1], -1)), -1)
        encoded, _ = self.encoder(context)
        raw = torch.cat((self.state_head(encoded), self.terminal_head(encoded[:, -1:])), 1)
        positive = F.softplus(raw) * self.state_scale
        columns = list(positive.unbind(-1))
        if self.name == "hbv":
            columns[2] = raw[..., 2].sigmoid() * parameters[:, None, 5]
        else:
            columns[1] = -F.softplus(raw[..., 1]) * self.state_scale[1]
            columns[2] = raw[..., 2].sigmoid() * parameters[:, None, 0]
        return torch.stack(columns, -1), parameters

    def residual_components(self, prediction: torch.Tensor, inputs: torch.Tensor,
                            weather: torch.Tensor, discharge_scale: torch.Tensor,
                            static_inputs: torch.Tensor | None = None,
                            snow_threshold: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if weather.shape != (*inputs.shape[:2], 3):
            raise ValueError("PINN weather must be [batch, sequence, P/T/PET], aligned one day after input rows")
        if not torch.isfinite(weather).all() or (weather[..., (0, 2)] < 0).any():
            raise ValueError("PINN weather must be finite with nonnegative precipitation and PET")
        states, parameters = self.predict_states(inputs, static_inputs)
        if self.name == "hbv":
            expected, q = hbv_step(states[:, :-1], weather, parameters[:, None])
        else:
            if snow_threshold is None:
                raise ValueError("CemaNeige requires a training-weather snow threshold for every sample")
            if (snow_threshold.shape != (inputs.shape[0],) or not torch.isfinite(snow_threshold).all()
                    or (snow_threshold <= 0).any()):
                raise ValueError("CemaNeige snow thresholds must be finite positive training-weather values")
            expected, q = gr4j_step(states[:, :-1], weather, parameters[:, None],
                                   snow_threshold.reshape(-1, 1).clamp_min(1e-6))
        return {"state": (states[:, 1:] - expected) / self.state_scale,
                "discharge": prediction.reshape(-1) - q[:, -1] / discharge_scale,
                "states": states, "parameters": parameters}

    def forward(self, prediction: torch.Tensor, inputs: torch.Tensor,
                weather: torch.Tensor, discharge_scale: torch.Tensor,
                static_inputs: torch.Tensor | None = None,
                snow_threshold: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.residual_components(prediction, inputs, weather, discharge_scale,
                                            static_inputs, snow_threshold)
        error = residual["state"].square().mean((1, 2)) + residual["discharge"].square()
        return (error + 1e-12).sqrt()
