"""Source-only symbolic flux distillation and low-data catchment adaptation.

This module deliberately does not use regional experiment KAN corrections.
States are simulated continuously; measured discharge is only a training label.
"""
from __future__ import annotations

import copy
import csv
import io
import importlib.util
import json
import math
import random
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path

import torch
from torch import nn

from .devices import DEVICE_CHOICES, resolve_device
from .kan_masking import monthly_week_dates
from .hydropower_cohort import HYDROPOWER_50_BASINS
from .kan_benchmarks import BENCHMARK_MODELS, TRANSFER_BENCHMARK_MODELS

COMPARISON_MODELS = tuple(
    f"{architecture}_{scope}_target"
    for architecture in ("pinnmamba", "mlp", "lstm") for scope in ("source", "target", "mixed")
) + ("kan_pure", "kan_tuned")
DEFAULT_COMPARISON_MODELS = COMPARISON_MODELS
COMPARISON_MODELS += tuple(f"mamba_{scope}_target" for scope in ("source", "target", "mixed")) + ("kan_complex",)
COMPARISON_MODELS += BENCHMARK_MODELS
BASE_SYMBOLIC_LIBRARY = ("x", "x^2", "tanh")
COMPLEX_SYMBOLIC_LIBRARY = (*BASE_SYMBOLIC_LIBRARY, "x^3", "abs")
LOCALLY_CALIBRATED_KAN_MODELS = ("kan_tuned", "kan_complex")
BASE_PARAMETER_NAMES = ("capacity_mm", "melt_mm_day_c", "runoff_logit_offset")
DIVERSION_PARAMETER_NAMES = ("diversion_fraction", "diversion_capacity_mm_day")
COHORT_ROLES = ("source_basins", "validation_basins", "target_basins")
KAN_COHORT_PRESETS = (
    {"id": "set_1", "name": "Set 1 · good_metrics",
     "source_basins": ["2009", "2011", "2016", "2019", "2024", "2150", "2141", "2152", "2151"],
     "validation_basins": ["2029", "2030", "2044", "2033", "2053"],
     "target_basins": ["2068", "2327", "2321"]},
    {"id": "set_2", "name": "Set 2 · Plessur / Thur / Maggia",
     "source_basins": ["2056", "2078", "2084", "2099", "2102", "2104", "2117", "2243", "2265"],
     "validation_basins": ["2063", "2085", "2106", "2119", "2160"],
     "target_basins": ["2185", "2303", "2475"]},
    {"id": "set_3", "name": "Set 3 · Emme / Kander / Moesa",
     "source_basins": ["2187", "2352", "2372", "2387", "2418", "2473", "2494", "2602", "2620"],
     "validation_basins": ["2203", "2346", "2351", "2481", "2606"],
     "target_basins": ["2155", "2469", "2420"]},
    {"id": "set_4", "name": "Set 4 · Hydropower 50 · 35 train / 10 validation / 5 prediction",
     "source_basins": list(HYDROPOWER_50_BASINS[:35]),
     "validation_basins": list(HYDROPOWER_50_BASINS[35:45]),
     "target_basins": list(HYDROPOWER_50_BASINS[45:])},
)


def cohort_preset_selected(preset, cohorts):
    """A checkbox represents a complete, correctly assigned preset, plus any extras."""
    if preset["id"] == "set_4":
        return ([len(cohorts[role]) for role in COHORT_ROLES] == [35, 10, 5] and
                set().union(*(cohorts[role] for role in COHORT_ROLES)) == set(HYDROPOWER_50_BASINS))
    return all(set(preset[role]) <= set(cohorts[role]) and
               all(not (set(preset[role]) & set(cohorts[other])) for other in COHORT_ROLES if other != role)
               for role in COHORT_ROLES)


def apply_cohort_preset(preset_id, enabled, cohorts, available):
    """Add/remove one preset, retaining manual extras and other selected sets."""
    preset = next((p for p in KAN_COHORT_PRESETS if p["id"] == preset_id), None)
    if preset is None:
        raise ValueError("Unknown KAN basin preset")
    members = set().union(*(preset[role] for role in COHORT_ROLES))
    missing = sorted(members - set(available))
    if enabled and missing:
        raise ValueError("Preset unavailable for this dataset: " + ", ".join(missing))
    if enabled and preset_id == "set_4":
        return {role: list(preset[role]) for role in COHORT_ROLES}
    # Move preset gauges out of manually assigned conflicting roles as well.
    return {role: list(dict.fromkeys([b for b in cohorts[role] if b not in members] +
                                    (preset[role] if enabled else []))) for role in COHORT_ROLES}


def shuffle_hydropower_split(cohorts, available, *, rng=None):
    """Replace all roles with a fresh, disjoint 35/10/5 split of the fixed pool."""
    apply_cohort_preset("set_4", True, cohorts, available)
    basins = list(HYDROPOWER_50_BASINS)
    (rng or random.SystemRandom()).shuffle(basins)
    result = dict(zip(COHORT_ROLES, (basins[:35], basins[35:45], basins[45:])))
    if all(set(result[role]) == set(cohorts[role]) for role in COHORT_ROLES):
        result["source_basins"][0], result["target_basins"][0] = result["target_basins"][0], result["source_basins"][0]
    return result


@dataclass(frozen=True)
class CaseStudyConfig:
    source_basins: tuple[str, ...] = ()
    validation_basins: tuple[str, ...] = ()
    target_basins: tuple[str, ...] = ()
    train_start: str = "2010-01-01"
    train_end: str = "2016-12-31"
    validation_start: str = "2017-01-01"
    validation_end: str = "2018-12-31"
    test_start: str = "2019-01-01"
    test_end: str = "2020-12-31"
    observation_policy: str = "monthly_week"
    observation_budgets: tuple[int, ...] = (30, 90, 180)
    target_observation_budgets: dict[str, tuple[int, ...]] = field(default_factory=dict)
    seeds: tuple[int, ...] = (0,)
    warmup_days: int = 365
    minimum_source_days: int = 3
    teacher_epochs: int = 20
    adaptation_epochs: int = 30
    teacher_width: int = 12
    learning_rate: float = 0.01
    kan_candidates: int = 3
    kan_steps: int = 50
    kan_grid: int = 3
    kan_hidden: int = 2
    max_formula_ops: int = 150
    max_distillation_samples_per_basin: int = 512
    sparsity_weight: float = 0.001
    device: str = "auto"
    selected_models: tuple[str, ...] = DEFAULT_COMPARISON_MODELS
    feature_isolation: bool = False
    diversion_enabled: bool = False
    neural_epochs: int = 20
    sequence_length: int = 30
    neural_batch_size: int = 64
    mlp_widths: tuple[int, ...] = (64, 64)
    mamba_hidden_size: int = 16
    mamba_layers: int = 1
    mamba_feed_forward_size: int = 64
    lstm_hidden_size: int = 32
    lstm_layers: int = 1
    benchmark_iterations: int = 60
    benchmark_population: int = 6

    def validate(self, *, require_cohorts=True):
        if self.observation_policy not in {"monthly_week", "first_n"}:
            raise ValueError("Observation policy must be monthly_week or first_n")
        if self.device not in DEVICE_CHOICES:
            raise ValueError(f"Device must be one of {DEVICE_CHOICES}")
        if type(self.feature_isolation) is not bool:
            raise ValueError("Feature isolation must be a boolean")
        if type(self.diversion_enabled) is not bool:
            raise ValueError("Diversion enabled must be a boolean")
        if (not self.selected_models and not self.feature_isolation) or len(set(self.selected_models)) != len(self.selected_models) or set(self.selected_models) - set(COMPARISON_MODELS):
            raise ValueError("Select at least one unique comparison model from the supported variants")
        cohorts = [self.source_basins, self.validation_basins, self.target_basins]
        required = (self.needs_sources(), self.needs_source_validation(), True)
        if require_cohorts and any((needed and not c) or len(c) != len(set(c)) for c, needed in zip(cohorts, required)):
            raise ValueError("Choose nonempty required cohorts without duplicates: targets always, sources for source/mixed/KAN models or feature isolation, source-validation for KAN, conceptual transfer or feature isolation")
        if require_cohorts and any(set(cohorts[i]) & set(cohorts[j]) for i in range(3) for j in range(i)):
            raise ValueError("Source, source-validation and target basins must be disjoint")
        days = [date.fromisoformat(getattr(self, name)) for name in (
            "train_start", "train_end", "validation_start", "validation_end", "test_start", "test_end")]
        if not (days[0] <= days[1] < days[2] <= days[3] < days[4] <= days[5]):
            raise ValueError("Training, validation and test periods must be chronological and disjoint")
        positive = ("warmup_days", "minimum_source_days", "teacher_epochs", "adaptation_epochs",
                    "teacher_width", "kan_candidates", "kan_steps", "kan_grid", "kan_hidden",
                    "max_formula_ops", "max_distillation_samples_per_basin", "neural_epochs", "sequence_length",
                    "neural_batch_size", "mamba_hidden_size", "mamba_layers", "mamba_feed_forward_size", "lstm_hidden_size", "lstm_layers",
                    "benchmark_iterations", "benchmark_population")
        if any(type(getattr(self, k)) is not int or getattr(self, k) < 1 for k in positive):
            raise ValueError("Step counts, widths, sample limits and warm-up must be positive integers")
        if not self.mlp_widths or any(type(v) is not int or v < 1 for v in self.mlp_widths):
            raise ValueError("MLP widths must be positive integers")
        if self.needs_neural() and self.warmup_days < self.sequence_length - 1:
            raise ValueError("Warm-up must cover sequence_length minus one weather days")
        if not self.observation_budgets or any(type(v) is not int or v < 3 for v in self.observation_budgets):
            raise ValueError("Observation budgets must contain integers of at least three days")
        if tuple(sorted(set(self.observation_budgets))) != self.observation_budgets:
            raise ValueError("Observation budgets must be unique and increasing")
        if self.minimum_source_days < 3:
            raise ValueError("Source fitting requires at least three observations")
        if require_cohorts and set(self.target_observation_budgets) - set(self.target_basins):
            raise ValueError("Custom observation budgets must refer to selected target catchments")
        for budgets in self.target_observation_budgets.values():
            if not budgets or any(type(v) is not int or v < 3 for v in budgets):
                raise ValueError("Each target budget must contain integers of at least three observations")
            if tuple(sorted(set(budgets))) != tuple(budgets):
                raise ValueError("Each target's budgets must be unique and increasing")
        if not self.seeds or any(type(v) is not int or v < 0 for v in self.seeds) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Choose unique nonnegative integer seeds")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive and finite")
        if not math.isfinite(self.sparsity_weight) or self.sparsity_weight < 0:
            raise ValueError("Sparsity weight must be finite and nonnegative")

    def budgets_for(self, basin):
        return self.target_observation_budgets.get(basin, self.observation_budgets)

    def needs_kan(self):
        return any(m.startswith("kan_") for m in self.selected_models)

    def needs_teacher(self):
        return self.needs_kan() or self.feature_isolation

    def needs_source_validation(self):
        return self.needs_teacher() or any(m in TRANSFER_BENCHMARK_MODELS for m in self.selected_models)

    def needs_neural(self):
        return any(not m.startswith("kan_") and m not in BENCHMARK_MODELS for m in self.selected_models)

    def needs_sources(self):
        return self.needs_teacher() or any("_source_" in m or "_mixed_" in m for m in self.selected_models)

    def needs_target_labels(self):
        return self.feature_isolation or any(m in LOCALLY_CALIBRATED_KAN_MODELS or "_target_target" in m or "_mixed_" in m or
            (m in TRANSFER_BENCHMARK_MODELS and m.endswith("_tuned")) for m in self.selected_models)

    def budget_scenarios(self, data=None):
        if self.observation_policy == "monthly_week":
            return [{b: int(data[b].train.sum()) for b in self.target_basins}]
        count = max(len(self.budgets_for(b)) for b in self.target_basins)
        return [{b: self.budgets_for(b)[min(i, len(self.budgets_for(b)) - 1)] for b in self.target_basins}
                for i in range(count)]


def case_study_tab_defaults():
    """KAN-tab cohort preset from the good_metrics run; other defaults stay shared."""
    defaults = asdict(CaseStudyConfig())
    defaults.update({role: list(KAN_COHORT_PRESETS[0][role]) for role in COHORT_ROLES})
    return defaults


def config_from_dict(value, *, require_cohorts=True):
    value = dict(value)
    for key in ("source_basins", "validation_basins", "target_basins", "observation_budgets", "seeds", "selected_models", "mlp_widths"):
        if key in value:
            value[key] = tuple(value[key])
    if "target_observation_budgets" in value:
        value["target_observation_budgets"] = {b: tuple(v) for b, v in value["target_observation_budgets"].items()}
    config = CaseStudyConfig(**value)
    config.validate(require_cohorts=require_cohorts)
    return config


class StudyCancelled(RuntimeError):
    pass


def _check_cancel(token):
    if token is not None and token.is_cancelled():
        raise StudyCancelled("Case study cancelled")


class BasinParameters(nn.Module):
    """Three process coefficients; optionally two bounded diversion coefficients.

    Exported raw vectors reconstruct either backbone without separate metadata.
    New diversion fits start at fraction 0.1 and capacity 5 mm/day; targets use
    the learned source-median prior, exactly as for the original coefficients.
    """
    def __init__(self, initial=None, *, diversion_enabled=None):
        super().__init__()
        if diversion_enabled is None:
            diversion_enabled = initial is not None and len(initial) == 5
        self.diversion_enabled = diversion_enabled
        if initial is None:
            initial = [0., -1., 0.]
            if diversion_enabled:
                initial += [math.log(.1 / .9), math.log(math.expm1(5.))]
        if len(initial) != (5 if diversion_enabled else 3):
            raise ValueError("Process parameters require three coefficients, or five with diversion enabled")
        self.raw = nn.Parameter(torch.tensor(initial, dtype=torch.float32))

    @property
    def names(self):
        return BASE_PARAMETER_NAMES + (DIVERSION_PARAMETER_NAMES if self.diversion_enabled else ())

    def values(self):
        capacity = 10. + 990. * torch.sigmoid(self.raw[0])
        melt = 0.1 + 9.9 * torch.sigmoid(self.raw[1])
        offset = 4. * torch.tanh(self.raw[2])
        if self.diversion_enabled:
            fraction = torch.sigmoid(self.raw[3])
            diversion_capacity = nn.functional.softplus(self.raw[4])
            return capacity, melt, offset, fraction, diversion_capacity
        return capacity, melt, offset

    def report(self):
        return dict(zip(self.names,
                        (float(v.detach()) for v in self.values())))


class NeuralFlux(nn.Module):
    """Learn the logit of the daily water release fraction, not discharge."""
    def __init__(self, width=12):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, 1))
        with torch.no_grad():
            self.net[-1].bias.fill_(-2.)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ReservoirFlux(nn.Module):
    def forward(self, x):
        return x[..., 0] * 0. - 2.


class SymbolicFlux(nn.Module):
    """Execute the exported SymPy tree with torch, retaining state gradients.

    Expressions are generated internally by PyKAN, never evaluated from API text.
    No Python eval/lambdify is used for execution.
    """
    def __init__(self, expression):
        super().__init__()
        import sympy as sp
        self.expression = expression
        self.symbols = sp.symbols("storage liquid pet")
        variables = {symbol: i for i, symbol in enumerate(self.symbols)}

        def compile_node(node):
            if node in variables:
                index = variables[node]
                return lambda x: x[..., index]
            if node.is_Number:
                value = float(node)
                return lambda x: x.new_tensor(value)
            args = [compile_node(arg) for arg in node.args]
            if node.func == sp.Add:
                return lambda x: sum(arg(x) for arg in args)
            if node.func == sp.Mul:
                def multiply(x):
                    result = x.new_tensor(1.)
                    for arg in args:
                        result = result * arg(x)
                    return result
                return multiply
            if node.func == sp.Pow:
                return lambda x: args[0](x) ** args[1](x)
            if node.func == sp.tanh:
                return lambda x: torch.tanh(args[0](x))
            if node.func == sp.Abs:
                return lambda x: torch.abs(args[0](x))
            raise ValueError(f"Unsupported symbolic operation: {node.func}")

        self._compiled = compile_node(expression)

    def forward(self, x):
        return self._compiled(x) + x[..., 0] * 0.


def simulate(forcing, flux, parameters, *, initial_state=None, token=None):
    """Daily conservative snow/water bucket; forcing columns are P, T, PET.

    Q = overflow + retained_water * sigmoid(F(S/C, liquid/C, PET/C) + offset).
    Evaporation and overflow precede release. State is never inferred from Qobs.
    With diversion, this is generated runoff; D=min(alpha*Q, Dmax) bypasses the
    gauge. Both Qgauge and D leave storage. Columns 5/6 then export D/Qgenerated.
    """
    coefficients = parameters.values()
    capacity, melt_factor, offset = coefficients[:3]
    snow, water = initial_state if initial_state is not None else (forcing.new_zeros(()), forcing.new_zeros(()))
    rows, features = [], []
    for i, (rain, temperature, pet) in enumerate(forcing):
        if i % 64 == 0:
            _check_cancel(token)
        old_total = snow + water
        snowfall = rain * (temperature < 0).to(rain.dtype)
        snow = snow + snowfall
        melt = torch.minimum(snow, melt_factor * torch.relu(temperature))
        snow = snow - melt
        liquid = rain - snowfall + melt
        x = torch.stack((water / capacity, liquid / capacity, pet / capacity))
        available = water + liquid
        evaporation = torch.minimum(available, pet)
        available = available - evaporation
        overflow = torch.relu(available - capacity)
        retained = torch.minimum(available, capacity)
        fraction = torch.sigmoid(flux(x[None]).reshape(()) + offset)
        runoff = overflow + retained * fraction
        water = retained * (1. - fraction)
        if parameters.diversion_enabled:
            generated_runoff = runoff
            diversion = torch.minimum(coefficients[3] * generated_runoff, coefficients[4])
            runoff = generated_runoff - diversion
            balance = old_total + rain - evaporation - runoff - diversion - snow - water
            rows.append(torch.stack((runoff, evaporation, snow, water, balance, diversion, generated_runoff)))
        else:
            balance = old_total + rain - evaporation - runoff - snow - water
            rows.append(torch.stack((runoff, evaporation, snow, water, balance)))
        features.append(x)
    if not rows:
        raise ValueError("No forcing records to simulate")
    return torch.stack(rows), torch.stack(features), (snow, water)


@dataclass
class BasinData:
    dates: tuple[date, ...]
    forcing: torch.Tensor
    observed: torch.Tensor
    train: torch.Tensor
    validation: torch.Tensor
    test: torch.Tensor

    def to(self, device):
        return replace(self, **{name: getattr(self, name).to(device) for name in (
            "forcing", "observed", "train", "validation", "test")})


def case_study_hardware(requested):
    device = resolve_device(requested)
    return {"requested": requested, "resolved": str(device), "teacher": str(device),
            "calibration": str(device), "simulation": str(device),
            "kan_fitting": str(device) if device.type == "cuda" else "cpu",
            "symbolic_extraction": "cpu", "metrics": "cpu"}


def _median_parameters(parameters):
    # Small coefficient summaries use CPU, including on Metal where median(dim)
    # support varies across PyTorch versions.
    return torch.stack([p.detach().cpu() for p in parameters]).median(0).values.tolist()


def prepare_data(config, catalog=None, series_by_basin=None):
    config.validate()
    start = date.fromisoformat(config.train_start) - timedelta(days=config.warmup_days)
    end = date.fromisoformat(config.test_end)
    expected = tuple(start + timedelta(days=i) for i in range((end - start).days + 1))
    data = {}
    sources = config.source_basins if config.needs_sources() else ()
    validations = config.validation_basins if config.needs_source_validation() else ()
    for basin in (*sources, *validations, *config.target_basins):
        series = (series_by_basin[basin] if series_by_basin is not None else
                  catalog.load_case_study_series(basin, start, end))
        indices = [i for i, day in enumerate(series.dates) if start <= day <= end]
        dates = tuple(series.dates[i] for i in indices)
        if dates != expected:
            raise ValueError(f"{basin}: complete contiguous records are required from {start} to {end}, including spin-up")
        try:
            columns = [series.forcing_names.index(name) for name in ("precipitation", "temperature", "pet")]
        except ValueError as exc:
            raise ValueError(f"{basin}: precipitation, temperature and PET are required") from exc
        forcing = series.forcings[indices][:, columns].detach().cpu().float()
        observed = series.discharge[indices].detach().cpu().float()
        available = torch.isfinite(observed) & (observed >= 0)
        if not torch.isfinite(forcing).all() or (forcing[:, [0, 2]] < 0).any():
            raise ValueError(f"{basin}: forcing must be finite with nonnegative precipitation and PET")
        masks = []
        for prefix in ("train", "validation", "test"):
            a, b = date.fromisoformat(getattr(config, prefix + "_start")), date.fromisoformat(getattr(config, prefix + "_end"))
            masks.append(torch.tensor([a <= d <= b for d in dates]) & available)
        if basin in config.target_basins and config.observation_policy == "monthly_week":
            kept = monthly_week_dates(d for d, allowed in zip(dates, masks[0].tolist()) if allowed)
            masks[0] &= torch.tensor([d in kept for d in dates])
        data[basin] = BasinData(dates, forcing, observed, *masks)
        if basin in validations and any(m in TRANSFER_BENCHMARK_MODELS and m.endswith("_tuned") for m in config.selected_models):
            from .kan_benchmarks import _selection_mask
            _selection_mask(data[basin], config)
        if basin in config.source_basins and int(masks[0].sum()) < config.minimum_source_days:
            raise ValueError(f"{basin}: insufficient source training observations")
        if basin in config.validation_basins and int(masks[1].sum()) < 3:
            raise ValueError(f"{basin}: at least three source-validation observations are required")
        if (config.observation_policy == "monthly_week" and config.needs_target_labels()
                and basin in config.target_basins and int(masks[0].sum()) < 3):
            raise ValueError(f"{basin}: at least three target training observations must remain after monthly masking")
        if config.observation_policy == "first_n" and config.needs_target_labels() and basin in config.target_basins and int(masks[0].sum()) < max(config.budgets_for(basin)):
            raise ValueError(f"{basin}: available training observations are fewer than the largest observation budget")
        if basin in config.target_basins and int(masks[2].sum()) < 3:
            raise ValueError(f"{basin}: at least three target test observations are required for scoring; "
                             f"found {int(masks[2].sum())} in {config.test_start} through {config.test_end}")
    return data


def _rollout(data, flux, parameters, end=None, token=None):
    return simulate(data.forcing[:end], flux, parameters, token=token)


def _fit(flux, params_by_basin, data, masks, epochs, lr, token, callback=None):
    """Equal basin loss; truncate gradients every 90 days, never reset storage."""
    trainable = [p for p in flux.parameters() if p.requires_grad]
    trainable += [p for params in params_by_basin.values() for p in params.parameters()]
    optimizer = torch.optim.Adam(trainable, lr=lr)
    trace = []
    scales = {b: data[b].observed[masks[b]].std(unbiased=False).clamp_min(0.1) for b in masks}
    for epoch in range(epochs):
        _check_cancel(token)
        optimizer.zero_grad()
        total = 0.
        for basin, mask in masks.items():
            last = int(mask.nonzero()[-1]) + 1
            state = None
            for first in range(0, last, 90):
                submask = mask[first:first + 90][:last - first]
                with torch.set_grad_enabled(bool(submask.any())):
                    rows, _, state = simulate(data[basin].forcing[first:min(first + 90, last)],
                                               flux, params_by_basin[basin], initial_state=state, token=token)
                    if submask.any():
                        loss = ((rows[submask, 0] - data[basin].observed[first:first + len(rows)][submask]) / scales[basin]).square().sum()
                        loss = loss / int(mask.sum()) / len(masks)
                        if not torch.isfinite(loss):
                            raise ValueError("Nonfinite simulation during calibration")
                        loss.backward()
                        total += float(loss.detach())
                state = tuple(v.detach() for v in state)
        torch.nn.utils.clip_grad_norm_(trainable, 5.)
        optimizer.step()
        trace.append(total)
        if callback:
            callback(epoch, total)
    return trace


def _metrics(observed, prediction):
    error = prediction - observed
    denominator = (observed - observed.mean()).square().sum()
    nse = float(1 - error.square().sum() / denominator) if float(denominator) > 0 else None
    return {"rmse_mm_day": float(error.square().mean().sqrt()), "nse": nse,
            "bias_mm_day": float(error.mean()), "days": len(observed)}


def _source_samples(data, basins, masks, teacher, parameters, maximum, token):
    xs, ys = [], []
    # Every basin contributes the same number of states to KAN fitting/scoring.
    count = min(maximum, min(int(masks[b].sum()) for b in basins))
    with torch.no_grad():
        for basin in basins:
            _, states, _ = _rollout(data[basin], teacher, parameters[basin],
                                    end=int(masks[basin].nonzero()[-1]) + 1, token=token)
            states = states[masks[basin][:len(states)]]
            index = torch.linspace(0, len(states) - 1, count, device=states.device).long()
            x = states[index]
            xs.append(x)
            ys.append(teacher(x)[:, None])
    return torch.cat(xs), torch.cat(ys)


def distil_symbolic(train_x, train_y, val_x, val_y, config, seed, token=None, progress=None,
                    simulation_score=None, device="cpu", symbolic_library=BASE_SYMBOLIC_LIBRARY):
    import sympy as sp
    try:
        from kan.MultKAN import MultKAN
    except ImportError as exc:
        raise ValueError("The KAN case study requires pykan; install the project's kan extra") from exc
    # PyKAN spline fitting requires least-squares operations unavailable on MPS.
    # CUDA can fit numerically; pruning and SymPy extraction stay on CPU.
    device = torch.device(device)
    kan_device = device if device.type == "cuda" else torch.device("cpu")
    train_x, train_y, val_x, val_y = (v.detach().to(kan_device) for v in (train_x, train_y, val_x, val_y))
    mean = train_x.mean(0)
    scale = train_x.std(0, unbiased=False).clamp_min(1e-5)
    dataset = {"train_input": (train_x - mean) / scale, "train_label": train_y,
               "test_input": (val_x - mean) / scale, "test_label": val_y}
    candidates, usable = [], []
    for candidate in range(config.kan_candidates):
        _check_cancel(token)
        if progress:
            progress(candidate)
        try:
            with tempfile.TemporaryDirectory(prefix="kan-transfer-") as folder:
                model = MultKAN(width=[3, config.kan_hidden, 1], grid=config.kan_grid, k=3,
                                grid_range=[-3, 3], seed=seed + candidate, device=str(kan_device),
                                auto_save=False, ckpt_path=folder, symbolic_enabled=True)
                # Keep Adam moments across steps and check cancellation in the loss.
                def loss_fn(prediction, target):
                    _check_cancel(token)
                    return (prediction - target).square().mean()
                model.fit(dataset, opt="Adam", steps=config.kan_steps, lr=.02,
                          lamb=config.sparsity_weight, update_grid=False, loss_fn=loss_fn,
                          log=max(1000, config.kan_steps + 1))
                with torch.no_grad():
                    numeric = model(dataset["test_input"]).detach().cpu().reshape(-1)
                model = model.to("cpu")
                # Refresh cached activations on CPU before pruning. Moving only
                # parameters leaves PyKAN's cached training tensors on CUDA.
                with torch.no_grad():
                    model(dataset["test_input"].cpu())
                model = model.prune()
                model.auto_symbolic(lib=list(symbolic_library), verbose=0)
                symbolic = model.symbolic_formula(var=["storage", "liquid", "pet"],
                                                   normalizer=[mean.cpu(), scale.cpu()])
                if symbolic is None:
                    raise ValueError("Incomplete symbolic conversion")
                expression = symbolic[0][0]
                ops = int(sp.count_ops(expression))
                if ops > config.max_formula_ops:
                    raise ValueError(f"Expression has {ops} operations; limit is {config.max_formula_ops}")
                flux = SymbolicFlux(expression)
                with torch.no_grad():
                    symbolic_prediction = flux(val_x.cpu())
                    reference = model(dataset["test_input"].cpu()).reshape(-1)
                    if not torch.isfinite(symbolic_prediction).all():
                        raise ValueError("Nonfinite symbolic validation predictions")
                    if not torch.allclose(symbolic_prediction, reference, atol=2e-3, rtol=2e-3):
                        raise ValueError("Exported expression disagrees with the converted KAN")
                    # Score bounded release fractions, the quantity used in storage equations.
                    mse = float((symbolic_prediction.sigmoid() - val_y[:, 0].cpu().sigmoid()).square().mean())
                    conversion_mse = float((symbolic_prediction.sigmoid() - numeric.sigmoid()).square().mean())
                item = {"candidate": candidate, "validation_fraction_mse": mse,
                        "conversion_fraction_mse": conversion_mse, "operations": ops,
                        "expression": str(expression), "status": "ok"}
                rollout_score = simulation_score(flux) if simulation_score else mse
                if not math.isfinite(rollout_score):
                    raise ValueError("Nonfinite recursive source-validation simulation")
                item["validation_simulation_teacher_nmse"] = rollout_score
                usable.append((rollout_score + mse + 1e-6 * ops, flux, candidate))
        except StudyCancelled:
            raise
        except (ValueError, RuntimeError, TypeError, IndexError) as exc:
            item = {"candidate": candidate, "status": "rejected", "reason": str(exc)}
        candidates.append(item)
    if not usable:
        raise ValueError("No valid symbolic candidate: " + "; ".join(c.get("reason", "") for c in candidates))
    _, selected, index = min(usable, key=lambda item: item[0])
    return selected, {"selected_candidate": index, "candidates": candidates,
                      "kan_fitting_device": str(kan_device), "symbolic_extraction_device": "cpu",
                      "input_mean": mean.cpu().tolist(), "input_scale": scale.cpu().tolist(),
                      "training_state_min": train_x.min(0).values.cpu().tolist(),
                      "training_state_max": train_x.max(0).values.cpu().tolist()}


def _train_source_teacher(config, data, seed, device, token, progress):
    """One shared process-MLP fit for symbolic discovery and feature isolation."""
    train_masks = {b: data[b].train for b in config.source_basins}
    val_masks = {b: data[b].validation for b in config.validation_basins}
    torch.manual_seed(seed)
    teacher = NeuralFlux(config.teacher_width).to(device)
    parameters = {b: BasinParameters(diversion_enabled=config.diversion_enabled).to(device) for b in config.source_basins}
    best_loss, best = float("inf"), None

    def teacher_epoch(epoch, loss):
        nonlocal best_loss, best
        initial = _median_parameters(p.raw for p in parameters.values())
        validation_parameters = BasinParameters(initial).to(device)
        with torch.no_grad():
            errors = []
            for basin, mask in val_masks.items():
                rows, _, _ = _rollout(data[basin], teacher, validation_parameters,
                                      end=int(mask.nonzero()[-1]) + 1, token=token)
                target = data[basin].observed[:len(rows)][mask[:len(rows)]]
                scale = target.std(unbiased=False).clamp_min(.1)
                errors.append(float(((rows[mask[:len(rows)], 0] - target) / scale).square().mean()))
            validation_loss = sum(errors) / len(errors)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best = (copy.deepcopy(teacher.state_dict()), {b: p.raw.detach().clone() for b, p in parameters.items()})
        progress(.5 * (epoch + 1) / config.teacher_epochs,
                 f"Seed {seed}: source teacher epoch {epoch + 1}/{config.teacher_epochs}")

    trace = _fit(teacher, parameters, data, train_masks, config.teacher_epochs,
                 config.learning_rate, token, teacher_epoch)
    if best is None:
        raise ValueError("Teacher validation failed")
    teacher.load_state_dict(best[0])
    for basin in parameters:
        parameters[basin].raw.data.copy_(best[1][basin])
    teacher.requires_grad_(False).eval()
    initial = _median_parameters(best[1].values())
    return teacher, parameters, initial, best_loss, trace


def _discover_source_equation(config, data, seed, device, token, progress,
                              symbolic_library=BASE_SYMBOLIC_LIBRARY, teacher_fit=None):
    train_masks = {b: data[b].train for b in config.source_basins}
    val_masks = {b: data[b].validation for b in config.validation_basins}
    teacher, parameters, initial, best_loss, trace = (teacher_fit if teacher_fit is not None else
        _train_source_teacher(config, data, seed, device, token, progress))
    validation_parameters = {b: BasinParameters(initial).to(device) for b in config.validation_basins}
    train_x, train_y = _source_samples(data, config.source_basins, train_masks, teacher, parameters,
                                       config.max_distillation_samples_per_basin, token)
    val_x, val_y = _source_samples(data, config.validation_basins, val_masks, teacher, validation_parameters,
                                   config.max_distillation_samples_per_basin, token)
    with torch.no_grad():
        validation_teacher = {b: _rollout(data[b], teacher, validation_parameters[b],
            end=int(val_masks[b].nonzero()[-1]) + 1, token=token)[0][:, 0] for b in val_masks}

    def simulation_score(flux):
        errors = []
        with torch.no_grad():
            for basin, mask in val_masks.items():
                reference = validation_teacher[basin]
                selected = mask[:len(reference)]
                prediction = _rollout(data[basin], flux, validation_parameters[basin],
                                      end=len(reference), token=token)[0][:, 0]
                scale = reference[selected].std(unbiased=False).clamp_min(.1)
                errors.append(float(((prediction[selected] - reference[selected]) / scale).square().mean()))
        return sum(errors) / len(errors)

    symbolic, discovery = distil_symbolic(train_x, train_y, val_x, val_y, config, seed, token,
        lambda i: progress(.5 + .5 * i / config.kan_candidates,
                           f"Seed {seed}: distilling source flux candidate {i + 1}/{config.kan_candidates}"),
        simulation_score=simulation_score, device=device, symbolic_library=symbolic_library)
    equation = {"seed": seed, "logit_expression": str(symbolic.expression),
                                "process_backbone": "capacity_limited_diversion" if config.diversion_enabled else "standard",
                                "parameter_names": list(BasinParameters(initial).names),
                                "source_validation_teacher_nmse": best_loss,
                                "teacher_parameter_count": sum(p.numel() for p in teacher.parameters()),
                                "teacher_state_dict": {k: v.detach().cpu().tolist() for k, v in teacher.state_dict().items()},
                                "initial_local_parameters": BasinParameters(initial).report(),
                                "initial_raw_parameters": initial,
                                "source_parameters": {b: p.report() for b, p in parameters.items()}, **discovery}
    return symbolic, discovery, initial, equation, trace


def kan_discovery_profiles(config):
    """Independent discovery settings; existing variants keep their original pipeline."""
    profiles = []
    standard = tuple(m for m in config.selected_models if m in ("kan_pure", "kan_tuned"))
    if standard:
        profiles.append(("standard", standard, config, BASE_SYMBOLIC_LIBRARY))
    if "kan_complex" in config.selected_models:
        profiles.append(("complex", ("kan_complex",), replace(config,
            teacher_epochs=max(50, config.teacher_epochs), teacher_width=max(24, config.teacher_width),
            kan_candidates=max(6, config.kan_candidates)), COMPLEX_SYMBOLIC_LIBRARY))
    return profiles


def feature_isolation_methods(profile):
    prefix = "mlp_process" if profile == "standard" else "mlp_process_complex"
    return (prefix + "_pure", prefix + "_tuned")


def _record_comparison(result, config, item, basin, seed, method, scenario, budget, mask,
                       prediction, *, rows=None, states=None, discovery=None, local=None,
                       parameter_count=0, local_parameter_count=0, fit_id=None):
    observed, test, mask = item.observed.cpu(), item.test.cpu(), mask.cpu()
    prediction = prediction.detach().cpu()
    if not torch.isfinite(prediction[test]).all():
        raise ValueError(f"{basin}: nonfinite {method} test prediction")
    scores = _metrics(observed[test], prediction[test])
    if int(mask.sum()) >= 3:
        low, high = torch.quantile(observed[mask], torch.tensor([.1, .9]))
        for label, event in (("low_flow", observed[test] <= low), ("high_flow", observed[test] >= high)):
            scores[label + "_rmse"] = (float((prediction[test][event] - observed[test][event]).square().mean().sqrt())
                                       if event.any() else None)
    else:
        scores.update(low_flow_rmse=None, high_flow_rmse=None)
    locally_fitted = (method in LOCALLY_CALIBRATED_KAN_MODELS or
                      (method in TRANSFER_BENCHMARK_MODELS and method.endswith("_tuned")) or
                      (method.startswith("mlp_process") and method.endswith("_tuned")) or
                      "_target_target" in method or "_mixed_" in method)
    chosen = mask.nonzero().flatten() if locally_fitted else torch.empty(0, dtype=torch.long)
    outside = None
    if states is not None:
        lower, upper = torch.tensor(discovery["training_state_min"]), torch.tensor(discovery["training_state_max"])
        outside = float(((states[test] < lower) | (states[test] > upper)).any(1).float().mean())
    result["metrics"].append({"seed": seed, "basin_id": basin, "scenario": scenario, "budget": budget,
        "method": method, **scores, "local_parameters": local.report() if local is not None else {},
        "trainable_parameters": parameter_count, "local_trainable_parameters": local_parameter_count,
        "fit_id": fit_id, "max_abs_water_balance_mm": float(rows[:, 4].abs().max()) if rows is not None else None,
        "state_outside_source_range_fraction": outside,
        "calibration_first": item.dates[int(chosen[0])].isoformat() if len(chosen) else None,
        "calibration_last": item.dates[int(chosen[-1])].isoformat() if len(chosen) else None})
    start, end = date.fromisoformat(config.test_start), date.fromisoformat(config.test_end)
    for index, day in enumerate(item.dates):
        if start <= day <= end:
            result["predictions"].append({"seed": seed, "basin_id": basin, "scenario": scenario,
                "budget": budget, "method": method, "date": day.isoformat(),
                "observed_mm_day": float(observed[index]) if test[index] else None,
                "predicted_mm_day": float(prediction[index]),
                "evaporation_mm": float(rows[index, 1]) if rows is not None else None,
                "snow_mm": float(rows[index, 2]) if rows is not None else None,
                "water_storage_mm": float(rows[index, 3]) if rows is not None else None,
                "balance_error_mm": float(rows[index, 4]) if rows is not None else None,
                "diversion_mm": (float(rows[index, 5]) if rows.shape[1] > 5 else 0.) if rows is not None else None,
                "generated_runoff_mm": (float(rows[index, 6]) if rows.shape[1] > 5 else float(rows[index, 0])) if rows is not None else None})


def run_case_study(config, *, catalog=None, series_by_basin=None, progress=None, cancellation_token=None):
    """Compare selected architecture/scope variants and source-derived KAN laws."""
    from .kan_comparisons import budget_mask, comparison_masks, fit_comparison, predict_comparison, fit_report
    from .kan_benchmarks import fit_benchmark, fit_source_transfer, predict_transfer
    config.validate()
    token, progress = cancellation_token, progress or (lambda fraction, message: None)
    _check_cancel(token)
    benchmark_only = not config.feature_isolation and all(m in BENCHMARK_MODELS for m in config.selected_models)
    hardware = case_study_hardware("cpu" if benchmark_only else config.device)
    hardware["requested"] = config.device
    if benchmark_only:
        hardware["teacher"] = "not_used"
    if any(m in BENCHMARK_MODELS for m in config.selected_models):
        hardware.update(benchmark_calibration="cpu", benchmark_simulation="cpu")
    device = torch.device(hardware["resolved"])
    if config.needs_kan() and importlib.util.find_spec("kan") is None:
        raise ValueError("Selected KAN comparisons require pykan; install the project's kan extra")
    if not config.needs_kan():
        hardware.update(kan_fitting="not_used", symbolic_extraction="not_used")
    progress(0., f"Compute: {device}; checking selected models and daily coverage")
    data = {b: d.to(device) for b, d in prepare_data(config, catalog, series_by_basin).items()}
    scenarios = config.budget_scenarios(data)
    profiles = kan_discovery_profiles(config)
    if config.feature_isolation and not profiles:
        profiles = [("standard", (), config, BASE_SYMBOLIC_LIBRARY)]
    process_methods = tuple(m for profile, *_ in profiles for m in feature_isolation_methods(profile)) if config.feature_isolation else ()
    methods_to_run = (*config.selected_models, *process_methods)
    parameter_names = list(BASE_PARAMETER_NAMES + (DIVERSION_PARAMETER_NAMES if config.diversion_enabled else ()))
    process_parameter_count = len(parameter_names)
    backbone = "capacity_limited_diversion" if config.diversion_enabled else "standard"
    result = {"schema_version": 2, "kind": "kan_case_study", "config": asdict(config), "hardware": hardware,
        "interpretation": "Architecture/scope comparison against a source-derived symbolic process approximation.",
        "forecast_interpretation": "Observed-weather hindcast; no measured discharge enters model inputs or states.",
        "process_backbone": backbone, "parameter_names": parameter_names,
        "local_parameter_count": process_parameter_count if config.feature_isolation or any(m in LOCALLY_CALIBRATED_KAN_MODELS for m in config.selected_models) else 0,
        "equations": [], "model_fits": [], "metrics": [], "predictions": [], "traces": {},
        "audit": {"teacher_training_basins": list(config.source_basins) if config.needs_teacher() else [],
            "source_training_basins": list(config.source_basins) if config.needs_sources() else [],
            "source_validation_basins": list(config.validation_basins) if config.needs_source_validation() else [],
            "equation_selection_basins": list(config.validation_basins) if config.needs_kan() else [],
            "target_basins": list(config.target_basins), "selected_models": list(methods_to_run),
            "hardware": hardware, "internal_process_teacher_used": config.needs_teacher(),
            "target_validation_used": False, "target_test_used_for_fitting": False, "discharge_assimilation": False,
            "budget_scenarios": [{"scenario": i + 1, "target_budgets": plan} for i, plan in enumerate(scenarios)],
            "budget_policy": ("One monthly mask per target; budget records the actual exposed label count. Target/mixed fits are independent per target."
                if config.observation_policy == "monthly_week" else
                "Budget lists paired by position; shorter lists retain their last value. Target/mixed models pool all selected targets at each scenario's budgets."),
            "observation_policy": config.observation_policy,
            "monthly_week_rule": "Keep the first nonempty block: days 1–7, 8–14, 15–21, 22–28, 29–month end. Never fill partial weeks.",
            "target_training_dates": {b: [day.isoformat() for day, keep in zip(data[b].dates, data[b].train.cpu().tolist()) if keep]
                                      for b in config.target_basins} if config.observation_policy == "monthly_week" else {},
            "neural_features": ["precipitation", "temperature", "pet", "day_sin", "day_cos"],
            "neural_validation_policy": "Fixed training epochs; no validation/test labels select neural baseline checkpoints.",
            "benchmark_policy": "Local-only controls or source-donor transfer selected on source-validation basins; tuned transfer adapts only three bounded coefficients on permitted target training labels. Continuous weather-only CPU simulation; no target validation/test-label fitting or KAN diversion component.",
            "coverage": {b: {"forcing_days": len(d.dates), "training_labels": int(d.train.sum()),
                             "validation_labels": int(d.validation.sum()), "test_labels": int(d.test.sum())} for b, d in data.items()},
            "units": "Daily water quantities in mm; temperature in Celsius", "warmup_days": config.warmup_days,
            "storage_equation": "S_next = S + liquid - ET - Q; snow_next = snow + snowfall - melt",
            "runoff_equation": "Q = overflow + retained * sigmoid(F(S/C, liquid/C, PET/C) + offset)"}}
    result["audit"].update(process_backbone=backbone, diversion_enabled=config.diversion_enabled,
                           process_parameter_names=parameter_names)
    if config.diversion_enabled:
        result["audit"].update(
            storage_equation="S_next = S + liquid - ET - Q_gauge - D; snow_next = snow + snowfall - melt",
            runoff_equation="Q_generated = overflow + retained * sigmoid(F(S/C, liquid/C, PET/C) + offset); Q_gauge = Q_generated - D",
            diversion_equation="D = min(diversion_fraction * Q_generated, diversion_capacity_mm_day)",
            diversion_interpretation="Effective gauge-bypass export; no reservoir dispatch, pumping or delayed returns. Discharge-only fitting does not identify actual diversions uniquely.",
            diversion_initialization={"source_fraction": .1, "source_capacity_mm_day": 5.,
                                      "target_prior": "Median learned source raw coefficients"})
    if config.feature_isolation:
        result["audit"]["teacher_selection_basins"] = list(config.validation_basins)
        result["audit"]["feature_isolation"] = {
            "enabled": True, "methods": list(process_methods),
            "simulator": "simulate", "features": ["storage/capacity", "liquid/capacity", "pet/capacity"],
            "teacher_selection_basins": list(config.validation_basins),
            "shared_teacher_with_kan": config.needs_kan(),
            "target_adaptation": f"Frozen MLP weights; same {process_parameter_count} coefficients, initial prior, masks and optimizer as KAN.",
            "process_backbone": backbone,
            "state_policy": "Each model recursively evolves its own states with the identical simulator; no observed discharge inputs."}
    units = len(config.seeds) * (len(profiles) + len(scenarios) * len(methods_to_run))
    completed = 0
    for seed in config.seeds:
        discoveries = {}
        process_fits = {}
        for profile, methods, discovery_config, library in profiles:
            profile_progress = lambda f, m: progress((completed + f) / units, f"{profile}: {m}")
            teacher_fit = (_train_source_teacher(discovery_config, data, seed, device, token, profile_progress)
                           if config.feature_isolation else None)
            if methods:
                symbolic, discovery, initial, equation, trace = _discover_source_equation(
                    discovery_config, data, seed, device, token, profile_progress,
                    symbolic_library=library, teacher_fit=teacher_fit)
                equation.update(models=list(methods), discovery_profile=profile,
                            discovery_settings={"teacher_epochs": discovery_config.teacher_epochs,
                                                "teacher_width": discovery_config.teacher_width,
                                                "kan_candidates": discovery_config.kan_candidates,
                                                "symbolic_library": list(library)})
                result["equations"].append(equation)
                for method in methods:
                    discoveries[method] = symbolic, discovery, initial
            else:
                teacher, parameters, initial, _, trace = teacher_fit
                samples, _ = _source_samples(data, config.source_basins,
                    {b: data[b].train for b in config.source_basins}, teacher, parameters,
                    config.max_distillation_samples_per_basin, token)
                discovery = {"training_state_min": samples.min(0).values.cpu().tolist(),
                             "training_state_max": samples.max(0).values.cpu().tolist()}
            if config.feature_isolation:
                teacher, parameters, initial, validation_loss, trace = teacher_fit
                fit_id = f"{seed}_mlp_process_{profile}"
                paired_methods = feature_isolation_methods(profile)
                for method in paired_methods:
                    discoveries[method] = teacher, discovery, initial
                    process_fits[method] = fit_id
                result["model_fits"].append({"fit_id": fit_id, "seed": seed, "method": paired_methods[0],
                    "models": list(paired_methods), "pipeline": "feature_isolation", "discovery_profile": profile,
                    "training_scope": "source", "training_labels": {b: int(data[b].train.sum()) for b in config.source_basins},
                    "feature_names": ["storage/capacity", "liquid/capacity", "pet/capacity"],
                    "process_backbone": backbone, "parameter_names": parameter_names,
                    "teacher_width": discovery_config.teacher_width, "teacher_epochs": discovery_config.teacher_epochs,
                    "source_validation_teacher_nmse": validation_loss,
                    "parameter_count": sum(p.numel() for p in teacher.parameters()),
                    "state_dict": {k: v.detach().cpu().tolist() for k, v in teacher.state_dict().items()},
                    "initial_raw_parameters": initial,
                    "source_parameters": {b: p.report() for b, p in parameters.items()}})
            result["traces"][f"teacher_{seed}" if profile == "standard" else f"teacher_complex_{seed}"] = trace
            completed += 1
        source_fits = {}
        benchmark_transfers = {}
        for scenario_index, plan in enumerate(scenarios, 1):
            masks = {b: budget_mask(data[b], plan[b]) for b in config.target_basins}
            for method in methods_to_run:
                _check_cancel(token)
                if method in BENCHMARK_MODELS:
                    is_transfer = method in TRANSFER_BENCHMARK_MODELS
                    if is_transfer:
                        model = method.split("_source_")[0]
                        if model not in benchmark_transfers:
                            progress(completed / units, f"Seed {seed}: calibrating {model} source pool and selecting transfer on source-validation basins")
                            transfer = fit_source_transfer(model, data, config, seed,
                                tune=model + "_source_tuned" in methods_to_run, token=token,
                                progress=lambda message: progress(completed / units, f"Seed {seed}: {message}"))
                            benchmark_transfers[model] = transfer
                            result["audit"].setdefault("benchmark_transfers", {})[f"{seed}_{model}"] = transfer
                    for basin_index, basin in enumerate(config.target_basins):
                        fit_id = f"{seed}_{method}_{scenario_index}_{basin}"
                        def benchmark_progress(iteration, loss):
                            fraction = (basin_index + iteration / config.benchmark_iterations) / len(config.target_basins)
                            progress((completed + .9 * fraction) / units,
                                f"Seed {seed}: {method}, target {basin}, calibration {iteration}/{config.benchmark_iterations}, training NMSE {loss:.4f}")
                        if is_transfer:
                            prediction, report = predict_transfer(method, benchmark_transfers[model], data[basin],
                                masks[basin], config, seed, token, benchmark_progress)
                        else:
                            prediction, report = fit_benchmark(method, data[basin], masks[basin], config,
                                                              seed, token, benchmark_progress)
                        for key in ("training_labels", "training_first", "training_last"):
                            report[key] = {basin: report[key]}
                        result["traces"][fit_id] = report.pop("trace", [])
                        result["model_fits"].append({"fit_id": fit_id, "seed": seed, "method": method,
                            "scenario": scenario_index, "target_basin": basin,
                            "target_budget_plan": {} if is_transfer and not method.endswith("_tuned") else {basin: plan[basin]}, **report})
                        result["audit"].setdefault("benchmark_fits", []).append({
                            "fit_id": fit_id, "method": method, "target_basin": basin,
                            **{key: report[key] for key in ("parameters", "converged", "optimizer")},
                            **{key: report[key] for key in ("training_nmse", "iterations", "optimizer_message") if key in report}})
                        _record_comparison(result, config, data[basin], basin, seed, method,
                            scenario_index, plan[basin], masks[basin], prediction,
                            parameter_count=report["parameter_count"], local_parameter_count=report["parameter_count"], fit_id=fit_id)
                        result["metrics"][-1]["local_parameters"] = report["parameters"]
                    completed += 1
                    progress(completed / units, f"Seed {seed}: completed {method}, scenario {scenario_index}")
                    continue
                fitted, fit_id = None, None
                is_process = method in process_fits
                independent_target_fit = (config.observation_policy == "monthly_week"
                    and not method.startswith("kan_") and not is_process and method.split("_")[1] != "source")
                if not method.startswith("kan_") and not is_process and not independent_target_fit:
                    architecture, scope, _ = method.split("_")
                    fit_id = f"{seed}_{method}_" + ("shared" if scope == "source" else str(scenario_index))
                    if method in source_fits:
                        fitted = source_fits[method]
                    else:
                        training = comparison_masks(config, data, scope, plan)
                        fitted = fit_comparison(architecture, data, training, config, seed, device, token,
                            lambda epoch: progress((completed + .8 * epoch / config.neural_epochs) / units,
                                f"Seed {seed}: {method}, scenario {scenario_index}, epoch {epoch}/{config.neural_epochs}"))
                        result["traces"][fit_id] = fitted["trace"]
                        result["model_fits"].append({"fit_id": fit_id, "seed": seed, "method": method,
                            "scenario": None if scope == "source" else scenario_index,
                            "training_scope": scope, "target_budget_plan": {} if scope == "source" else dict(plan),
                            **fit_report(fitted)})
                        if scope == "source":
                            source_fits[method] = fitted
                for basin in config.target_basins:
                    item, budget, mask = data[basin], plan[basin], masks[basin]
                    if independent_target_fit:
                        architecture, scope, _ = method.split("_")
                        training = {basin: mask}
                        if scope == "mixed":
                            training.update({b: data[b].train for b in config.source_basins})
                        fit_id = f"{seed}_{method}_{scenario_index}_{basin}"
                        fitted = fit_comparison(architecture, data, training, config, seed, device, token,
                            lambda epoch: progress((completed + .8 * epoch / config.neural_epochs) / units,
                                f"Seed {seed}: {method}, target {basin}, epoch {epoch}/{config.neural_epochs}"))
                        result["traces"][fit_id] = fitted["trace"]
                        result["model_fits"].append({"fit_id": fit_id, "seed": seed, "method": method,
                            "scenario": scenario_index, "training_scope": scope, "target_basin": basin,
                            "target_budget_plan": {basin: budget}, **fit_report(fitted)})
                    if fitted is not None:
                        prediction = predict_comparison(fitted, item, config, token)
                        local_count = fitted["parameter_count"] if scope in {"target", "mixed"} else 0
                        _record_comparison(result, config, item, basin, seed, method, scenario_index, budget, mask,
                            prediction, parameter_count=fitted["parameter_count"], local_parameter_count=local_count, fit_id=fit_id)
                    else:
                        symbolic, discovery, initial = discoveries[method]
                        local = BasinParameters(initial).to(device)
                        adapted = method in LOCALLY_CALIBRATED_KAN_MODELS or (is_process and method.endswith("_tuned"))
                        if adapted:
                            trace = _fit(symbolic, {basin: local}, data, {basin: mask}, config.adaptation_epochs,
                                         config.learning_rate, token)
                            result["traces"][f"{seed}_{basin}_{scenario_index}_{method}"] = trace
                        with torch.no_grad():
                            rows, states, _ = _rollout(item, symbolic, local, token=token)
                        rows, states = rows.cpu(), states.cpu()
                        _record_comparison(result, config, item, basin, seed, method, scenario_index, budget, mask,
                            rows[:, 0], rows=rows, states=states, discovery=discovery, local=local,
                            parameter_count=local.raw.numel() if adapted else 0,
                            local_parameter_count=local.raw.numel() if adapted else 0, fit_id=process_fits.get(method))
                completed += 1
                progress(completed / units, f"Seed {seed}: completed {method}, scenario {scenario_index}")
    return result


def _csv(rows):
    stream = io.StringIO()
    if rows:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return stream.getvalue()


def save_case_study(result, folder):
    """Portable artifacts: actual executed formula, parameters, audit and fluxes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2, allow_nan=False)
    (folder / "case_study.json").write_text(report)
    with zipfile.ZipFile(folder / "kan_case_study.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("case_study.json", report)
        bundle.writestr("config.json", json.dumps(result["config"], indent=2))
        bundle.writestr("equations.json", json.dumps(result["equations"], indent=2))
        bundle.writestr("model_fits.json", json.dumps(result.get("model_fits", []), indent=2))
        bundle.writestr("audit.json", json.dumps(result["audit"], indent=2))
        bundle.writestr("predictions.csv", _csv(result["predictions"]))
        bundle.writestr("metrics.csv", _csv([{**r, "local_parameters": json.dumps(r["local_parameters"])} for r in result["metrics"]]))
    return folder / "kan_case_study.zip"


def main():
    import argparse
    from .regional import CAMELSCHCatalog
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = config_from_dict(json.loads(args.config.read_text()))
    result = run_case_study(config, catalog=CAMELSCHCatalog(args.data_root),
                            progress=lambda f, text: print(f"{f:.0%}: {text}", flush=True))
    print(save_case_study(result, args.output))


if __name__ == "__main__":
    main()
