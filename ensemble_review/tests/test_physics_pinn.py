from dataclasses import replace
from datetime import date, timedelta
import io

import numpy as np
import pytest
import torch

from complexity_ensemble.hydrology import RoutedHydrologyModel
from complexity_ensemble.hydrology_data import HydrologySeries
from complexity_ensemble.hydrology_reference import HBV_PARAMETERS, GR4J_PARAMETERS, simulate_hbv, simulate_gr4j
from complexity_ensemble.physics_pinn import HydrologyStatePINN, hbv_step, gr4j_step
from complexity_ensemble.regional import (
    BasinCatalogRecord, BasinScopeConfig, CAMELSCHCatalog, DateRange, DateSplitConfig,
    ForecastConfig, HyperparameterConfig, ModelArchitectureConfig, PhysicsModelConfig,
    RegionalExperimentConfig, TrainingStrategyConfig, make_regional_hydrology_data,
    run_regional_experiment,
)


@pytest.mark.parametrize("name", ["hbv", "gr4j_cemaneige"])
def test_daily_equations_match_independent_numpy_simulator(name):
    rng = np.random.default_rng(31)
    weather = np.stack((rng.uniform(0, 20, 150), rng.uniform(-8, 15, 150), rng.uniform(0, 3, 150)), -1)
    specs = HBV_PARAMETERS if name == "hbv" else GR4J_PARAMETERS
    parameters = np.array([[row[3] for row in specs],
                           [np.sqrt(row[1] * row[2]) if row[4] else (row[1] + row[2]) / 2 for row in specs]]).T
    threshold = 130.
    expected = (simulate_hbv(weather, parameters) if name == "hbv" else
                simulate_gr4j(weather, parameters, threshold))
    theta = torch.tensor(parameters.T, dtype=torch.double)
    state = torch.zeros(2, 12 if name == "hbv" else 44, dtype=torch.double)
    states, output = [state], []
    for day in torch.tensor(weather, dtype=torch.double):
        if name == "hbv":
            state, q = hbv_step(state, day.expand(2, -1), theta)
        else:
            state, q = gr4j_step(state, day.expand(2, -1), theta, torch.tensor(threshold))
        states.append(state); output.append(q)
    np.testing.assert_allclose(torch.stack(output).numpy(), expected, atol=1e-9, rtol=1e-9)

    # A trajectory satisfying the equations has zero residual; perturbing a
    # neural state is penalized even when the forecast discharge stays correct.
    network = HydrologyStatePINN(name, 6).double()
    trajectory = torch.stack(states, 1)
    network.predict_states = lambda inputs, static=None: (trajectory, theta)
    inputs = torch.zeros(2, len(weather), 6, dtype=torch.double)
    forcing = torch.tensor(weather, dtype=torch.double).expand(2, -1, -1)
    prediction = torch.tensor(expected[-1], dtype=torch.double)[:, None]
    scale = torch.tensor(1., dtype=torch.double)
    snow = torch.full((2,), threshold, dtype=torch.double)
    error = network(prediction, inputs, forcing, scale, snow_threshold=snow).square()
    assert error.max() < 1e-10
    changed = trajectory.clone(); changed[:, -1, 2] += 10
    network.predict_states = lambda inputs, static=None: (changed, theta)
    assert network(prediction, inputs, forcing, scale, snow_threshold=snow).square().min() > 1e-8


@pytest.mark.parametrize("name", ["hbv", "gr4j_cemaneige"])
@pytest.mark.parametrize("expert", ["mlp", "lstm", "pinnmamba", "mamba", "mamba2", "mamba3", "lightmamba"])
def test_physics_alone_trains_discharge_states_and_parameters_and_reloads(name, expert):
    torch.manual_seed(71)
    expert_kwargs = ({"hidden_dims": (8,)} if expert == "mlp" else
              {"hidden_dim": 8} if expert == "lstm" else {"hidden_dim": 8, "hidden_d_ff": 8})
    def make():
        model = RoutedHydrologyModel(
            ("precipitation", "temperature", "pet", "previous_discharge", "day_sin", "day_cos"),
            7, 2., complex_kind=expert, complex_kwargs=expert_kwargs, static_dim=2)
        model.configure_physics(name, static_dim=2)
        return model
    model = make()
    x, static = torch.randn(3, 7, 6), torch.randn(3, 2)
    weather = torch.rand(3, 7, 3); weather[..., 1] *= 10
    prediction = model._positive_discharge(model.complex_expert(x, static))
    kwargs = dict(normalized_inputs=x, static_inputs=static, physics_weather=weather,
                  physics_snow_threshold=torch.full((3,), 100.))
    error = model.physics_residual(prediction, x, **kwargs).square().mean()
    error.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.complex_expert.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.state_pinn.parameters())
    assert model.state_pinn.state_head.weight.grad.abs().sum() > 0
    assert model.state_pinn.terminal_head.weight.grad.abs().sum() > 0
    assert model.state_pinn.raw_parameters.grad.abs().sum() > 0
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint); checkpoint.seek(0)
    restored = make()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    restored_prediction = restored._positive_discharge(restored.complex_expert(x, static))
    torch.testing.assert_close(prediction, restored_prediction)
    torch.testing.assert_close(error, restored.physics_residual(restored_prediction, x, **kwargs).square().mean())


def regional_fixture():
    days = tuple(date(2001, 1, 1) + timedelta(days=i) for i in range(70))
    t = torch.arange(70).float()
    forcing = torch.stack((t.remainder(5), 5 * torch.sin(t / 5), torch.full_like(t, .5)), -1)
    series = {b: HydrologySeries(days, 2 + offset + .2 * torch.sin(t / 3), forcing,
                                ("precipitation", "temperature", "pet"), b, "CH")
              for b, offset in (("a", 0.), ("target", .2))}
    dates = DateSplitConfig(DateRange("2001-01-08", "2001-01-31"),
                           DateRange("2001-02-01", "2001-02-10"),
                           DateRange("2001-02-11", "2001-02-20"))
    return series, dates


@pytest.mark.parametrize("name", ["hbv", "gr4j_cemaneige"])
@pytest.mark.parametrize("approach", ["soft_routing", "hard_routing", "distillation", "no_routing",
                                      "static_50_50", "ood_fallback", "stacking"])
def test_state_pinn_runs_all_regional_training_strategies(name, approach):
    series, dates = regional_fixture()
    catalog = CAMELSCHCatalog(".", [BasinCatalogRecord(b, b, {"height": i}) for i, b in enumerate(series)])
    config = RegionalExperimentConfig(
        ".", BasinScopeConfig(("target",), "all_basins"), dates,
        model=ModelArchitectureConfig(complex_expert="mlp", mlp_widths=(8,), fourier_frequencies=4,
                                      simple_expert="fourier"),
        strategy=TrainingStrategyConfig(approach, 1, 1, 1, 1),
        hyperparameters=HyperparameterConfig(sequence_length=7, batch_size=128),
        physics=PhysicsModelConfig(name=name),
        forecast=ForecastConfig("rolling", 3) if approach == "no_routing" else ForecastConfig(),
    )
    result = run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    assert result.predictions and not result.failures
    assert all(np.isfinite(row.physics_error) for row in result.predictions)
    assert result.resolved_config["physics_contract"]["formulation"] == "discrete_time_state_equation_pinn"
    assert set(result.resolved_config["physics_parameter_fits"][0]["basins"]) == set(series)


def test_weather_alignment_and_training_only_snow_climatology():
    series, dates = regional_fixture()
    scope = BasinScopeConfig(("target",), "all_basins")
    data = make_regional_hydrology_data(series, {}, scope, dates, sequence_length=7, include_physics=True)
    for split in (data.train, data.validation, data.test):
        for i, (day, basin) in enumerate(zip(split.target_dates, split.basin_ids)):
            index = series[basin].dates.index(day)
            torch.testing.assert_close(split.physics_weather[i], series[basin].forcings[index - 6:index + 1])
            torch.testing.assert_close(split.physical_inputs[i, :, :3], series[basin].forcings[index - 7:index])
    changed = dict(series)
    for basin, item in series.items():
        forcing = item.forcings.clone()
        forcing[torch.tensor([d > date(2001, 1, 31) for d in item.dates]), 0] *= 100
        changed[basin] = replace(item, forcings=forcing)
    rerun = make_regional_hydrology_data(changed, {}, scope, dates, sequence_length=7, include_physics=True)
    torch.testing.assert_close(data.test.physics_snow_threshold, rerun.test.physics_snow_threshold)
    torch.testing.assert_close(data.train.inputs, rerun.train.inputs)


def test_target_day_weather_changes_residual_but_not_forecast_inputs():
    series, dates = regional_fixture()
    scope = BasinScopeConfig(("target",), "all_basins")
    data = make_regional_hydrology_data(series, {}, scope, dates, sequence_length=7, include_physics=True)
    changed = dict(series); item = series["target"]; weather = item.forcings.clone()
    index = item.dates.index(data.test.target_dates[0]); weather[index, 0] += 100
    changed["target"] = replace(item, forcings=weather)
    rerun = make_regional_hydrology_data(changed, {}, scope, dates, sequence_length=7, include_physics=True)
    torch.testing.assert_close(data.test.inputs[0], rerun.test.inputs[0])
    assert data.test.physics_weather[0, -1, 0] != rerun.test.physics_weather[0, -1, 0]


def test_default_data_does_not_allocate_state_pinn_weather():
    series, dates = regional_fixture()
    data = make_regional_hydrology_data(series, {}, BasinScopeConfig(("target",), "all_basins"), dates)
    assert data.train.physics_weather is None and data.test.physics_snow_threshold is None


@pytest.mark.parametrize("name", ["hbv", "gr4j_cemaneige"])
def test_missing_weather_is_rejected(name):
    model = RoutedHydrologyModel(("previous_discharge", "day_sin", "day_cos"), 7, 1.)
    with pytest.raises(ValueError, match="precipitation, temperature and pet"):
        model.configure_physics(name)


def test_gradio_physics_selector_uses_existing_adapter_slot():
    from complexity_ensemble.app import _config_from_ui_values
    series, dates = regional_fixture()
    values = ["2001-01-08", "2001-01-31", "2001-02-01", "2001-02-10", "2001-02-11", "2001-02-20",
              "no_routing", "pinnmamba", "rbf", 1, 7, "0", 64, .001, 0., 80., .15, .05, .05,
              1, 1, 1, "8", 8, 1, 8, 4, 4, "none", .05, 0., "cpu", "automatic_q95", None,
              .99, .1, "gr4j_cemaneige"]
    config = _config_from_ui_values(".", ["target"], "all_basins", values)
    config.validate()
    assert config.physics.name == "gr4j_cemaneige"


def test_cemaneige_thermal_state_has_a_trainable_gradient():
    model = HydrologyStatePINN("gr4j_cemaneige", 6)
    states, _ = model.predict_states(torch.randn(2, 7, 6))
    assert (states[..., 1] < 0).all()
    states[..., 1].square().mean().backward()
    assert model.state_head.bias.grad[1].abs() > 0
    assert model.terminal_head.bias.grad[1].abs() > 0
