"""Main-pipeline MoE integration, independence from complexity, and leakage checks."""
from dataclasses import asdict, replace
from datetime import timedelta

import pytest
import torch

from complexity_ensemble import regional
from complexity_ensemble.configuration import config_from_mapping
from complexity_ensemble.hydrology import RoutedHydrologyModel
from complexity_ensemble.routing import LearnedRouter
from complexity_ensemble.result_registry import save_run, load_run
from test_inference_noise import setup


def spy_training(monkeypatch):
    observations = []
    original = regional._train

    def train(model, *args, **kwargs):
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        original(model, *args, **kwargs)
        after = {name: p.detach().clone() for name, p in model.named_parameters()}
        observations.append((model, before, after))

    monkeypatch.setattr(regional, "_train", train)
    return observations


@pytest.mark.parametrize("architecture,simple,rolling", [
    ("mlp", "fourier", False), ("pinnmamba", "rbf", False),
    ("mamba", "fourier", False), ("mamba2", "rbf", True),
    ("mamba3", "fourier", True), ("lightmamba", "rbf", False),
    ("lstm", "fourier", False),
])
def test_joint_gate_training_noise_and_saved_runs(monkeypatch, tmp_path, architecture, simple, rolling):
    config, catalog, series = setup("learned_gate", rolling)
    config = replace(config,
        model=replace(config.model, complex_expert=architecture, simple_expert=simple),
        hyperparameters=replace(config.hyperparameters, learned_gate_hidden_size=9,
            learned_gate_target_complex_fraction=.6, inference_noise_levels=(0., .2)))
    observations = spy_training(monkeypatch)
    result = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    assert not result.failures
    assert result.predictions
    assert set(result.loss_traces) == {"learned_gate"}
    model, before, after = observations[0]
    assert isinstance(model.router, LearnedRouter)
    assert model.complexity_estimator is None
    assert model.router.net[0].out_features == 9
    assert model.router.target_complex_fraction == .6
    for prefix in ("router.", "simple_expert.", "complex_expert."):
        assert any(not torch.equal(value, after[name]) for name, value in before.items() if name.startswith(prefix))
    assert result.parameter_count == sum(p.numel() for p in model.parameters() if p.requires_grad)
    report = result.inference_noise_evaluation
    assert len(report["levels"]) == 2
    clean = result.inference_noise_predictions[0.]
    noisy = result.inference_noise_predictions[.2]
    assert all(0 < row.complex_weight < 1 for row in clean + noisy)
    assert any(a.complex_weight != b.complex_weight for a, b in zip(clean, noisy))
    assert [r.observed_mm_day for r in clean] == [r.observed_mm_day for r in noisy]
    assert result.routing_diagnostics["learned_gate_active"]
    assert not result.routing_diagnostics["complexity_routing_active"]
    assert result.routing_diagnostics["complexity_method"] == "none"
    assert result.resolved_config["learned_gate"]["parameter_count"] == sum(p.numel() for p in model.router.parameters())
    saved = save_run(result, tmp_path)
    loaded = load_run(saved.path / "run.json")
    assert loaded.config["strategy"]["approach"] == "learned_gate"
    assert loaded.config["learned_gate"] == result.resolved_config["learned_gate"]
    assert loaded.inference_noise_evaluation == report
    assert config_from_mapping(loaded.config).hyperparameters == config.hyperparameters


def test_learned_gate_does_not_use_complexity_settings_or_extra_history(monkeypatch):
    config, catalog, series = setup("learned_gate")
    clean = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series)

    def forbidden(*args, **kwargs):
        raise AssertionError("A learned gate must not construct a complexity estimator")

    monkeypatch.setattr(regional, "build_hydrology_complexity_estimator", forbidden)
    monkeypatch.setattr("complexity_ensemble.hydrology.hydrology_morse_gradient", forbidden)
    config = replace(config, hyperparameters=replace(config.hyperparameters,
        complexity_method="ph", routing_context_length=1, embedding_dim=0,
        complexity_percentile=0, gate_temperature=0, ph_min_persistence=-1))
    config.validate()
    noisy_settings = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    assert not noisy_settings.failures
    assert noisy_settings.loss_traces == clean.loss_traces
    assert [(r.predicted_mm_day, r.complex_weight) for r in noisy_settings.predictions] == [
        (r.predicted_mm_day, r.complex_weight) for r in clean.predictions]


def test_gate_and_experts_are_fit_only_on_training_observations(monkeypatch):
    config, catalog, series = setup("learned_gate")
    observed = spy_training(monkeypatch)
    result = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    changed = {}
    for basin, item in series.items():
        discharge = item.discharge.clone()
        discharge[torch.tensor([day >= config.dates.validation.resolved().start for day in item.dates])] += 100
        changed[basin] = replace(item, discharge=discharge)
    rerun = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=changed)
    assert not result.failures and not rerun.failures
    assert result.loss_traces == rerun.loss_traces
    for name, weights in observed[0][2].items():
        torch.testing.assert_close(weights, observed[1][2][name], rtol=0, atol=0)


def test_rolling_gate_does_not_see_future_observed_flow(monkeypatch):
    config, catalog, series = setup("learned_gate", True)
    observed = spy_training(monkeypatch)
    regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    model = observed[0][0]
    _, data, _, _ = regional.prepare_regional_data(config, catalog=catalog, series_by_basin=series)
    q = data.feature_names.index("previous_discharge")
    inputs, physical = data.test.inputs.clone(), data.test.physical_inputs.clone()
    # Alter only observations that become unavailable inside the first issue.
    first = data.test.target_dates[0]
    for i in range(3):
        for t in range(inputs.shape[1]):
            if data.test.target_dates[i] - timedelta(days=inputs.shape[1] - t) >= first:
                inputs[i, t, q] = 1000
                physical[i, t, q] = 1000
    changed = replace(data, test=replace(data.test, inputs=inputs, physical_inputs=physical))
    def predict(value):
        with torch.no_grad():
            return regional._rolling_test_predictions(model, value, config, 0, torch.device("cpu"),
                                                       stacking_weight=None, ood_detector=None)
    before, after = predict(data), predict(changed)
    assert [r.predicted_mm_day for r in before] == [r.predicted_mm_day for r in after]
    assert [r.complex_weight for r in before] == [r.complex_weight for r in after]


@pytest.mark.parametrize("updates", [
    {"learned_gate_hidden_size": 0}, {"learned_gate_hidden_size": True},
    {"learned_gate_target_complex_fraction": -.1}, {"learned_gate_target_complex_fraction": 1.1},
    {"learned_gate_target_complex_fraction": float("nan")},
])
def test_invalid_learned_gate_configuration(updates):
    config, _, _ = setup("learned_gate")
    with pytest.raises(ValueError, match="learned_gate"):
        replace(config, hyperparameters=replace(config.hyperparameters, **updates)).validate()


def test_old_configs_keep_defaults_and_existing_low_level_router_behavior():
    config, _, _ = setup()
    value = asdict(config)
    value["hyperparameters"].pop("learned_gate_hidden_size")
    value["hyperparameters"].pop("learned_gate_target_complex_fraction")
    restored = config_from_mapping(value)
    assert restored.hyperparameters.learned_gate_hidden_size == 32
    assert restored.hyperparameters.learned_gate_target_complex_fraction == .5
    model = RoutedHydrologyModel(("precipitation", "pet", "previous_discharge"), 3, 1., routing="learned")
    assert model.router.target_complex_fraction == pytest.approx(.2)
