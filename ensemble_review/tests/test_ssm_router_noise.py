import math
from dataclasses import replace

import pytest
import torch

from complexity_ensemble.hydrology import RoutedHydrologyModel
from complexity_ensemble.inference_noise import noisy_test_data
from complexity_ensemble.regional import PredictionRecord, make_regional_hydrology_data
from ensemble_review.examples.benchmark_sparse_morse_inference import sparse_predictor
from ensemble_review.examples.evaluate_mamba_basin_holdout import evaluate_noise_type
from ensemble_review.examples.train_ssm_router_stabilization import (
    lag_correlation, multiplicative_geometry, noise_geometry, perturb, policy_predictor,
)
from test_inference_noise import setup


@pytest.fixture
def data():
    config, _, series = setup()
    return make_regional_hydrology_data(series, {}, config.basins, config.dates, sequence_length=7)


def test_ar1_keeps_shared_days_and_uses_stationary_initial_draw(data):
    rho = .7
    white = noisy_test_data(data, .2, 3).test.inputs - data.test.inputs
    correlated = noisy_test_data(data, .2, 3, temporal_correlation=rho).test.inputs - data.test.inputs
    torch.testing.assert_close(correlated[0, 0], white[0, 0])
    torch.testing.assert_close(correlated[0, 1:],
                               rho * correlated[0, :-1] + math.sqrt(1 - rho**2) * white[0, 1:])
    torch.testing.assert_close(correlated[0, 1:], correlated[1, :-1])


def test_multiplicative_rain_noise_preserves_dry_days_and_target_flow(data):
    column = data.feature_names.index("precipitation")
    physical = data.test.physical_inputs.clone()
    physical[..., column] = torch.where(physical[..., column] < 1, 0, physical[..., column])
    inputs = (physical - data.feature_mean) / data.feature_scale
    data = replace(data, test=replace(data.test, physical_inputs=physical, inputs=inputs))
    perturbed = perturb(data, .2, 3, ("precipitation",), rho=.5, log_sd=.25).test
    rain = perturbed.physical_inputs[..., column]
    assert torch.equal(rain == 0, physical[..., column] == 0)
    assert (rain >= 0).all() and not torch.equal(rain, physical[..., column])
    torch.testing.assert_close(perturbed.inputs[0, 1:], perturbed.inputs[1, :-1])
    assert torch.equal(perturbed.inputs[..., 1:], inputs[..., 1:])
    assert perturbed.targets is data.test.targets


@pytest.mark.parametrize(("noise_type", "rho", "affected"), [
    ("gaussian", 0., ("precipitation", "temperature", "pet", "previous_discharge")),
    ("ar1", .7, ("precipitation", "temperature", "pet", "previous_discharge")),
    ("rainfall-lognormal", .5, ("precipitation",)),
    ("discharge-lognormal", .9, ("previous_discharge",)),
])
def test_holdout_noise_report_and_perturbed_features(data, noise_type, rho, affected):
    rows = [
        PredictionRecord(0, basin, day, float(target), float(target) * .9, 1.)
        for basin, day, target in zip(data.test.basin_ids, data.test.target_dates, data.test.targets)
    ]

    def predict(noisy):
        changed = (noisy.test.inputs != data.test.inputs).any(dim=(0, 1))
        assert tuple(name for name, changed in zip(data.feature_names, changed) if changed) == affected
        assert noisy.test.targets is data.test.targets
        return rows

    predictions, report = evaluate_noise_type(noise_type, (0., .2), data, 0, predict, rows)
    assert predictions[0.] is rows
    assert report["noise_type"] == noise_type
    assert report["lag_one_correlation"] == rho
    level = report["levels"][1]
    assert all(rms > 0 for rms in level["realized_standardized_rms_by_feature"].values())
    reference = report["multiplicative_training_reference_rms_standardized"]
    if reference is not None:
        assert level["multiplicative_error_cv"] * reference == pytest.approx(.2)


@pytest.mark.parametrize("feature,feedback", [
    ("precipitation", 0), ("precipitation", 2), ("previous_discharge", 2),
])
def test_multiplicative_score_correction_recovers_clean_energy_in_expectation(data, feature, feedback):
    seq = data.test.inputs.size(1)
    model = RoutedHydrologyModel(data.feature_names, seq, data.discharge_scale)
    column = data.feature_names.index(feature)
    clean = data.test.inputs[0].clone()
    rho, log_sd = .65, .45
    draw = torch.randn(24000, seq, generator=torch.Generator().manual_seed(123))
    latent = draw @ torch.linalg.cholesky(lag_correlation(seq, rho)).T.float()
    error = torch.expm1(log_sd * latent - .5 * log_sd**2)
    if feedback:
        if feature == "previous_discharge":
            error[:, -feedback:] = 0
        else:
            issue_index = seq - feedback - 1
            clean[-feedback:, column] = clean[issue_index, column]
            error[:, -feedback:] = error[:, issue_index:issue_index + 1]
    noisy = clean.expand(len(draw), -1, -1).clone()
    noisy[:, :, column] += error * (clean[:, column] + data.feature_mean[column] / data.feature_scale[column])
    gradient = model.router.morse_gradient(noisy.flatten(1))
    moments = multiplicative_geometry(model, data, 3, feature, rho, torch.device("cpu"))(log_sd)
    bias, sd = moments(noisy, gradient, feedback, True)
    target = model.router.complexity(clean.reshape(1, -1)).square().item()
    energy = gradient.square().sum(dim=1)
    assert (sd >= 0).all()
    assert energy.mean().item() > target * 1.1
    assert (energy - bias).mean().item() == pytest.approx(target, rel=.025)


def test_gaussian_score_correction_counts_persisted_weather_as_one_sensor_draw(data):
    length = data.test.inputs.size(1)
    feature = "precipitation"
    column = data.feature_names.index(feature)
    feature_count = len(data.feature_names)
    model = RoutedHydrologyModel(data.feature_names, length, data.discharge_scale)
    operator = model.router.morse_gradient(torch.eye(length * feature_count, dtype=torch.float64)).T
    weather_columns = operator[:, column::feature_count]
    issue = length - 3
    expected = (weather_columns[:, :issue].square().sum()
                + weather_columns[:, issue:].sum(dim=1).square().sum())
    _, bias, _ = noise_geometry(
        model, data.feature_names, length, 3, (feature,), torch.device("cpu"), torch.float32,
    )[2]
    assert bias == pytest.approx(float(expected))


@pytest.mark.parametrize("debias", [False, True])
@pytest.mark.parametrize("all_rbf", [False, True])
@torch.inference_mode()
def test_sparse_router_dispatches_only_selected_rows(data, debias, all_rbf):
    inputs, static = data.test.inputs, data.test.static_inputs
    seq = inputs.size(1)
    model = RoutedHydrologyModel(data.feature_names, seq, data.discharge_scale, complex_kind="mlp").eval()
    scores = model.router.complexity(inputs.flatten(1))
    model.router.threshold.fill_(scores.max() + 1 if all_rbf else scores.median())
    geometry = noise_geometry(model, data.feature_names, seq, 3,
                              ("precipitation", "previous_discharge"), torch.device("cpu"), inputs.dtype)
    level, feedback = .2, 1
    dense = policy_predictor(model, "debiased_hard" if debias else "hard", geometry, level, 0., 1., 1.)
    expected = dense(inputs, static, feedback)
    counts = {"rbf": 0, "complex": 0}

    def record(name):
        def hook(_module, args):
            counts[name] += len(args[0])
        return hook

    model.simple_expert.register_forward_pre_hook(record("rbf"))
    model.complex_expert.register_forward_pre_hook(record("complex"))
    bias = [level**2 * item[1] for item in geometry] if debias else None
    actual = sparse_predictor(model, squared_bias_by_lead=bias)(inputs, static, feedback)
    selected = int(expected.complex_weight.sum())
    assert counts == {"complex": selected, "rbf": len(inputs) - selected}
    assert selected == 0 if all_rbf else 0 < selected < len(inputs)
    torch.testing.assert_close(actual.complex_weight, expected.complex_weight)
    torch.testing.assert_close(actual.discharge, expected.discharge)
