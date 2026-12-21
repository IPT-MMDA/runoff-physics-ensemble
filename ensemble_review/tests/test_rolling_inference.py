"""Batched rolling forecasts must match an issue-time serial rollout."""
from __future__ import annotations
from dataclasses import fields, replace
from datetime import timedelta

import pytest
import torch

from complexity_ensemble import regional
from complexity_ensemble.hydrology import RoutedHydrologyModel
from complexity_ensemble.hydrology_complexity import TakensDimensionEstimator
from complexity_ensemble.inference_noise import noisy_test_data
from complexity_ensemble.ood import MahalanobisOODDetector
from complexity_ensemble.regional import PredictionRecord, _predict_with_approach
from test_inference_noise import setup


# Independent reference for history, issue boundaries, routing and record order.
def serial_predictions(
    model: RoutedHydrologyModel, data: RegionalHydrologyData,
    config: RegionalExperimentConfig, seed: int, device: torch.device,
    *, stacking_weight: float | None, ood_detector: MahalanobisOODDetector | None,
    complexity_estimates: list[torch.Tensor] | None = None,
) -> list[PredictionRecord]:
    """Forecast each block using the observations available at its issue date."""
    result: list[PredictionRecord] = []
    q_index = data.feature_names.index("previous_discharge")
    scale = float(data.discharge_scale)
    mean = float(data.feature_mean[q_index])
    std = float(data.feature_scale[q_index])
    horizon = config.forecast.horizon_days
    held_indices = [i for i, name in enumerate(data.feature_names)
                    if name not in {"previous_discharge", "day_sin", "day_cos"}]
    estimator = getattr(model, "complexity_estimator", None)
    if config.strategy.approach not in {"soft_routing", "hard_routing", "distillation"}:
        estimator = None
    for basin in data.target_basins:
        indices = [index for index, item in enumerate(data.test.basin_ids) if item == basin]
        indices.sort(key=lambda index: data.test.target_dates[index])
        continuous: list[list[int]] = []
        for index in indices:
            if (not continuous or data.test.target_dates[index]
                    != data.test.target_dates[continuous[-1][-1]] + timedelta(days=1)):
                continuous.append([])
            continuous[-1].append(index)
        for segment in continuous:
            for offset in range(0, len(segment), horizon):
                block = segment[offset:offset + horizon]
                issue_date = data.test.target_dates[block[0]] - timedelta(days=1)
                issue_observations = data.test.inputs[block[0], -1, held_indices].to(device)
                issue_physical = data.test.physical_inputs[block[0], -1, held_indices].to(device)
                predicted_flow: dict[date, float] = {}
                for lead, index in enumerate(block, 1):
                    day = data.test.target_dates[index]
                    normalized = data.test.inputs[index:index + 1].to(device).clone()
                    physical = data.test.physical_inputs[index:index + 1].to(device).clone()
                    history = None
                    if estimator is not None:
                        assert data.test.routing_inputs is not None
                        history = data.test.routing_inputs[index:index + 1].to(device).clone()
                        issue_history = data.test.routing_inputs[block[0], -1, held_indices].to(device)
                        for history_index in range(history.shape[1]):
                            history_date = day - timedelta(days=history.shape[1] - history_index)
                            if history_date > issue_date:
                                history[0, history_index, held_indices] = issue_history
                            if history_date in predicted_flow:
                                history[0, history_index, q_index] = (predicted_flow[history_date] - mean) / std
                    for sequence_index in range(normalized.shape[1]):
                        input_date = day - timedelta(days=normalized.shape[1] - sequence_index)
                        if input_date > issue_date:
                            normalized[0, sequence_index, held_indices] = issue_observations
                            physical[0, sequence_index, held_indices] = issue_physical
                        if input_date in predicted_flow:
                            value = predicted_flow[input_date]
                            physical[0, sequence_index, q_index] = value
                            normalized[0, sequence_index, q_index] = (value - mean) / std
                    static = data.test.static_inputs[index:index + 1].to(device)
                    routing_features = estimator.estimate(history) if history is not None else None
                    if routing_features is not None and complexity_estimates is not None:
                        complexity_estimates.append(routing_features.detach().cpu())
                    output, ood_score = _predict_with_approach(
                        model, normalized, static, config.strategy.approach,
                        stacking_weight=stacking_weight, ood_detector=ood_detector,
                        routing_features=routing_features,
                    )
                    value = float(output.discharge[0, 0].cpu()) * scale
                    predicted_flow[day] = value
                    physics_kwargs = {}
                    if getattr(model, "state_pinn", None) is not None:
                        physics_kwargs = dict(normalized_inputs=normalized, static_inputs=static,
                            physics_weather=data.test.physics_weather[index:index + 1].to(device),
                            physics_snow_threshold=data.test.physics_snow_threshold[index:index + 1].to(device))
                    residual = float(model.physics_residual(output.discharge, physical, **physics_kwargs).square()[0].cpu()) if getattr(model, "physics_available", False) else float("nan")
                    result.append(PredictionRecord(
                        seed, basin, day, float(data.test.targets[index]) * scale, value,
                        float(output.complex_weight[0].cpu()), residual,
                        float(ood_score[0].cpu()),
                        float(ood_detector.threshold.cpu()) if ood_detector is not None else float("nan"),
                        issue_date, lead,
                    ))
    return result


def fixture(approach="no_routing", architecture="mamba3", physics="linear_reservoir",
            *, estimator=False, horizon=9, device="cpu"):
    config, _, series = setup(approach, True)
    series = {basin: replace(item,
        forcings=torch.cat((item.forcings, torch.arange(len(item.dates))[:, None].float() / 10,
                            (torch.arange(len(item.dates))[:, None] % 2).float()), dim=-1),
        forcing_names=(*item.forcing_names, "snow_water_equivalent", "snow_water_equivalent_available"))
        for basin, item in series.items()}
    config = replace(config,
        model=replace(config.model, complex_expert=architecture, mamba_hidden_size=8,
                      mamba_feed_forward_size=16, lstm_hidden_size=8),
        forecast=replace(config.forecast, horizon_days=horizon),
        hyperparameters=replace(config.hyperparameters, batch_size=3))
    data = regional.make_regional_hydrology_data(series, {"a": {"area": 5}, "b": {"area": 20}},
        config.basins, config.dates, sequence_length=7, routing_context_length=10, include_physics=True)
    # Shuffle samples, remove a day and truncate the other basin. This creates
    # gaps, different issue dates, and partial blocks within the same batch.
    keep = [i for i, (basin, day) in enumerate(zip(data.test.basin_ids, data.test.target_dates))
            if not (basin == "a" and day == data.test.target_dates[4])
            and not (basin == "b" and day > data.test.target_dates[12])]
    keep.reverse()
    split = data.test
    split = replace(split, **{f.name: (getattr(split, f.name)[keep] if isinstance(getattr(split, f.name), torch.Tensor)
        else tuple(getattr(split, f.name)[i] for i in keep))
        for f in fields(split) if getattr(split, f.name) is not None})
    data = replace(data, test=split)
    torch.manual_seed(42)
    simple_kwargs, complex_kwargs = regional._architecture_kwargs(config.model,
        7 * len(data.feature_names) + len(data.static_feature_names))
    complexity = TakensDimensionEstimator(data.feature_names.index("previous_discharge"),
        embedding_dim=2, delay=1, context_length=10) if estimator else None
    model = RoutedHydrologyModel(data.feature_names, 7, data.discharge_scale,
        simple_kind="fourier", complex_kind=architecture, simple_kwargs=simple_kwargs,
        complex_kwargs=complex_kwargs, static_dim=len(data.static_feature_names),
        routing="takens" if estimator else "learned" if approach == "learned_gate" else "morse",
        complexity_estimator=complexity)
    model.configure_physics(physics, len(data.static_feature_names))
    model.to(device).eval()
    routing_features = complexity.estimate(data.train.routing_inputs).to(device) if complexity else None
    model.fit_router(data.train.inputs.to(device), routing_features)
    detector = (MahalanobisOODDetector(.8).fit(data.train.inputs.to(device), data.train.static_inputs.to(device))
                if approach == "ood_fallback" else None)
    return config, data, model, detector


def assert_same_records(actual, expected, *, rtol=2e-5, atol=2e-6):
    assert len(actual) == len(expected)
    for name in ("seed", "basin_id", "target_date", "issue_date", "lead_day", "observed_mm_day"):
        assert [getattr(row, name) for row in actual] == [getattr(row, name) for row in expected]
    for name in ("predicted_mm_day", "complex_weight", "physics_error", "ood_score", "ood_threshold"):
        torch.testing.assert_close(torch.tensor([getattr(row, name) for row in actual]),
                                   torch.tensor([getattr(row, name) for row in expected]),
                                   rtol=rtol, atol=atol, equal_nan=True, msg=name)


@pytest.mark.parametrize("approach", ["no_routing", "static_50_50", "stacking", "ood_fallback",
                                    "soft_routing", "hard_routing", "distillation", "learned_gate"])
@pytest.mark.parametrize("noise", [0., .2])
@torch.no_grad()
def test_batched_forecasts_match_serial_reference(approach, noise):
    config, data, model, detector = fixture(approach)
    data = noisy_test_data(data, noise, 3)
    before = data.test.inputs.clone(), data.test.physical_inputs.clone(), data.test.routing_inputs.clone()
    kwargs = dict(stacking_weight=.35, ood_detector=detector)
    expected = serial_predictions(model, data, config, 3, torch.device("cpu"), **kwargs)
    actual = regional._rolling_test_predictions(model, data, config, 3, torch.device("cpu"), **kwargs)
    assert_same_records(actual, expected)
    assert {row.basin_id for row in actual} == {"a", "b"}
    for value, original in zip((data.test.inputs, data.test.physical_inputs, data.test.routing_inputs), before):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


@pytest.mark.parametrize("physics", ["linear_reservoir", "hbv", "gr4j_cemaneige"])
@torch.no_grad()
def test_batched_routing_history_and_physics_match_serial(physics):
    config, data, model, _ = fixture("soft_routing", "mlp", physics, estimator=True)
    data = noisy_test_data(data, .1, 2, estimator=model.complexity_estimator)
    kwargs = dict(stacking_weight=None, ood_detector=None)
    expected_scores, scores = [], []
    expected = serial_predictions(model, data, config, 2, torch.device("cpu"),
                                  complexity_estimates=expected_scores, **kwargs)
    actual = regional._rolling_test_predictions(model, data, config, 2, torch.device("cpu"),
                                               complexity_estimates=scores, **kwargs)
    assert_same_records(actual, expected)
    torch.testing.assert_close(torch.cat(scores), torch.cat(expected_scores), rtol=2e-5, atol=2e-6)


@torch.no_grad()
def test_post_issue_observations_do_not_change_predictions_or_routes(monkeypatch):
    config, data, model, _ = fixture("hard_routing", "mlp", estimator=True, horizon=3)
    monkeypatch.setattr(model.complexity_estimator, "estimate", lambda history: history[:, -1, :1])
    block = regional._rolling_issue_blocks(data.test, data.target_basins, 3)[0]
    assert len(block) == 3
    precipitation = data.feature_names.index("precipitation")
    discharge = data.feature_names.index("previous_discharge")
    changed = {}
    for name in ("inputs", "physical_inputs", "routing_inputs"):
        values = getattr(data.test, name).clone()
        for lead, index in enumerate(block[1:], 1):
            values[index, -lead:, [precipitation, discharge]] += 100
        changed[name] = values

    def predict(split):
        scores = []
        rows = regional._rolling_test_predictions(
            model, replace(data, test=split), config, 0, torch.device("cpu"),
            stacking_weight=None, ood_detector=None, compute_physics=False,
            complexity_estimates=scores,
        )
        return rows[:3], torch.cat(scores)[:3]

    expected, expected_scores = predict(data.test)
    actual, actual_scores = predict(replace(data.test, **changed))
    assert_same_records(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_scores, expected_scores, rtol=0, atol=0)


@pytest.mark.parametrize("architecture", ["mlp", "pinnmamba", "mamba", "mamba2", "mamba3", "lightmamba", "lstm"])
@torch.no_grad()
def test_all_experts_use_bounded_batches_and_match_serial(architecture):
    config, data, model, _ = fixture(architecture=architecture, horizon=3)
    kwargs = dict(stacking_weight=None, ood_detector=None)
    expected = serial_predictions(model, data, config, 0, torch.device("cpu"), **kwargs)
    batches = []
    hook = model.complex_expert.register_forward_pre_hook(lambda module, args: batches.append(len(args[0])))
    actual = regional._rolling_test_predictions(model, data, config, 0, torch.device("cpu"), **kwargs)
    hook.remove()
    assert_same_records(actual, expected)
    assert max(batches) == config.hyperparameters.batch_size
    assert len(batches) < len(actual)
    assert sum(batches) == len(actual)


@pytest.mark.parametrize("device", ["mps", "cuda"])
@torch.no_grad()
def test_accelerator_batching_matches_serial(device):
    available = torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()
    if not available:
        pytest.skip(f"{device} is unavailable")
    config, data, model, _ = fixture(device=device)
    kwargs = dict(stacking_weight=None, ood_detector=None)
    expected = serial_predictions(model, data, config, 0, torch.device(device), **kwargs)
    actual = regional._rolling_test_predictions(model, data, config, 0, torch.device(device), **kwargs)
    assert_same_records(actual, expected, rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_progress_and_cancellation_between_batches():
    config, data, model, _ = fixture()
    token = regional.CancellationToken()
    calls, progress = [], []
    hook = model.complex_expert.register_forward_pre_hook(lambda module, args: calls.append(len(args[0])))

    def callback(fraction, message):
        progress.append((fraction, message))
        token.cancel()

    rows = regional._rolling_test_predictions(model, data, config, 0, torch.device("cpu"),
        stacking_weight=None, ood_detector=None, progress_callback=callback, cancellation_token=token)
    hook.remove()
    assert not rows
    assert len(progress) == 1
    assert 0 < progress[0][0] < 1
    assert "rolling forecasts" in progress[0][1]
    assert len(calls) == config.forecast.horizon_days


def test_cancelled_batch_does_not_commit_partial_noise_sweep():
    config, catalog, series = setup("soft_routing", True)
    config = replace(config, hyperparameters=replace(config.hyperparameters,
        batch_size=2, seeds=(0, 1), inference_noise_levels=(0., .1)))
    token = regional.CancellationToken()
    progress = []

    def callback(fraction, message):
        progress.append(fraction)
        if "Evaluating seed 1" in message and "rolling forecasts" in message:
            token.cancel()

    result = regional.run_regional_experiment(config, callback, token, catalog=catalog, series_by_basin=series)
    assert not result.failures and result.cancelled
    assert {r.seed for r in result.predictions} == {0}
    assert all({r.seed for r in rows} == {0} for rows in result.inference_noise_predictions.values())
    assert progress == sorted(progress)
    assert max(progress) < 1


@torch.no_grad()
def test_complete_progress_and_no_available_physics():
    config, data, model, _ = fixture(horizon=3)
    model.physics_available = False
    progress = []
    rows = regional._rolling_test_predictions(model, data, config, 0, torch.device("cpu"),
        stacking_weight=None, ood_detector=None,
        progress_callback=lambda fraction, message: progress.append(fraction))
    assert len(rows) == len(data.test.inputs)
    assert all(torch.isnan(torch.tensor(row.physics_error)) for row in rows)
    assert progress == sorted(progress) and progress[-1] == 1
