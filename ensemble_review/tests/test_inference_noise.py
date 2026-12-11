"""Inference conditions must not leak into training or scoring observations."""
from dataclasses import asdict, replace
import csv
import json
from statistics import mean, median
import zipfile

import pytest
import torch

from complexity_ensemble import regional
from complexity_ensemble.configuration import config_from_mapping
from complexity_ensemble.inference_noise import noisy_test_data, prediction_metrics
from complexity_ensemble.regional import ForecastConfig, HyperparameterConfig
from complexity_ensemble.result_registry import save_run, load_run
from complexity_ensemble.services import RunRepository, result_summary
from test_regional import _series, _dates


def setup(approach="no_routing", rolling=False):
    series = {"a": _series("a"), "b": _series("b", .2)}
    catalog = regional.CAMELSCHCatalog(".", [regional.BasinCatalogRecord(b) for b in series])
    config = regional.RegionalExperimentConfig(
        ".", regional.BasinScopeConfig(("a", "b"), "targets_only"), _dates(),
        regional.ModelArchitectureConfig(complex_expert="mlp", simple_expert="fourier",
                                         mlp_widths=(8,), fourier_frequencies=4),
        regional.TrainingStrategyConfig(approach, 1, 1, 1, 1),
        HyperparameterConfig(sequence_length=7, batch_size=128),
        forecast=ForecastConfig("rolling" if rolling else "one_day", 3),
    )
    return config, catalog, series


@pytest.mark.parametrize("levels", [(), (-.1,), (float("nan"),), (float("inf"),), (0., 0.)])
def test_invalid_noise_levels_are_rejected(levels):
    config, _, _ = setup()
    with pytest.raises(ValueError, match="inference_noise_levels"):
        replace(config, hyperparameters=replace(config.hyperparameters, inference_noise_levels=levels)).validate()


def test_noise_is_paired_coherent_and_preserves_non_observations():
    config, _, series = setup()
    data = regional.make_regional_hydrology_data(
        series, {}, config.basins, config.dates, sequence_length=7, routing_context_length=10)
    original = data.test.inputs.clone()
    low = noisy_test_data(data, .1, 4)
    high = noisy_test_data(data, .2, 4)
    assert noisy_test_data(data, 0., 4) is data
    assert low.train is data.train and low.validation is data.validation
    assert low.test.targets is data.test.targets
    assert low.test.static_inputs is data.test.static_inputs
    assert torch.equal(original, data.test.inputs)
    assert torch.equal(low.test.inputs, noisy_test_data(data, .1, 4).test.inputs)
    assert not torch.equal(low.test.inputs, noisy_test_data(data, .1, 5).test.inputs)
    torch.testing.assert_close(high.test.inputs - original, 2 * (low.test.inputs - original))
    torch.testing.assert_close(low.test.inputs[:, :, -2:], original[:, :, -2:])
    torch.testing.assert_close(low.test.inputs[0, 1:], low.test.inputs[1, :-1])
    torch.testing.assert_close(low.test.inputs, low.test.routing_inputs[:, -7:])
    torch.testing.assert_close(low.test.physical_inputs - data.test.physical_inputs,
                               (low.test.inputs - original) * data.feature_scale)


def test_missing_dynamic_values_and_availability_flags_are_not_perturbed():
    config, _, series = setup()
    data = regional.make_regional_hydrology_data(series, {}, config.basins, config.dates, sequence_length=7)
    # An optional input with an explicit missing-observation flag.
    shape = (*data.test.inputs.shape[:2], 1)
    inputs = torch.cat((data.test.inputs, torch.zeros(shape), torch.zeros(shape)), dim=-1)
    physical = torch.cat((data.test.physical_inputs, torch.zeros(shape), torch.zeros(shape)), dim=-1)
    data = replace(data, test=replace(data.test, inputs=inputs, physical_inputs=physical, routing_inputs=None),
                   feature_names=(*data.feature_names, "soil_moisture", "soil_moisture_available"),
                   feature_mean=torch.cat((data.feature_mean, torch.zeros(2))),
                   feature_scale=torch.cat((data.feature_scale, torch.ones(2))))
    noisy = noisy_test_data(data, .2, 0)
    assert torch.equal(noisy.test.inputs[:, :, -2:], inputs[:, :, -2:])


def test_history_based_routing_is_rescored_from_noisy_observations():
    config, _, series = setup()
    data = regional.make_regional_hydrology_data(
        series, {}, config.basins, config.dates, sequence_length=7, routing_context_length=10)

    class Estimator:
        def estimate(self, history):
            return torch.stack((history[:, :, 0].mean(1), torch.ones(len(history))), dim=1)

    estimator = Estimator()
    clean_features = estimator.estimate(data.test.routing_inputs)
    data = replace(data, test=replace(data.test, routing_features=clean_features))
    noisy = noisy_test_data(data, .2, 0, estimator=estimator, batch_size=3)
    torch.testing.assert_close(noisy.test.routing_features, estimator.estimate(noisy.test.routing_inputs))
    assert not torch.equal(noisy.test.routing_features, clean_features)


@pytest.mark.parametrize("approach,rolling", [("no_routing", False), ("soft_routing", True),
                                            ("persistence", True), ("seasonal_climatology", False)])
def test_models_train_once_and_metrics_average_levels_not_predictions(monkeypatch, approach, rolling):
    config, catalog, series = setup(approach, rolling)
    config = replace(config, hyperparameters=replace(config.hyperparameters, seeds=(0, 1)))
    clean = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    calls = []
    train = regional._train

    def counted_train(*args, **kwargs):
        calls.append(args[0])
        return train(*args, **kwargs)

    monkeypatch.setattr(regional, "_train", counted_train)
    config = replace(config, hyperparameters=replace(config.hyperparameters, inference_noise_levels=(.2, 0., .1)))
    result = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    assert not result.failures
    assert len(calls) == (0 if approach in {"persistence", "seasonal_climatology"} else 2)
    assert result.loss_traces == clean.loss_traces
    assert [r.predicted_mm_day for r in clean.predictions] == [r.predicted_mm_day for r in result.predictions]
    report = result.inference_noise_evaluation
    assert report["reference_level"] == 0.
    assert [r["noise_level"] for r in report["levels"]] == [0., .1, .2]
    for level in report["levels"]:
        rows = result.inference_noise_predictions[level["noise_level"]]
        assert [r.observed_mm_day for r in rows] == [r.observed_mm_day for r in clean.predictions]
        assert level["aggregate"] == prediction_metrics(rows)
        assert set(level["per_seed"]) == {"0", "1"}
    for key in ("nse", "kge", "rmse_mm_day"):
        values = [r["aggregate"][key] for r in report["levels"]]
        assert result.aggregate_metrics[key] == pytest.approx(mean(values))
        assert report["summary"]["aggregate"]["median"][key] == pytest.approx(median(values))
        for basin in series:
            values = [r["per_basin"][basin][key] for r in report["levels"]]
            assert result.per_basin_metrics[basin][key] == pytest.approx(mean(values))
        for lead, scores in result.forecast_metrics.items():
            assert scores[key] == pytest.approx(mean(r["by_lead_day"][lead][key] for r in report["levels"]))
    if approach != "seasonal_climatology":
        assert report["levels"][0]["aggregate"] != report["levels"][2]["aggregate"]


def test_saved_runs_and_artifacts_keep_exact_noise_results(tmp_path):
    config, catalog, series = setup()
    config = replace(config, hyperparameters=replace(config.hyperparameters, inference_noise_levels=(.1, .2)))
    restored = config_from_mapping(asdict(config))
    assert restored.hyperparameters.inference_noise_levels == (.1, .2)
    result = regional.run_regional_experiment(restored, catalog=catalog, series_by_basin=series)
    saved = save_run(result, tmp_path)
    report = result.inference_noise_evaluation
    assert load_run(saved.path / "run.json").inference_noise_evaluation == report
    assert result_summary(saved)["inference_noise_evaluation"] == report
    repository = RunRepository(tmp_path)
    assert repository.result(saved.run_id).inference_noise_evaluation == report
    assert set(repository.result(saved.run_id).inference_noise_predictions) == {.1, .2}
    for level, rows in result.inference_noise_predictions.items():
        loaded = list(repository.predictions(saved.run_id, level))
        assert [r.predicted_mm_day for r in loaded] == [r.predicted_mm_day for r in rows]
    with pytest.raises(ValueError, match="not available"):
        list(repository.predictions(saved.run_id, .3))
    with zipfile.ZipFile(saved.path / "regional_experiment.zip") as archive:
        assert json.loads(archive.read("inference_noise_evaluation.json")) == report
        rows = list(csv.DictReader(archive.read("inference_noise_predictions.csv").decode().splitlines()))
        assert {float(r["inference_noise"]) for r in rows} == {.1, .2}


def test_cancelled_noise_sweep_does_not_average_mismatched_seeds():
    config, catalog, series = setup()
    config = replace(config, hyperparameters=replace(config.hyperparameters, inference_noise_levels=(0., .1)))
    token = regional.CancellationToken()

    def progress(fraction, message):
        if message.startswith("Evaluating seed 0: inference noise 0"):
            token.cancel()

    result = regional.run_regional_experiment(config, progress, token, catalog=catalog, series_by_basin=series)
    assert result.cancelled
    assert not result.predictions
    assert not result.aggregate_metrics
