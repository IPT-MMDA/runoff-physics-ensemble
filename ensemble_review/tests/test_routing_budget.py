"""Routing budget calibration must leave training and test selection separate."""
from dataclasses import asdict, replace

import pytest

from complexity_ensemble import regional
from complexity_ensemble.configuration import config_from_mapping
from test_inference_noise import setup


def test_routing_budget_replays_validation_with_one_training_run(monkeypatch):
    config, catalog, series = setup("hard_routing", rolling=True)
    config = config_from_mapping(asdict(replace(config, hyperparameters=replace(
        config.hyperparameters, routing_budget_loss_pct=5., routing_budget_noise_level=.5,
        routing_budget_percentiles=(35., 60., 90.),
    ))))
    train, predict = regional._train, regional._test_predictions
    trained = []
    validation_calls = []

    def recorded_train(*args, **kwargs):
        trained.append(args[0])
        return train(*args, **kwargs)

    def recorded_predict(model, data, config, *args, **kwargs):
        if config.dates.validation.contains(data.test.target_dates[0]):
            assert data.test.target_dates == data.validation.target_dates
            assert model is trained[0]
            validation_calls.append(float(model.router.threshold))
        return predict(model, data, config, *args, **kwargs)

    monkeypatch.setattr(regional, "_train", recorded_train)
    monkeypatch.setattr(regional, "_test_predictions", recorded_predict)
    result = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    assert not result.failures
    assert len(trained) == 1
    report, = result.resolved_config["routing_calibration"]["seeds"]
    assert len(validation_calls) == 8
    assert [row["percentile"] for row in report["candidates"]] == [35., 60., 80., 90.]
    feasible = [row for row in report["candidates"] if row["meets_budget"]]
    if feasible:
        assert report["selected"]["clean_kge"] == max(row["clean_kge"] for row in feasible)
    else:
        assert report["status"] == "no_feasible_threshold"
        assert report["selected"] == report["original"]
    assert float(trained[0].router.threshold) == report["selected"]["threshold"]
    assert set(result.inference_noise_predictions) == {0., .5}
    levels = result.inference_noise_evaluation["levels"]
    for level, key in zip(levels, ("clean_kge", "noisy_kge")):
        kg_es = [metrics["kge"] for metrics in level["per_basin"].values()]
        assert report["test"]["selected"][key] == pytest.approx(sum(kg_es) / len(kg_es))


def test_budget_selects_best_feasible_clean_kge_and_retains_original_if_infeasible(monkeypatch):
    config, catalog, series = setup("hard_routing", rolling=True)
    config = replace(config, hyperparameters=replace(
        config.hyperparameters, routing_budget_loss_pct=5., routing_budget_percentiles=(60., 90.),
    ))
    scores = iter([
        (0.86, 0.80), (0.78, 0.76), (0.84, 0.81),  # p60, p80, p90 on validation
        (0.72, 0.66), (0.69, 0.68),                  # selected and original on test
    ])
    ordinary = regional._routing_budget_scores

    def scripted(clean, noisy, budget):
        row = ordinary(clean, noisy, budget)
        clean_kge, noisy_kge = next(scores)
        loss = 100 * (clean_kge - noisy_kge) / clean_kge
        return dict(row, clean_kge=clean_kge, noisy_kge=noisy_kge, loss_pct=loss,
                    meets_budget=loss <= budget)

    monkeypatch.setattr(regional, "_routing_budget_scores", scripted)
    result = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    assert not result.failures
    report, = result.resolved_config["routing_calibration"]["seeds"]
    assert report["selected"]["percentile"] == 90.
    assert not report["test"]["selected"]["meets_budget"]
    assert report["test"]["original"]["meets_budget"]

    scores = iter([(0.8, 0.7)] * 4 + [(0.69, 0.68)])
    result = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series)
    assert not result.failures
    report, = result.resolved_config["routing_calibration"]["seeds"]
    assert report["status"] == "no_feasible_threshold"
    assert report["selected"] == report["original"]
