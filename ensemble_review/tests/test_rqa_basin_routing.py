"""Recurrence lines respect calendar gaps and basin routes stay fixed across leads."""

from dataclasses import replace

import numpy as np
import pytest

from complexity_ensemble import regional
from ensemble_review.examples.train_rqa_basin_routing import recurrence_scores
from test_inference_noise import setup


def test_missing_day_breaks_recurring_diagonals():
    grid = np.tile([0., 1.], 6)[:, None]
    settings = dict(dimension=1, delay=1, theiler=1, target_rate=.05, min_line=3)
    assert recurrence_scores(grid, **settings)["longest_diagonal_days"] == 10
    grid[5] = np.nan
    assert recurrence_scores(grid, **settings)["longest_diagonal_days"] == 5


@pytest.mark.parametrize("rolling", [False, True])
def test_basin_routes_survive_training_leads_and_inference_noise(monkeypatch, rolling):
    config, catalog, series = setup("hard_routing", rolling)
    config = replace(config, hyperparameters=replace(config.hyperparameters, inference_noise_levels=(0., .1)))

    def fail_fit(*args, **kwargs):
        raise AssertionError("the window router should not be fitted")

    monkeypatch.setattr(regional.RoutedHydrologyModel, "fit_router", fail_fit)
    result = regional.run_regional_experiment(config, catalog=catalog, series_by_basin=series,
                                              basin_routes={"a": True, "b": False})
    assert not result.failures
    assert result.loss_traces["hard_routing"]
    assert result.resolved_config["fixed_basin_routes"] == {"a": "mlp", "b": "fourier"}
    for predictions in result.inference_noise_predictions.values():
        assert {row.basin_id for row in predictions} == {"a", "b"}
        assert {row.lead_day for row in predictions} == ({1, 2, 3} if rolling else {1})
        assert all(row.complex_weight == float(row.basin_id == "a") for row in predictions)
