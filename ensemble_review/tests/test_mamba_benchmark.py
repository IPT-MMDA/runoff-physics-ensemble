from dataclasses import replace
import json

import pytest
import torch

from complexity_ensemble import mamba_benchmark as benchmark
from complexity_ensemble.configuration import config_from_mapping
from complexity_ensemble.regional import run_regional_experiment
from test_inference_noise import setup


def test_benchmark_plan_preserves_evaluation_and_matches_actual_counts():
    config, _, _ = setup()
    config = replace(config, hyperparameters=replace(config.hyperparameters, seeds=(0, 2),
                                                     inference_noise_levels=(0., .1, .2)))
    torch.manual_seed(120)
    rng = torch.random.get_rng_state().clone()
    plan = benchmark.benchmark_plan(config, 6, 3)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert len(plan) == 10
    assert {row["architecture"] for row in plan} == set(benchmark.ARCHITECTURES)
    for job in plan:
        restored = config_from_mapping(job["config"])
        restored.validate()
        assert restored.dates == config.dates
        assert restored.basins == config.basins
        assert restored.forecast == config.forecast
        assert restored.hyperparameters.seeds == (0, 2)
        assert restored.hyperparameters.inference_noise_levels == (0., .1, .2)
        assert restored.hyperparameters.physics_weight == 0
        assert restored.strategy.approach == "no_routing"
        assert benchmark.expert_parameters(restored.model, 6, 3) == job["complex_expert_parameters"]
        if job["budget"] == "matched":
            assert job["budget_error_fraction"] <= .05
            assert restored.model.mamba_feed_forward_size <= 4 * config.model.mamba_feed_forward_size


@pytest.mark.parametrize("target", [-1, 0, 1])
def test_unusable_parameter_budgets_fail_clearly(target):
    config, _, _ = setup()
    with pytest.raises(ValueError, match="positive integer|Cannot match"):
        benchmark.benchmark_plan(config, 6, 0, target_parameters=target)


def test_benchmark_job_saves_reloadable_noise_results_and_measurements(monkeypatch, tmp_path):
    config, catalog, series = setup()
    config = replace(config, hyperparameters=replace(config.hyperparameters, inference_noise_levels=(0., .2)))
    job = benchmark.benchmark_plan(config, 6, 0, architectures=("mamba3",))[0]
    monkeypatch.setattr(benchmark, "execute_experiment", lambda cfg: run_regional_experiment(
        cfg, catalog=catalog, series_by_basin=series))
    summary = benchmark.execute_job(job, tmp_path)
    assert summary["status"] == "succeeded"
    assert summary["backend"] == "portable_pytorch_sequential"
    assert summary["runtime_seconds"] > 0
    assert summary["execution_wall_seconds"] >= summary["runtime_seconds"]
    assert summary["process_peak_rss_bytes"] is None or summary["process_peak_rss_bytes"] > 0
    assert len(summary["inference_noise_evaluation"]["levels"]) == 2
    assert summary["nse_mean"] == summary["inference_noise_evaluation"]["summary"]["aggregate"]["mean"]["nse"]
    from pathlib import Path
    manifest = json.loads((Path(summary["run_directory"]) / "run.json").read_text())
    assert manifest["resolved_config"]["mamba_benchmark"]["architecture"] == "mamba3"
