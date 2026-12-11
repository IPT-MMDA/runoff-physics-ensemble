"""Independent structures, routing, masking, cancellation and portable results."""
from dataclasses import replace
from datetime import date
import json

import numpy as np
import pytest
import torch

from complexity_ensemble.kan_benchmarks import (
    LOCAL_BENCHMARK_MODELS, HBV_PARAMETERS, GR4J_PARAMETERS, fit_benchmark,
    simulate_hbv, simulate_gr4j, triangular_weights, gr4j_weights,
)
from complexity_ensemble.kan_case_study import BasinData, StudyCancelled, prepare_data, run_case_study
from test_kan_case_study import small_config, synthetic_series


def defaults(specs):
    return np.array([s[3] for s in specs])[:, None]


def config(**kwargs):
    return replace(small_config(), selected_models=LOCAL_BENCHMARK_MODELS, source_basins=(), validation_basins=(),
                   benchmark_iterations=3, benchmark_population=2, **kwargs)


def test_routing_preserves_volume_for_fractional_and_extreme_time_constants():
    for weights in (triangular_weights(np.array([1., 1.1, 2.5, 7.])),
                    *gr4j_weights(np.array([.5, 1., 1.7, 10.]))):
        assert np.all(weights >= 0.)
        np.testing.assert_allclose(weights.sum(axis=0), 1.)


def test_hbv_stores_excess_rain_routes_and_eventually_releases_groundwater():
    forcing = np.zeros((2200, 3)); forcing[:, 1] = 10.; forcing[0, 0] = 1000.
    parameters = defaults(HBV_PARAMETERS); parameters[5] = 30.  # FC
    flow = simulate_hbv(forcing, parameters)[:, 0]
    assert np.all(flow >= 0.) and np.isfinite(flow).all()
    # No PET, no snow, SCF=1: the 30 mm soil store remains full. All other
    # water must eventually emerge through groundwater and the routing kernel.
    assert flow.sum() == pytest.approx(970., abs=1e-6)
    assert flow[0] < flow.max()  # routing delays the pulse


@pytest.mark.parametrize("model", ["hbv", "gr4j"])
def test_cold_precipitation_is_stored_then_melts_into_the_rainfall_runoff_model(model):
    cold = np.zeros((100, 3)); cold[:, 1] = 5.; cold[0] = [50., -5., 0.]
    warm = cold.copy(); warm[0] = [0., 5., 0.]; warm[1, 0] = 50.
    if model == "hbv":
        params = defaults(HBV_PARAMETERS); params[1] = 10.  # melts all snow next day
        run = lambda weather: simulate_hbv(weather, params)
    else:
        params = defaults(GR4J_PARAMETERS); params[4] = 0.; params[5] = 10.
        run = lambda weather: simulate_gr4j(weather, params, 1.)
    np.testing.assert_allclose(run(cold), run(warm), atol=1e-12)
    dry = warm.copy(); dry[:, 0] = 0.
    np.testing.assert_array_equal(run(dry), 0.)


def test_gr4j_exchange_free_simulation_cannot_create_water():
    rng = np.random.default_rng(4)
    forcing = np.column_stack((rng.exponential(3., 500), np.full(500, 10.), np.zeros(500)))
    parameters = np.repeat(defaults(GR4J_PARAMETERS), 3, axis=1)
    parameters[0] = [10., 350., 3000.]; parameters[3] = [.5, 1.7, 10.]
    flow = simulate_gr4j(forcing, parameters, 1.)
    assert np.isfinite(flow).all() and (flow >= 0.).all()
    assert (np.cumsum(flow, axis=0) <= np.cumsum(forcing[:, 0])[:, None] + 1e-8).all()
    assert (flow.sum(axis=0) > 0.).all()


def test_gr4j_matches_published_airgr_hydpy_reference_hydrograph():
    # HydPy's airGR L0123001 comparison, first five daily qh values (mm/day):
    # https://hydpy-dev.github.io/hydpy/master/gland_gr4.html#base-example
    # Nonempty initial stores are specified by that reference, not fitted.
    params = np.array([257.238, 1.012, 88.235, 2.208, .5, 3.])[:, None]
    forcing = np.column_stack(([0., 9.3, 3.2, 7.3, 0.], np.full(5, 10.), [.3, .4, .4, .3, .1]))
    flow = simulate_gr4j(forcing, params, 1., initial_stores=(.3 * 257.238, .5 * 88.235))[:, 0]
    np.testing.assert_allclose(flow, [.759709, .728078, .750358, .770004, .772158], atol=5e-7, rtol=0.)


@pytest.mark.parametrize("method", LOCAL_BENCHMARK_MODELS)
def test_withheld_training_validation_and_test_discharge_cannot_affect_fits(method):
    cfg = config()
    item = prepare_data(cfg, series_by_basin=synthetic_series())["target"]
    mask = torch.zeros_like(item.train); mask[item.train.nonzero().flatten()[:6]] = True
    baseline, report = fit_benchmark(method, item, mask, cfg, 42)
    poisoned = item.observed.clone(); poisoned[~mask] = float("nan")
    again, repeated = fit_benchmark(method, replace(item, observed=poisoned), mask, cfg, 42)
    torch.testing.assert_close(baseline, again, rtol=0, atol=0)
    assert report == repeated
    assert report["training_labels"] == 6
    json.dumps(report, allow_nan=False)
    if method != "climatology_target_target":
        assert report["trace"][-1] <= report["trace"][0]
        # Future meteorology may affect predictions, never the calibration.
        future = item.forcing.clone()
        future[torch.tensor([d > date.fromisoformat(cfg.train_end) for d in item.dates]), 0] *= 10
        _, other = fit_benchmark(method, replace(item, forcing=future), mask, cfg, 42)
        assert other == report


def test_climatology_uses_only_permitted_months_and_falls_back_without_leakage():
    dates = (date(2001, 1, 1), date(2001, 1, 2), date(2001, 2, 1), date(2001, 3, 1))
    observed = torch.tensor([2., 4., 9., 999.])
    mask = torch.tensor([True, True, True, False])
    item = BasinData(dates, torch.zeros((4, 3)), observed, mask, ~mask, ~mask)
    prediction, report = fit_benchmark("climatology_target_target", item, mask, config(), 0)
    np.testing.assert_allclose(prediction, [3., 3., 9., 5.])
    assert report["parameter_count"] == 2


def test_benchmarks_run_without_sources_pykan_or_neural_weather_windows_and_export():
    cfg = config(warmup_days=1, sequence_length=365, device="cuda")
    cfg.validate()
    assert not cfg.needs_neural() and not cfg.needs_teacher() and cfg.needs_target_labels()
    result = run_case_study(cfg, series_by_basin=synthetic_series())
    assert len(result["metrics"]) == 6
    assert {r["method"] for r in result["metrics"]} == set(LOCAL_BENCHMARK_MODELS)
    assert result["equations"] == []
    assert result["hardware"]["kan_fitting"] == "not_used"
    assert result["hardware"]["requested"] == "cuda"
    assert result["hardware"]["resolved"] == "cpu"
    assert result["hardware"]["benchmark_calibration"] == "cpu"
    for fitted in result["model_fits"]:
        assert fitted["training_labels"] == {"target": fitted["target_budget_plan"]["target"]}
        assert fitted["compute_device"] == "cpu"
    assert all(r["calibration_first"] == "2001-01-09" and r["local_parameters"] for r in result["metrics"])
    json.dumps(result, allow_nan=False)


def test_monthly_targets_fit_independently_and_keep_masked_observations_only():
    cfg = config(observation_policy="monthly_week")
    first = run_case_study(cfg, series_by_basin=synthetic_series())
    series = synthetic_series(); series["other"] = replace(series["target"], basin_id="other",
                                                          discharge=series["target"].discharge * 100.)
    second = run_case_study(replace(cfg, target_basins=("target", "other")), series_by_basin=series)
    assert first["metrics"] == [r for r in second["metrics"] if r["basin_id"] == "target"]
    for fit in first["model_fits"]:
        assert fit["training_labels"] == {"target": 6}
        assert fit["training_first"] == {"target": "2001-01-09"}
        assert fit["training_last"] == {"target": "2001-01-14"}


@pytest.mark.parametrize("method", LOCAL_BENCHMARK_MODELS)
def test_benchmark_cancellation(method):
    class Cancel:
        def is_cancelled(self):
            return True
    cfg = config(); item = prepare_data(cfg, series_by_basin=synthetic_series())["target"]
    with pytest.raises(StudyCancelled):
        fit_benchmark(method, item, item.train, cfg, 0, token=Cancel())


@pytest.mark.parametrize("setting", ["benchmark_iterations", "benchmark_population"])
def test_invalid_calibration_settings_are_rejected(setting):
    with pytest.raises(ValueError, match="positive integers"):
        replace(config(), **{setting: 0}).validate()


def transfer_config(**kwargs):
    from complexity_ensemble.kan_benchmarks import TRANSFER_BENCHMARK_MODELS
    values = dict(selected_models=TRANSFER_BENCHMARK_MODELS, benchmark_iterations=2, benchmark_population=2)
    values.update(kwargs)
    return replace(small_config(), **values)


def test_transfer_models_require_source_validation_and_only_tuned_models_require_target_training():
    cfg = transfer_config()
    assert cfg.needs_sources() and cfg.needs_source_validation() and cfg.needs_target_labels()
    assert not cfg.needs_teacher() and not cfg.needs_neural()
    for role in ('source_basins', 'validation_basins'):
        with pytest.raises(ValueError, match='required cohorts'):
            replace(cfg, **{role: ()}).validate()
    frozen = replace(cfg, selected_models=('hbv_source_target', 'gr4j_cemaneige_source_target'))
    assert not frozen.needs_target_labels()
    series = synthetic_series()
    target = series['target']; q = target.discharge.clone()
    for i, d in enumerate(target.dates):
        if d <= date.fromisoformat(cfg.train_end):
            q[i] = float('nan')
    series['target'] = replace(target, discharge=q)
    result = run_case_study(frozen, series_by_basin=series)
    assert all(r['local_trainable_parameters'] == 0 and r['calibration_first'] is None for r in result['metrics'])
    assert all(f['training_labels'] == {'target': 0} and f['target_budget_plan'] == {} for f in result['model_fits'])


def test_source_calibration_is_shared_by_frozen_tuned_variants_and_budget_scenarios():
    from unittest.mock import patch
    from complexity_ensemble.kan_benchmarks import fit_source_transfer
    cfg = transfer_config()
    with patch('complexity_ensemble.kan_benchmarks.fit_source_transfer', wraps=fit_source_transfer) as fit:
        result = run_case_study(cfg, series_by_basin=synthetic_series())
    assert fit.call_count == 2  # one source/validation fit per architecture, not per method or budget
    assert len(result['metrics']) == 8
    assert result['audit']['source_training_basins'] == ['source']
    assert result['audit']['source_validation_basins'] == ['validation']
    assert result['audit']['teacher_training_basins'] == []
    for transfer in result['audit']['benchmark_transfers'].values():
        assert transfer['donors'][0]['training_labels'] == 22
        assert transfer['donors'][0]['training_scope'] == 'source'
        assert set(transfer['strategy_validation_nmse']) == {'source_median', 'nearest_weather_donor'}
        assert set(transfer['adaptation_validation_nmse']) == {'0.05', '0.15', '0.3'}
        assert len(transfer['adaptation_selection_training_dates']['validation']) == 3
    for fitted in result['model_fits']:
        assert fitted['source_training_basins'] == ['source']
        assert fitted['source_validation_basins'] == ['validation']
        assert fitted['donor_basins'] == ['source']
        if fitted['method'].endswith('_tuned'):
            assert fitted['training_scope'] == 'source_then_target'
            assert fitted['parameter_count'] == 3
            assert fitted['training_labels'] == {'target': fitted['target_budget_plan']['target']}
        else:
            assert fitted['training_scope'] == 'source'
            assert fitted['parameters'] == fitted['initial_parameters']
            assert fitted['parameter_count'] == 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('model', ['hbv', 'gr4j_cemaneige'])
def test_target_adaptation_preserves_frozen_source_parameters_and_bounded_updates(model):
    from complexity_ensemble.kan_benchmarks import normalized_parameters, parameter_specs, ADAPTABLE_PARAMETERS
    cfg = transfer_config(selected_models=(model + '_source_target', model + '_source_tuned'), observation_budgets=(6,))
    result = run_case_study(cfg, series_by_basin=synthetic_series())
    frozen, tuned = result['model_fits']
    assert tuned['initial_parameters'] == frozen['parameters']
    assert set(tuned['adapted_parameters']) == set(ADAPTABLE_PARAMETERS[model])
    for name in tuned['frozen_parameters']:
        assert tuned['parameters'][name] == frozen['parameters'][name]
    specs = parameter_specs(model + '_target_target')
    initial = normalized_parameters(frozen['parameters'], specs)
    adapted = normalized_parameters(tuned['parameters'], specs)
    assert (abs(initial - adapted) <= tuned['normalized_adaptation_radius'] + 1e-12).all()
    assert result['metrics'][1]['local_trainable_parameters'] == 3
    assert result['metrics'][1]['calibration_last'] == '2001-01-14'


@pytest.mark.parametrize('policy', ['first_n', 'monthly_week'])
def test_transfer_selection_ignores_all_target_labels_and_target_fit_ignores_withheld_labels(policy):
    cfg = transfer_config(observation_policy=policy, observation_budgets=(3,))
    series = synthetic_series()
    original = run_case_study(cfg, series_by_basin=series)
    prepared = prepare_data(cfg, series_by_basin=series)['target']
    allowed = prepared.train.clone()
    if policy == 'first_n':
        allowed[:] = False; allowed[prepared.train.nonzero().flatten()[:3]] = True
    # Change unpermitted training labels and every validation/test label.
    q = series['target'].discharge.clone()
    allowed_dates = {d for d, keep in zip(prepared.dates, allowed.tolist()) if keep}
    for i, d in enumerate(series['target'].dates):
        if d not in allowed_dates:
            q[i] = 100000.
    series['target'] = replace(series['target'], discharge=q)
    changed = run_case_study(cfg, series_by_basin=series)
    assert original['audit']['benchmark_transfers'] == changed['audit']['benchmark_transfers']
    assert original['model_fits'] == changed['model_fits']
    assert [r['predicted_mm_day'] for r in original['predictions']] == [r['predicted_mm_day'] for r in changed['predictions']]
    # Even changing permitted target labels cannot alter source fitting or source-validation selection.
    series['target'] = replace(series['target'], discharge=q * 2.)
    changed = run_case_study(cfg, series_by_basin=series)
    assert original['audit']['benchmark_transfers'] == changed['audit']['benchmark_transfers']
    frozen_ids = {m for m in cfg.selected_models if m.endswith('_target')}
    assert [r['predicted_mm_day'] for r in original['predictions'] if r['method'] in frozen_ids] == [
        r['predicted_mm_day'] for r in changed['predictions'] if r['method'] in frozen_ids]


def test_transfer_tuning_is_independent_between_targets():
    cfg = transfer_config(observation_policy='monthly_week')
    series = synthetic_series()
    original = run_case_study(cfg, series_by_basin=series)
    series['other'] = replace(series['target'], basin_id='other', discharge=series['target'].discharge * 50.)
    expanded = run_case_study(replace(cfg, target_basins=('target', 'other')), series_by_basin=series)
    assert original['metrics'] == [r for r in expanded['metrics'] if r['basin_id'] == 'target']
    assert original['audit']['benchmark_transfers'] == expanded['audit']['benchmark_transfers']


def test_transfer_selection_only_uses_source_training_and_source_validation_period_labels():
    from complexity_ensemble.kan_benchmarks import fit_source_transfer
    cfg = transfer_config(observation_policy='monthly_week')
    data = prepare_data(cfg, series_by_basin=synthetic_series())
    original = fit_source_transfer('hbv', data, cfg, 0, tune=True)
    source, val = data['source'], data['validation']
    source_q = source.observed.clone(); source_q[~source.train] = float('nan')
    val_mask = val.validation.clone()
    from complexity_ensemble.kan_benchmarks import _selection_mask
    val_mask |= _selection_mask(val, cfg)
    val_q = val.observed.clone(); val_q[~val_mask] = float('nan')
    poisoned = {**data, 'source': replace(source, observed=source_q), 'validation': replace(val, observed=val_q)}
    repeated = fit_source_transfer('hbv', poisoned, cfg, 0, tune=True)
    assert repeated == original
    poisoned['source'] = replace(source, observed=source.observed * 5.)
    changed = fit_source_transfer('hbv', poisoned, cfg, 0, tune=True)
    assert changed['donors'][0]['training_nmse'] != original['donors'][0]['training_nmse']
    poisoned = {**data, 'validation': replace(val, observed=val.observed * 5.)}
    changed = fit_source_transfer('hbv', poisoned, cfg, 0, tune=True)
    assert changed['donors'] == original['donors']
    assert changed['strategy_validation_nmse'] != original['strategy_validation_nmse']


def test_transfer_preflight_rejects_missing_pseudo_target_training_labels():
    cfg = transfer_config()
    series = synthetic_series(); val = series['validation']; q = val.discharge.clone()
    for i, d in enumerate(val.dates):
        if d <= date.fromisoformat(cfg.train_end):
            q[i] = float('nan')
    series['validation'] = replace(val, discharge=q)
    with pytest.raises(ValueError, match='source-validation basin'):
        prepare_data(cfg, series_by_basin=series)


def test_transfer_coverage_reports_source_validation_selection_and_optional_target_calibration():
    from complexity_ensemble.kan_coverage import planned_usage
    from complexity_ensemble.kan_benchmarks import TRANSFER_BENCHMARK_MODELS
    row = dict(observation_policy='monthly_week', training_observations=365,
               masked_training_observations=84, validation_observations=365, test_observations=365)
    assert planned_usage(row, 'source', [3], 3, TRANSFER_BENCHMARK_MODELS)['train_used'] == 365
    usage = planned_usage(row, 'validation', [3], 3, TRANSFER_BENCHMARK_MODELS)
    assert usage['train_used'] == 84 and usage['validation_used'] == 365
    assert planned_usage(row, 'target', [3], 3, TRANSFER_BENCHMARK_MODELS)['train_used'] == 84
    frozen = ('hbv_source_target', 'gr4j_cemaneige_source_target')
    assert planned_usage(row, 'target', [3], 3, frozen)['train_used'] == 0
    usage = planned_usage(row, 'validation', [3], 3, frozen)
    assert usage['train_used'] == 0 and usage['validation_used'] == 365
    row['masked_training_observations'] = 0
    assert 'permitted training observations' in planned_usage(row, 'validation', [3], 3, TRANSFER_BENCHMARK_MODELS)['readiness']


def test_nearest_weather_donor_uses_training_weather_and_median_transfer_uses_all_sources():
    from complexity_ensemble.kan_benchmarks import transferred_parameters, _weather_descriptor
    cfg = transfer_config()
    data = prepare_data(cfg, series_by_basin=synthetic_series()); item = data['target']
    other = replace(item, forcing=item.forcing * torch.tensor([4., 1., 1.]))
    first = dict(zip((s[0] for s in HBV_PARAMETERS), (s[3] for s in HBV_PARAMETERS)))
    second = dict(first, FC=1000.)
    fitted = {'model': 'hbv', 'strategy': 'nearest_weather_donor', 'donors': [
        {'basin_id': 'a', 'parameters': first, 'weather_descriptor': _weather_descriptor(item, cfg).tolist()},
        {'basin_id': 'b', 'parameters': second, 'weather_descriptor': _weather_descriptor(other, cfg).tolist()}]}
    params, donors = transferred_parameters(fitted, item, cfg)
    assert params == first and donors == ['a']
    params, donors = transferred_parameters(fitted, other, cfg)
    assert params == second and donors == ['b']
    changed = other.forcing.clone(); changed[other.test] *= 100.
    assert transferred_parameters(fitted, replace(other, forcing=changed), cfg) == (params, donors)
    fitted['strategy'] = 'source_median'
    params, donors = transferred_parameters(fitted, other, cfg)
    assert set(donors) == {'a', 'b'}
    assert params['FC'] == pytest.approx(500.)  # median in log-scaled coefficient space
