"""Train three compact SSMs for the independent CAMELS-CH collision replay."""

import argparse
from dataclasses import asdict, replace
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import torch

from complexity_ensemble.mamba_benchmark import expert_parameters, matched_model
from complexity_ensemble.regional import (
    BasinScopeConfig,
    CAMELSCHCatalog,
    DateRange,
    DateSplitConfig,
    ForecastConfig,
    HyperparameterConfig,
    ModelArchitectureConfig,
    RegionalExperimentConfig,
    TrainingStrategyConfig,
    prepare_regional_data,
    run_regional_experiment,
)
from complexity_ensemble.result_registry import save_run
from complexity_ensemble.serialization import json_safe


ARCHITECTURES = ("mamba", "mamba2", "mamba3")
STATIC_FEATURES = ("area", "elev_mean", "elev_min", "elev_max", "slope_mean")
LOOKBACK = 21
MIN_COVERAGE = 0.90


def available_targets(series):
    days = np.array(series.dates, dtype="datetime64[D]")
    continuous = days[LOOKBACK:] - days[:-LOOKBACK] == np.timedelta64(LOOKBACK, "D")
    return days[LOOKBACK:][continuous]


def date_coverage(targets, period):
    start = np.datetime64(period.start, "D")
    end = np.datetime64(period.end, "D")
    return np.count_nonzero((start <= targets) & (targets <= end)) / int((end - start).astype(int) + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--discovery-config", type=Path, required=True,
                        help="Saved regional config whose basins are excluded")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--basins", type=int, default=18)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if min(args.basins, args.epochs, args.threads) < 1:
        parser.error("basin count, epochs and threads must be positive")
    torch.set_num_threads(args.threads)

    discovery = json.loads(args.discovery_config.read_text())
    excluded = set(discovery["basins"]["target_basins"]) | set(discovery["effective_training_basins"])
    source = CAMELSCHCatalog(args.data_root)
    candidates = sorted(
        (record for record in source.records if record.eligible and record.basin_id not in excluded
         and (record.static_attributes.get("area") or 0) > 0),
        key=lambda record: (record.static_attributes["area"], record.basin_id),
    )
    if len(candidates) < args.basins:
        parser.error("Too few eligible basins outside the discovery cohort")
    dates = DateSplitConfig(DateRange("2012-01-01", "2016-08-06"),
                           DateRange("2016-08-07", "2018-10-18"),
                           DateRange("2018-10-19", "2020-12-31"))
    phases = (dates.train, dates.validation, dates.test, DateRange("2020-01-01", "2020-12-31"))
    load_start = dates.train.resolved().start - timedelta(days=LOOKBACK)
    load_end = dates.test.resolved().end
    records, selected_series, coverage = [], {}, {}
    # Probe near the midpoint of each equal-count area stratum. Eligibility
    # uses record availability only. Forecasts and discharge values do not rank basins.
    for stratum in np.array_split(np.arange(len(candidates)), args.basins):
        middle = (stratum[0] + stratum[-1]) / 2
        for index in sorted(stratum, key=lambda i: (abs(i - middle), i)):
            record = candidates[index]
            try:
                daily = source.load_series(record.basin_id, load_start, load_end)
            except (OSError, ValueError):
                continue
            targets = available_targets(daily)
            phase_coverage = [date_coverage(targets, period) for period in phases]
            if min(phase_coverage) >= MIN_COVERAGE:
                records.append(record)
                selected_series[record.basin_id] = daily
                coverage[record.basin_id] = phase_coverage
                break
        else:
            raise RuntimeError(f"No basin with sufficient dated inputs in area stratum {stratum[0]}–{stratum[-1]}")
    catalog = CAMELSCHCatalog(args.data_root, [
        replace(record, static_attributes={key: record.static_attributes.get(key) for key in STATIC_FEATURES})
        for record in records
    ])
    basins = tuple(record.basin_id for record in records)
    base = RegionalExperimentConfig(
        data_root=args.data_root.resolve(),
        basins=BasinScopeConfig(basins, "targets_only", basins),
        dates=dates,
        model=ModelArchitectureConfig(complex_expert="mamba", mamba_hidden_size=8,
                                      mamba_feed_forward_size=32, mamba_state_size=8, mamba_head_dim=4),
        strategy=TrainingStrategyConfig(approach="no_routing", epochs=args.epochs),
        hyperparameters=HyperparameterConfig(sequence_length=LOOKBACK, batch_size=256, seeds=(1,),
                                             physics_weight=0, interface_weight=0, routing_weight=0),
        forecast=ForecastConfig("rolling", 3),
    )
    _, data, series, _ = prepare_regional_data(base, catalog=catalog, series_by_basin=selected_series)
    if set(data.training_basins) != set(basins) or set(data.target_basins) != set(basins):
        raise RuntimeError(f"Incomplete fresh cohort: {data.skipped_basins}")
    features = data.train.inputs.shape[-1]
    static_dim = data.train.static_inputs.shape[-1]
    target = expert_parameters(base.model, features, static_dim)
    configs = {"mamba": base}
    for architecture in ARCHITECTURES[1:]:
        model = replace(base.model, complex_expert=architecture)
        configs[architecture] = replace(base, model=matched_model(model, features, static_dim, target))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.output_dir / "training_plan.json"
    plan = json_safe({
        "discovery_config": str(args.discovery_config.resolve()),
        "excluded_discovery_basins": sorted(excluded),
        "cohort": [{"basin_id": record.basin_id, "area": record.static_attributes["area"],
                    "coverage_train_validation_replay_2020": coverage[record.basin_id]}
                   for record in records],
        "minimum_date_coverage": MIN_COVERAGE,
        "static_features": STATIC_FEATURES,
        "torch_threads": args.threads,
        "models": {name: {"config": asdict(config), "expert_parameters": expert_parameters(
            config.model, features, static_dim)} for name, config in configs.items()},
    })
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        parser.error("Existing output directory contains a different cohort or training plan")
    plan_path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")

    for name, config in configs.items():
        registry = args.output_dir / name
        saved_predictions = sorted(registry.glob("*/predictions.csv"))
        if len(saved_predictions) > 1:
            raise RuntimeError(f"Multiple completed runs in {registry}")
        if saved_predictions:
            print(f"{name}: reusing {saved_predictions[0]}", flush=True)
            continue
        print(f"{name}: training on {len(basins)} basins with {plan['models'][name]['expert_parameters']} parameters",
              flush=True)

        def progress(_fraction, message):
            if "epoch" in message or "complete" in message or "/" not in message:
                print(f"{name}: {message}", flush=True)

        result = run_regional_experiment(config, progress, catalog=catalog, series_by_basin=series)
        if result.failures or result.cancelled or not result.predictions:
            raise RuntimeError(f"{name}: {result.failures or 'no complete predictions'}")
        actual_basins = {row.basin_id for row in result.predictions}
        if actual_basins != set(basins):
            raise RuntimeError(f"{name}: incomplete forecast cohort: {set(basins) - actual_basins}")
        saved = save_run(result, registry)
        print(f"{name}: saved {saved.path / 'predictions.csv'} after {result.runtime_seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
