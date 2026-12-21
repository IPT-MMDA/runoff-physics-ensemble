"""Run inference from a saved CAMELS-CH Mamba checkpoint on unseen basins."""

from __future__ import annotations

import argparse
from dataclasses import fields, replace
from datetime import date, timedelta
import json
from math import log1p, sqrt
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter

import torch

from complexity_ensemble.configuration import config_from_mapping
from complexity_ensemble.devices import DEVICE_CHOICES, resolve_device
from complexity_ensemble.inference_noise import (
    MULTIPLICATIVE_FEATURE, NOISE_DEFAULT_RHO, default_noise_features,
    multiplicative_reference_rms, noise_evaluation, perturb,
)
from complexity_ensemble.mamba_checkpoints import MAMBA_ARCHITECTURES, standalone_mamba_contract, training_data_digest
from complexity_ensemble.regional import (
    BasinScopeConfig,
    CAMELSCHCatalog,
    DateRange,
    ExperimentResult,
    _build_regional_model,
    _resolved,
    _test_predictions,
    effective_training_basins,
    prepare_regional_data,
)
from complexity_ensemble.result_registry import save_run
from complexity_ensemble.serialization import json_safe


NOISE_DISTRIBUTIONS = {
    "clean": "none",
    "gaussian": "additive_gaussian",
    "ar1": "additive_gaussian_ar1",
    "rainfall-lognormal": "multiplicative_lognormal",
    "discharge-lognormal": "multiplicative_lognormal",
}


def select_holdout(config, catalog, excluded, count, selection_seed):
    lookback = timedelta(days=config.hyperparameters.sequence_length)
    validation = config.dates.validation.resolved()
    test = config.dates.test.resolved()
    required_days = {
        period.start + offset * timedelta(days=1)
        for period in (validation, test)
        for offset in range(-lookback.days, (period.end - period.start).days + 1)
    }
    complete = {}
    for basin in sorted(set(catalog.eligible_ids) - excluded):
        try:
            series = catalog.load_series(basin, validation.start - lookback, test.end)
        except (OSError, ValueError):
            continue
        if required_days.issubset(series.dates):
            complete[basin] = series
    if len(complete) < count:
        raise ValueError(f"Only {len(complete)} unseen basins have complete validation, test, and lookback data")
    selected = sorted(random.Random(selection_seed).sample(list(complete), count))
    return {basin: complete[basin] for basin in selected}, len(complete)


def load_checkpoint(config, data, device, seed, path):
    contract = standalone_mamba_contract(config, seed, training_data_digest(data))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("contract") != contract or "state_dict" not in saved:
        raise ValueError(f"Checkpoint must contain weights and a matching standalone Mamba training contract: {path}")
    model = _build_regional_model(config, data, device)
    model.complex_expert.load_state_dict(saved["state_dict"], strict=True)
    print(f"Checkpoint {path}", flush=True)
    return model.eval(), contract["training_data_sha256"]


@torch.inference_mode()
def evaluate(model, data, config, seed, device, batch_size):
    split = data.test
    rows = []
    for start in range(0, len(split.targets), batch_size):
        indices = slice(start, start + batch_size)
        batch = replace(split, **{
            field.name: getattr(split, field.name)[indices]
            for field in fields(split) if getattr(split, field.name) is not None
        })
        rows.extend(_test_predictions(
            model, replace(data, test=batch), config, seed, device,
            None, None, [], compute_physics=False,
        ))
    return rows


def evaluate_noise_type(noise_type, noise_levels, data, seed, predict, clean_predictions):
    rho = NOISE_DEFAULT_RHO.get(noise_type, 0.)
    feature = MULTIPLICATIVE_FEATURE.get(noise_type)
    features = default_noise_features(data.feature_names) if noise_type != "clean" else ()
    if feature is not None:
        features = (feature,)
    reference_rms = multiplicative_reference_rms(data, feature) if feature else None
    columns = {name: data.feature_names.index(name) for name in features}
    predictions = {0.: clean_predictions}
    details = {0.: {"multiplicative_error_cv": 0. if feature else None,
                    "realized_standardized_rms_by_feature": dict.fromkeys(features, 0.)}}
    for level in noise_levels[1:]:
        print(f"Evaluating {noise_type} at level {level:g}", flush=True)
        cv = level / reference_rms if reference_rms is not None else None
        noisy = perturb(data, level, seed, features, rho=rho,
                        log_sd=sqrt(log1p(cv**2)) if cv is not None else None)
        details[level] = {
            "multiplicative_error_cv": cv,
            "realized_standardized_rms_by_feature": {
                name: float((noisy.test.inputs[..., column] - data.test.inputs[..., column]).square().mean().sqrt())
                for name, column in columns.items()
            },
        }
        predictions[level] = predict(noisy)
    report = noise_evaluation(predictions, reference_level=0.)
    report.update(
        noise_type=noise_type, distribution=NOISE_DISTRIBUTIONS[noise_type],
        lag_one_correlation=rho, affected_features=features, noise_seed=seed,
        multiplicative_training_reference_rms_standardized=reference_rms,
    )
    for level in report["levels"]:
        level.update(details[level["noise_level"]])
    return predictions, report


def run(args):
    started = perf_counter()
    saved_config = json.loads(args.config.read_text())
    base = config_from_mapping(saved_config, data_root=args.data_root)
    original_test = base.dates.test.resolved()
    if args.test_start is not None:
        if args.test_start <= original_test.end:
            raise ValueError("A new test period must start after the original test period ends")
        base = replace(base, dates=replace(base.dates, test=DateRange(args.test_start, args.test_end)))
    hp = base.hyperparameters
    noise_levels = tuple(sorted({0., *(args.noise_levels if args.noise_levels is not None
                                      else hp.inference_noise_levels)}))
    noise_types = tuple(dict.fromkeys(args.noise_types)) if len(noise_levels) > 1 else ("clean",)
    base = replace(base, hyperparameters=replace(
        hp, device=args.device or hp.device, inference_noise_levels=noise_levels,
    ))
    base.validate()
    if (base.model.complex_expert not in MAMBA_ARCHITECTURES or base.strategy.approach != "no_routing"
            or base.forecast.mode != "one_day" or base.benchmark.mode != "none"
            or base.extremes.mode != "none" or len(hp.seeds) != 1
            or base.physics.name != "linear_reservoir" or hp.physics_weight != 0.):
        raise ValueError("Use a single-seed, one-day, standalone Mamba config with physics loss disabled")

    seed = hp.seeds[0]
    checkpoint = args.checkpoint or args.config.with_name(f"checkpoint_seed_{seed}.pt")
    if args.checkpoint is None and not checkpoint.is_file():
        legacy_checkpoint = args.output_dir / "checkpoints" / f"{base.model.complex_expert}-seed-{seed}.pt"
        if legacy_checkpoint.is_file():
            checkpoint = legacy_checkpoint
    if not args.plan_only and not checkpoint.is_file():
        raise FileNotFoundError(
            f"Inference requires a saved checkpoint. No checkpoint found at {checkpoint}. "
            "Pass a compatible .pt file with --checkpoint."
        )
    catalog = CAMELSCHCatalog(base.data_root)
    training = tuple(saved_config.get("effective_training_basins") or
                     effective_training_basins(base.basins, catalog.eligible_ids))
    excluded = set(training) | set(base.basins.target_basins)
    selected, candidate_count = select_holdout(
        base, catalog, excluded, args.basins, args.selection_seed,
    )
    holdout = replace(base, basins=BasinScopeConfig(
        tuple(selected), "exclude_targets", (*training, *selected),
    ))
    _, data, _, _ = prepare_regional_data(
        holdout, catalog=catalog, series_by_basin=selected, audit_only=args.plan_only,
    )
    test = holdout.dates.test.resolved()
    expected_rows = args.basins * ((test.end - test.start).days + 1)
    if (data.skipped_basins or data.training_basins != training
            or data.target_basins != tuple(selected) or len(data.test.targets) != expected_rows):
        raise ValueError(f"Incomplete or changed basin cohort: {data.skipped_basins}")
    plan = {
        "model": holdout.model.complex_expert,
        "training_basins": data.training_basins,
        "holdout_basins": data.target_basins,
        "complete_candidate_count": candidate_count,
        "selection_seed": args.selection_seed,
        "test_start": test.start.isoformat(),
        "test_end": test.end.isoformat(),
        "original_test_end": original_test.end.isoformat(),
        "out_of_time": test.start > original_test.end,
        "forecast_rows_per_condition": expected_rows,
        "noise_levels": noise_levels,
        "noise_types": noise_types,
        "forecast_conditions": 1 + len(noise_types) * (len(noise_levels) - 1),
    }
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return

    device = resolve_device(holdout.hyperparameters.device)
    print(f"{len(training)} training basins, {len(selected)} held-out basins, {expected_rows:,} forecasts per condition",
          flush=True)
    model, digest = load_checkpoint(holdout, data, device, seed, checkpoint)
    parameter_count = sum(parameter.numel() for parameter in model.complex_expert.parameters())

    def predict(evaluation_data):
        return evaluate(model, evaluation_data, holdout, seed, device, args.inference_batch_size)

    print("Evaluating clean baseline", flush=True)
    clean_predictions = predict(data)
    runs = {}
    for noise_type in noise_types:
        predictions, report = evaluate_noise_type(noise_type, noise_levels, data, seed, predict, clean_predictions)
        clean = report["levels"][0]
        clean_median = median(scores["kge"] for scores in clean["per_basin"].values())
        summaries = []
        for level in report["levels"]:
            basin_scores = [scores["kge"] for scores in level["per_basin"].values()]
            basin_median = median(basin_scores)
            summaries.append({
                "inference_noise": level["noise_level"],
                "pooled_kge": level["aggregate"]["kge"],
                "mean_basin_kge": mean(basin_scores),
                "median_basin_kge": basin_median,
                "delta_pooled_kge_vs_clean": level["aggregate"]["kge"] - clean["aggregate"]["kge"],
                "delta_median_basin_kge_vs_clean": basin_median - clean_median,
            })
        resolved = _resolved(holdout, data)
        resolved["hyperparameters"]["device"] = str(device)
        resolved["basin_holdout"] = json_safe({
            **plan, "checkpoint": checkpoint.resolve(), "training_data_sha256": digest,
            "noise_type": noise_type, "kge_by_noise": summaries,
        })
        result = ExperimentResult(
            predictions=clean_predictions, aggregate_metrics=clean["aggregate"], per_basin_metrics=clean["per_basin"],
            routing_diagnostics={}, loss_traces={}, extreme_events=[], failures=[], resolved_config=resolved,
            parameter_count=parameter_count, runtime_seconds=perf_counter() - started,
            inference_noise_evaluation=report, inference_noise_predictions=predictions,
        )
        saved = save_run(result, args.output_dir / "runs")
        print(f"Saved {noise_type} results to {saved.path}", flush=True)
        runs[noise_type] = {"run": saved.path, "scores": summaries}
        del result, predictions
    print(json.dumps(json_safe({"runs": runs}), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Standalone Mamba config.json")
    parser.add_argument("--data-root", type=Path, help="Override the CAMELS-CH dataset path")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/hydrology/mamba_holdout"))
    parser.add_argument("--checkpoint", type=Path, help="Load an existing standalone Mamba checkpoint")
    parser.add_argument("--basins", type=int, default=100, help="Number of unseen basins to evaluate")
    parser.add_argument("--test-start", type=date.fromisoformat, help="New test start (YYYY-MM-DD), after the saved test period")
    parser.add_argument("--test-end", type=date.fromisoformat, help="New test end (YYYY-MM-DD)")
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--device", choices=DEVICE_CHOICES)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--inference-batch-size", type=int, default=256)
    parser.add_argument("--noise-levels", type=float, nargs="+",
                        help="Target noise RMS in training-standardized units. Always includes clean evaluation.")
    parser.add_argument("--noise-types", nargs="+", choices=tuple(NOISE_DEFAULT_RHO), default=tuple(NOISE_DEFAULT_RHO),
                        help="Noise types for nonzero levels. Defaults to all four.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", help="Check cohort and date coverage without a checkpoint")
    mode.add_argument("--eval-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.basins, args.threads, args.inference_batch_size) < 1:
        parser.error("Basin count, thread count and inference batch size must be positive")
    if (args.test_start is None) != (args.test_end is None):
        parser.error("--test-start and --test-end must be supplied together")
    torch.set_num_threads(args.threads)
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
