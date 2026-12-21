"""Measure expert-skipping inference on the saved Mamba–RBF checkpoints."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from complexity_ensemble.devices import DEVICE_CHOICES, resolve_device
from complexity_ensemble.inference_noise import noisy_test_data, prediction_metrics
from complexity_ensemble.regional import _predict_fixed_basins, _rolling_test_predictions, prepare_regional_data

from .train_ssm_router_stabilization import (
    ARCHITECTURES, archived_config, default_noise_features, forecast_key, load_or_train,
    noise_geometry, policy_predictor, training_contract, training_data_digest,
)


def sparse_predictor(model, *, squared_bias_by_lead=None):
    """Choose a route per row, then dispatch each expert only its own rows."""
    def predict(inputs, static, feedback_count):
        flat = inputs.flatten(start_dim=1)
        if squared_bias_by_lead is None:
            use_mamba = model.router.complex_weight(flat, hard=True).bool()
        else:
            gradient = model.router.morse_gradient(flat)
            margin = gradient.square().sum(dim=1) - squared_bias_by_lead[feedback_count] - model.router.threshold.square()
            use_mamba = margin >= 0
        return _predict_fixed_basins(model, inputs, static, use_mamba)

    return predict


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def summarize(rows, elapsed, *, sparse):
    grouped = {}
    for row in rows:
        grouped.setdefault(row.basin_id, []).append(row)
    basin_kge = {basin: prediction_metrics(result)["kge"] for basin, result in grouped.items()}
    count = len(rows)
    selected = sum(row.complex_weight == 1 for row in rows)
    wall = float(np.median(elapsed))
    return {
        "seconds_by_repeat": elapsed, "median_seconds": wall, "forecasts_per_second": count / wall,
        "forecast_count": count, "basin_count": len(basin_kge),
        "mamba_route_fraction": selected / count, "mamba_rows_evaluated": selected if sparse else count,
        "rbf_rows_evaluated": count - selected if sparse else count,
        "pooled_kge": prediction_metrics(rows)["kge"],
        "mean_basin_kge": float(np.mean(list(basin_kge.values()))),
        "median_basin_kge": float(np.median(list(basin_kge.values()))), "basin_kge": basin_kge,
    }


def agreement(dense, sparse):
    if not dense or [forecast_key(row) for row in dense] != [forecast_key(row) for row in sparse]:
        raise RuntimeError("Dense and sparse rollouts did not score the same forecast rows")
    a, b = [np.asarray([row.predicted_mm_day for row in rows]) for rows in (dense, sparse)]
    close = np.isclose(a, b, rtol=2e-5, atol=2e-6)
    return {
        "route_mismatches": sum(x.complex_weight != y.complex_weight for x, y in zip(dense, sparse)),
        "forecast_rows_outside_tolerance": int((~close).sum()),
        "max_abs_discharge_difference_mm_day": float(np.max(np.abs(a - b))),
    }


@torch.inference_mode()
def benchmark(model, noisy, config, device, seed, level, repeats):
    features = default_noise_features(noisy.feature_names)
    geometry = noise_geometry(model, noisy.feature_names, noisy.test.inputs.size(1),
                              config.forecast.horizon_days, features, device, noisy.test.inputs.dtype)
    scale = float(noisy.discharge_scale)
    bias = [level**2 * entry[1] for entry in geometry]
    predictors = {
        "dense_hard": policy_predictor(model, "hard", geometry, level, 0., 1., scale),
        "sparse_hard": sparse_predictor(model),
        "dense_debiased": policy_predictor(model, "debiased_hard", geometry, level, 0., 1., scale),
        "sparse_debiased": sparse_predictor(model, squared_bias_by_lead=bias),
    }
    # Warm each dispatch on the same small input batch outside the timed rollout.
    size = min(config.hyperparameters.batch_size, len(noisy.test.targets))
    batch = torch.linspace(0, len(noisy.test.targets) - 1, size).long()
    inputs, static = noisy.test.inputs[batch].to(device), noisy.test.static_inputs[batch].to(device)
    for predictor in predictors.values():
        predictor(inputs, static, 0)
    synchronize(device)

    timings = {name: [] for name in predictors}
    forecasts = {}
    labels = list(predictors)
    execution_order = []
    for replicate in range(repeats):
        offset = replicate % len(labels)
        order = labels[offset:] + labels[:offset]
        execution_order.append(order)
        for name in order:
            synchronize(device)
            began = time.perf_counter()
            rows = _rolling_test_predictions(
                model, noisy, config, seed, device, stacking_weight=None, ood_detector=None,
                compute_physics=False, batch_predictor=predictors[name],
            )
            synchronize(device)
            elapsed = time.perf_counter() - began
            if len(rows) != len(noisy.test.targets):
                raise RuntimeError(f"{name} produced an incomplete rollout")
            timings[name].append(elapsed)
            if name in forecasts:
                same = agreement(forecasts[name], rows)
                if same["route_mismatches"] or same["forecast_rows_outside_tolerance"]:
                    raise RuntimeError(f"Repeated {name} rollout changed predictions: {same}")
            else:
                forecasts[name] = rows
            print(f"{config.model.complex_expert} {name} repeat {replicate + 1}/{repeats}: {elapsed:.2f}s", flush=True)

    results = {name: summarize(rows, timings[name], sparse=name.startswith("sparse_"))
               for name, rows in forecasts.items()}
    for result in results.values():
        result["speedup_vs_dense_hard"] = results["dense_hard"]["median_seconds"] / result["median_seconds"]
        result["delta_median_basin_kge_vs_sparse_hard"] = (
            result["median_basin_kge"] - results["sparse_hard"]["median_basin_kge"])

    hard = results["sparse_hard"]
    debiased = results["sparse_debiased"]
    return {
        "methods": results, "execution_order": execution_order,
        "agreement_with_dense": {policy: agreement(forecasts[f"dense_{policy}"], forecasts[f"sparse_{policy}"])
                                 for policy in ("hard", "debiased")},
        "bias_correction_comparison": {
            "seconds_saved_vs_sparse_hard": hard["median_seconds"] - debiased["median_seconds"],
            "speedup_vs_sparse_hard": hard["median_seconds"] / debiased["median_seconds"],
            "mamba_rows_saved_vs_sparse_hard": hard["mamba_rows_evaluated"] - debiased["mamba_rows_evaluated"],
            "delta_median_basin_kge_vs_sparse_hard": debiased["delta_median_basin_kge_vs_sparse_hard"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ARCHITECTURES, help="Omit to benchmark all three pairs sequentially")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, required=True, help="Output root of the stabilization experiment")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3, help="Timed complete rolling replays per method")
    parser.add_argument("--batch-size", type=int, help="Forecast blocks per batch. Defaults to the archived batch size")
    parser.add_argument("--noise-level", type=float, default=.5, help="Gaussian input noise in training-standardized units")
    parser.add_argument("--noise-seed", type=int, default=0)
    args = parser.parse_args()
    if (min(args.threads, args.repeats) < 1 or (args.batch_size is not None and args.batch_size < 1)
            or not math.isfinite(args.noise_level) or args.noise_level < 0
            or not 0 <= args.noise_seed < 2**64 - 300007):
        parser.error("Use positive threads, repeats and batch size, finite nonnegative noise and a valid seed")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


def run(args):
    arches = (args.model,) if args.model else ARCHITECTURES
    seed = 0
    checkpoints = {arch: args.checkpoints_dir / arch / f"trained_seed_{seed}.pt" for arch in arches}
    for checkpoint in checkpoints.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    base = archived_config(args.data_root)
    _, data, _, _ = prepare_regional_data(base)
    if data.skipped_basins:
        raise ValueError(f"The archived cohort is incomplete: {data.skipped_basins}")
    digest = training_data_digest(data)
    noisy = noisy_test_data(data, args.noise_level, args.noise_seed)
    batch_size = args.batch_size or base.hyperparameters.batch_size
    study = {
        "device": str(device), "torch_version": str(torch.__version__), "threads": args.threads, "repeats": args.repeats,
        "inference_batch_size": batch_size, "noise_type": "gaussian", "noise_level": args.noise_level,
        "rolling_observations": "issue_day_persistence",
        "noise_seed": args.noise_seed, "test_dates": asdict(base.dates.test), "forecast": asdict(base.forecast),
        "timing_scope": "complete rolling forecasts including dispatch, device transfer and result assembly; "
                        "dataset preparation, checkpoint loading, warmup and KGE scoring excluded",
    }
    hashes = {arch: hashlib.sha256(path.read_bytes()).hexdigest() for arch, path in checkpoints.items()}
    slug = hashlib.sha256(json.dumps({**study, "checkpoints": hashes}, sort_keys=True).encode()).hexdigest()[:12]
    output = args.output_dir / slug
    output.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    for arch in arches:
        config = replace(base, model=replace(base.model, complex_expert=arch))
        checkpoint = checkpoints[arch]
        model, _ = load_or_train(config, data, device, seed, training_contract(config, seed, digest), checkpoint,
                                 eval_only=True)
        evaluation = replace(config, hyperparameters=replace(config.hyperparameters, batch_size=batch_size))
        report = benchmark(model, noisy, evaluation, device, seed, args.noise_level, args.repeats)
        report.update(study, model=arch, training_seed=seed, checkpoint=str(checkpoint.resolve()),
                      checkpoint_sha256=hashes[arch])
        path = output / f"{arch}.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Report {path}", flush=True)
        csv_rows.extend({"model": arch, "method": method, **{key: val for key, val in row.items()
                         if key not in ("basin_kge", "seconds_by_repeat")}}
                        for method, row in report["methods"].items())
    summary = output / "summary.csv"
    with summary.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Summary {summary}", flush=True)


if __name__ == "__main__":
    main()
