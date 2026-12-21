"""Replay three frozen SSM forecasts with KGE as the ensemble selection metric."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from complexity_ensemble.hydrology_comparison import _metrics


EXPERTS = ("mamba", "mamba2", "mamba3")
FORECAST_KEY = ["seed", "basin_id", "issue_date", "target_date", "lead_day"]
HISTORY_WINDOWS = 20
MIN_HISTORY_WINDOWS = 10
MIN_KGE_COLLISIONS = 10
BOOTSTRAP_DRAWS = 10_000


def load_forecasts(paths):
    forecasts = []
    for expert, path in zip(EXPERTS, paths):
        frame = pd.read_csv(path, dtype={"basin_id": str}, parse_dates=["issue_date", "target_date"],
                            usecols=[*FORECAST_KEY, "observed_mm_day", "predicted_mm_day"])
        frame = frame.set_index(FORECAST_KEY).sort_index()
        if not frame.index.is_unique:
            raise ValueError(f"{path} contains duplicate forecast keys")
        if frame.empty or frame.index.get_level_values("seed").nunique() != 1:
            raise ValueError(f"{path} must contain one forecast seed")
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"{path} contains missing or nonfinite observations or predictions")
        if forecasts:
            if not forecasts[0].index.equals(frame.index):
                raise ValueError(f"Forecast keys differ in {path}")
            if not np.allclose(forecasts[0].observed_mm_day, frame.observed_mm_day, rtol=1e-6):
                raise ValueError(f"Observed discharge differs in {path}")
        forecasts.append(frame.rename(columns={"predicted_mm_day": expert}))

    daily = pd.concat([forecasts[0].observed_mm_day, *(f[name] for f, name in zip(forecasts, EXPERTS))],
                      axis=1).reset_index()
    offsets = (daily.target_date - daily.issue_date).dt.days
    if not (offsets.eq(daily.lead_day) & offsets.between(1, 3)).all():
        raise ValueError("Expected one to three consecutive daily forecast leads per issue")
    windows = daily.pivot(index=["basin_id", "issue_date"], columns="lead_day",
                          values=["observed_mm_day", *EXPERTS]).sort_index()
    if list(windows["observed_mm_day"].columns) != [1, 2, 3]:
        raise ValueError("No three-day forecast windows were supplied")
    complete = windows.dropna()
    issue_dates = complete.index.get_level_values("issue_date").to_series(index=complete.index)
    gaps = issue_dates.groupby(level="basin_id").diff().dropna()
    if (gaps < pd.Timedelta(days=3)).any():
        raise ValueError("Forecast issues overlap. This replay requires non-overlapping three-day blocks")
    if complete.empty or complete.index.get_level_values("basin_id").nunique() < 2:
        raise ValueError("Expected complete forecasts from at least two basins")
    return complete, len(daily), len(windows) - len(complete), int(daily.seed.iloc[0])


def past_windows(values, index):
    # The previous complete block has fully verified at the current issue date.
    return pd.DataFrame(values, index=index).groupby(level="basin_id").transform(
        lambda column: column.shift().rolling(HISTORY_WINDOWS, min_periods=MIN_HISTORY_WINDOWS).mean()
    ).to_numpy()


def fit_correction(features, residual, fit, basin, projector):
    """Equal-basin ridge regression with an unpenalized three-lead intercept."""
    f = features[fit]
    counts = pd.Series(basin[fit]).value_counts()
    weights = 1 / pd.Series(basin[fit]).map(counts).to_numpy()
    design = (f[:, None, :, None] * projector[:, :, None, :]).reshape(len(f), 3, -1)
    gram = np.einsum("n,nki,nkj->ij", weights, design, design)
    penalty = np.eye(len(gram)) * weights.sum() * 0.10
    penalty[:3, :3] = 0
    rhs = np.einsum("n,nki,nk->i", weights, design, residual[fit])
    # A common disagreement direction can leave the projected intercept underdetermined.
    return np.linalg.lstsq(gram + penalty, rhs, rcond=None)[0].reshape(-1, 3)


def basin_kge(prediction, observed, groups, lead=slice(None)):
    return np.array([
        _metrics(torch.from_numpy(prediction[rows, lead]), torch.from_numpy(observed[rows, lead]))[1]
        for rows in groups.values()
    ])


def groups_for(basins, mask, minimum_windows=1):
    groups = {}
    for basin in sorted(set(basins[mask])):
        rows = np.flatnonzero(mask & (basins == basin))
        if len(rows) >= minimum_windows:
            groups[basin] = rows
    return groups


def run_replay(windows, tune_start, test_start):
    observed = windows.observed_mm_day.to_numpy()
    expert_flows = np.stack([windows[expert].to_numpy() for expert in EXPERTS], axis=1)
    basins = windows.index.get_level_values("basin_id").to_numpy()
    issue = windows.index.get_level_values("issue_date")
    last_target = issue + pd.Timedelta(days=3)
    recent_mae = past_windows(np.abs(expert_flows - observed[:, None]).mean(axis=2), windows.index)
    has_history = np.isfinite(recent_mae).all(axis=1)
    inverse_error = 1 / np.maximum(recent_mae, 1e-6)
    weights = inverse_error / inverse_error.sum(axis=1, keepdims=True)
    rank = np.argsort(-weights, axis=1, kind="stable")
    row = np.arange(len(observed))
    best, runner_up = rank[:, 0], rank[:, 1]
    hard = expert_flows[row, best]
    second = expert_flows[row, runner_up]
    midpoint = (hard + second) / 2
    segment = hard - second
    segment_norm = np.linalg.norm(segment, axis=1, keepdims=True)
    direction = segment / np.maximum(segment_norm, 1e-12)

    def normal(values):
        return values - np.sum(values * direction, axis=1, keepdims=True) * direction

    early = (last_target < tune_start) & has_history
    tune = (issue >= tune_start) & (last_target < test_start) & has_history
    test = (issue >= test_start) & has_history
    if not all(mask.any() for mask in (early, tune, test)):
        raise ValueError("Each chronological phase needs complete windows after the gate warmup")
    scale_by_basin = pd.Series(observed[early].mean(axis=1), index=basins[early]).groupby(level=0).mean()
    scale = scale_by_basin.reindex(basins).to_numpy()[:, None]
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Every basin needs positive observed discharge during the fitting period")
    gap = weights[row, best] - weights[row, runner_up]
    spread = np.sqrt(np.mean(segment**2, axis=1)) / scale[:, 0]
    gap_limit = float(np.quantile(gap[early], 1 / 3))
    spread_limit = float(np.median(spread[early]))
    collision = (gap <= gap_limit) & (spread >= spread_limit) & (segment_norm[:, 0] > 1e-12)
    fit = early & collision
    if not fit.any():
        raise ValueError("The fitting period contains no near ties with forecast disagreement")

    prior = windows.observed_mm_day.groupby(level="basin_id").shift().to_numpy()
    recent_residual = past_windows(observed - expert_flows.mean(axis=1), windows.index)
    features = np.column_stack([np.arcsinh(midpoint / scale), np.arcsinh(prior / scale),
                                np.arcsinh(recent_residual / scale), np.log1p(spread), gap])
    center = features[fit].mean(axis=0)
    deviation = np.maximum(features[fit].std(axis=0), 1e-8)
    features = np.column_stack([np.ones(len(features)), (features - center) / deviation])
    identity = np.broadcast_to(np.eye(3), (int(fit.sum()), 3, 3))
    projection = identity - np.einsum("ni,nj->nij", direction[fit], direction[fit])
    residual = (observed - midpoint) / scale
    ordinary = (features @ fit_correction(features, residual, fit, basins, identity)) * scale
    geometric = normal(features @ fit_correction(features, normal(residual), fit, basins, projection)) * scale

    def boundary(fraction, correction=0):
        return np.where(collision[:, None], np.maximum(0, hard - fraction * segment + correction), hard)

    tune_groups = groups_for(basins, tune)

    def validation_kge(prediction):
        return float(np.median(basin_kge(prediction, observed, tune_groups)))

    def stack(weights):
        return np.einsum("m,imh->ih", weights, expert_flows)

    simplex = [(i / 10, j / 10, (10 - i - j) / 10) for i in range(11) for j in range(11 - i)]
    stack_weights = max(simplex, key=lambda weights: validation_kge(stack(weights)))
    forecasts = {expert: expert_flows[:, index] for index, expert in enumerate(EXPERTS)}
    forecasts.update({
        "equal_all": expert_flows.mean(axis=1),
        "global_stacking": stack(stack_weights),
        "hard_routing": hard,
        "boundary_75_25": boundary(0.25),
        "boundary_50_50": boundary(0.5),
        "ordinary_50_50": boundary(0.5, ordinary),
        "translated_50_50": boundary(0.5, geometric),
    })
    tuning = {"global_stacking_weights": dict(zip(EXPERTS, stack_weights))}
    fractions = (0, 0.25, 0.5)
    fraction = max(fractions, key=lambda value: validation_kge(boundary(value)))
    forecasts["blend_tuned"] = boundary(fraction)
    tuning["blend_tuned"] = {"runner_up_fraction": fraction}
    for name, correction in (("ordinary_tuned", ordinary), ("translated_tuned", geometric)):
        # Stable grid ordering favors no correction when scores are exactly tied.
        amount, fraction = max(product((0, 0.5, 1), fractions),
                               key=lambda p: validation_kge(boundary(p[1], p[0] * correction)))
        forecasts[name] = boundary(fraction, amount * correction)
        tuning[name] = {"runner_up_fraction": fraction, "correction_scale": amount}

    full_groups = groups_for(basins, test)
    collision_groups = groups_for(basins, test & collision, MIN_KGE_COLLISIONS)
    scope_groups = {"all": full_groups, "collision": collision_groups}
    by_basin = []
    scores = []
    score_vectors = {}
    for name, prediction in forecasts.items():
        for scope, groups in scope_groups.items():
            for lead in ("all", 1, 2, 3):
                selection = slice(None) if lead == "all" else lead - 1
                values = basin_kge(prediction, observed, groups, selection)
                score_vectors[name, scope, lead] = values
                for (basin, rows), value in zip(groups.items(), values):
                    by_basin.append({"method": name, "scope": scope, "lead": lead, "basin_id": basin,
                                     "windows": len(rows), "kge": value})
                indices = np.concatenate(list(groups.values())) if groups else np.array([], dtype=int)
                pooled = (_metrics(torch.from_numpy(prediction[indices, selection]),
                                   torch.from_numpy(observed[indices, selection]))[1] if len(indices) else None)
                scores.append({"method": name, "scope": scope, "lead": lead, "basins": len(values),
                               "windows": len(indices), "median_kge": float(np.median(values)) if len(values) else None,
                               "pooled_kge": pooled})

    strongest_control = max((name for name in forecasts if not name.startswith("translated")),
                            key=lambda name: validation_kge(forecasts[name]))
    pairs = [("translated_50_50", name) for name in dict.fromkeys(
        ("ordinary_50_50", "boundary_50_50", "boundary_75_25", strongest_control))]
    pairs.extend((name, "hard_routing") for name in ("boundary_50_50", "boundary_75_25"))
    bootstrap = np.random.default_rng(278)
    comparisons = []
    for scope, groups in scope_groups.items():
        if len(groups) < 2:
            continue
        samples = bootstrap.integers(0, len(groups), (BOOTSTRAP_DRAWS, len(groups)))
        for candidate, baseline in pairs:
            a, b = (score_vectors[name, scope, "all"] for name in (candidate, baseline))
            differences = np.median(a[samples], axis=1) - np.median(b[samples], axis=1)
            comparisons.append({"candidate": candidate, "baseline": baseline, "scope": scope, "basins": len(groups),
                                "delta_median_kge": float(np.median(a) - np.median(b)),
                                "paired_basin_ci95": np.quantile(differences, [0.025, 0.975]).tolist()})

    report = {
        "primary_metric": "median per-basin KGE over full evaluation series",
        "phase_counts": {name: {"complete_windows": int(mask.sum()), "collisions": int((mask & collision).sum())}
                         for name, mask in (("fit", early), ("tune", tune), ("test", test))},
        "collision_rules": {"weight_gap_max": gap_limit, "scaled_rms_forecast_difference_min": spread_limit,
                            "history_windows": HISTORY_WINDOWS, "minimum_history_windows": MIN_HISTORY_WINDOWS,
                            "minimum_windows_for_collision_kge": MIN_KGE_COLLISIONS},
        "tuning": tuning,
        "validation_median_kge": {name: validation_kge(value) for name, value in forecasts.items()},
        "strongest_non_geometric_control_on_validation": strongest_control,
        "scores": scores,
        "comparisons": comparisons,
    }
    return report, pd.DataFrame(by_basin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for expert in EXPERTS:
        parser.add_argument(f"--{expert}", type=Path, required=True, help="Standalone regional predictions.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tune-start", type=pd.Timestamp, default=pd.Timestamp("2019-07-01"))
    parser.add_argument("--test-start", type=pd.Timestamp, default=pd.Timestamp("2020-01-01"))
    args = parser.parse_args()
    paths = [getattr(args, expert).resolve() for expert in EXPERTS]
    if len(set(paths)) != len(EXPERTS) or args.tune_start >= args.test_start:
        parser.error("Supply distinct expert files and a tuning start before the test start")
    torch.set_num_threads(1)
    windows, raw_rows, partial_windows, seed = load_forecasts(paths)
    report, by_basin = run_replay(windows, args.tune_start, args.test_start)
    report["inputs"] = {expert: str(path) for expert, path in zip(EXPERTS, paths)}
    report["seed"] = seed
    report["raw_rows_per_expert"] = raw_rows
    report["excluded_partial_windows"] = partial_windows
    report["tune_start"] = args.tune_start.date().isoformat()
    report["test_start"] = args.test_start.date().isoformat()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    by_basin.to_csv(args.output_dir / "per_basin_kge.csv", index=False)
    print(f"Wrote KGE results to {args.output_dir}")
    for score in report["scores"]:
        if score["scope"] == "all" and score["lead"] == "all":
            print(f"{score['method']:24s} {score['median_kge']:.4f} median basin KGE")


if __name__ == "__main__":
    main()
