"""Rank the archived CAMELS-CH training basins by RQA and fit a fixed Mamba/RBF router."""

import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
import torch

from complexity_ensemble.configuration import config_from_mapping
from complexity_ensemble.devices import DEVICE_CHOICES
from complexity_ensemble.hydrology_complexity import takens_delay_embedding
from complexity_ensemble.regional import (
    BasinScopeConfig,
    CAMELSCHCatalog,
    run_regional_experiment,
    write_result_artifacts,
)
from complexity_ensemble.serialization import json_safe


DEFAULT_CONFIG = Path(__file__).with_name("camels_ch_50_basin_config.json")
MAMBA_ARCHITECTURES = ("mamba", "mamba2", "mamba3")


def training_grid(series, period, feature_names):
    """Place the chosen observed inputs on a daily grid without filling gaps."""
    names = ("discharge", *series.forcing_names)
    absent = set(feature_names) - set(names)
    if absent:
        raise ValueError(f"unknown RQA features {sorted(absent)}. Available features are {names}")
    columns = [names.index(name) for name in feature_names]
    values = torch.cat((series.discharge[:, None], series.forcings), dim=1).numpy()
    offsets = np.array([(day - period.start).days for day in series.dates], dtype=np.int64)
    grid = np.full(((period.end - period.start).days + 1, len(columns)), np.nan)
    usable = (offsets >= 0) & (offsets < len(grid))
    grid[offsets[usable]] = values[usable][:, columns]
    return grid


def recurrence_scores(grid, *, dimension, delay, theiler, target_rate, min_line):
    """Compute upper-triangle RQA at a target density of recurrent pairs."""
    observed = np.isfinite(grid).all(axis=1)
    if observed.sum() < 2:
        raise ValueError("too few complete daily observations for RQA")
    center, scale = grid[observed].mean(axis=0), grid[observed].std(axis=0)
    if not np.any(scale > 0):
        raise ValueError("RQA inputs are constant")
    standardized = (grid - center) / np.where(scale > 0, scale, 1.0)
    span = (dimension - 1) * delay + 1
    if len(grid) <= span:
        raise ValueError("training period is too short for this embedding")
    complete = np.lib.stride_tricks.sliding_window_view(observed, span).all(axis=1)
    days = np.flatnonzero(complete) + span - 1
    if dimension == 1:
        points = standardized[complete]
    else:
        points = np.concatenate([
            takens_delay_embedding(torch.from_numpy(column), embedding_dim=dimension, delay=delay).numpy()[complete]
            for column in standardized.T
        ], axis=1)

    row, col = np.triu_indices(len(days), k=1)
    lag = days[col] - days[row]
    eligible = lag > theiler
    row, lag = days[row[eligible]], lag[eligible]
    if not len(row):
        raise ValueError("no eligible pairs after the Theiler exclusion")
    distances = pdist(points)[eligible] / math.sqrt(points.shape[1])
    rank = math.ceil(target_rate * len(distances)) - 1
    radius = float(np.partition(distances, rank)[rank])
    recurrent = distances <= radius
    # Consecutive pairs on the same off-diagonal form one line. The original
    # calendar indices make missing days break a line even after dropping points.
    recurrent_days, recurrent_lags = row[recurrent], lag[recurrent]
    order = np.lexsort((recurrent_days, recurrent_lags))
    breaks = np.flatnonzero((np.diff(recurrent_lags[order]) != 0)
                            | (np.diff(recurrent_days[order]) != 1)) + 1
    lengths = np.diff(np.r_[0, breaks, len(order)])
    qualifying = lengths[lengths >= min_line]
    return {
        "determinism": float(qualifying.sum() / len(order)),
        "recurrence_rate": float(recurrent.mean()),
        "radius": radius,
        "longest_diagonal_days": int(lengths.max()),
        "observed_days": int(observed.sum()),
        "embedded_points": len(days),
        "eligible_pairs": len(row),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="Saved regional config with effective_training_basins and chronological splits")
    parser.add_argument("--data-root", type=Path, help="Override the CAMELS-CH root in the config")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true", help="Write basin scores and assignments and skip training")
    parser.add_argument("--mode", choices=("rqa", "takens"), default="takens",
                        help="RQA on raw daily features or on their delay embedding (default)")
    parser.add_argument("--features", nargs="+", default=["discharge"],
                        help="Observed features to score (default: discharge). Example: precipitation temperature pet")
    parser.add_argument("--dimension", type=int, default=3, help="Embedding dimension in Takens mode (default: 3)")
    parser.add_argument("--delay", type=int, default=7, help="Embedding delay in days (default: 7)")
    parser.add_argument("--theiler", type=int, default=30, help="Exclude pairs up to this many days apart (default: 30)")
    parser.add_argument("--recurrence-rate", type=float, default=.05, help="Target recurrence density (default: 0.05)")
    parser.add_argument("--min-line", type=int, default=3, help="Minimum diagonal length for DET (default: 3)")
    allocation = parser.add_mutually_exclusive_group()
    allocation.add_argument("--mamba-basins", type=int, help="Explicit top-ranked basin count assigned to Mamba")
    allocation.add_argument("--routes-from", type=Path, help="Basin assignments exported by analyze_basin_recurrence")
    parser.add_argument("--complex-expert", choices=MAMBA_ARCHITECTURES,
                        help="Override the saved Mamba architecture (default: use the saved variant or Mamba 1)")
    parser.add_argument("--epochs", type=int, help="Override training epochs from the saved config")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="Training device (default: automatically select an available device)")
    parser.add_argument("--threads", type=int, help="Set the number of PyTorch CPU threads")
    parser.add_argument("--noise-levels", type=float, nargs="+", help="Override inference-noise levels, e.g. 0 for clean only")
    args = parser.parse_args()
    if (args.dimension < 2 or args.delay < 1 or args.theiler < 0 or args.min_line < 2
            or not 0 < args.recurrence_rate < 1 or len(set(args.features)) != len(args.features)):
        parser.error("Use dimension ≥ 2, delay ≥ 1, Theiler window ≥ 0, minimum line ≥ 2, a rate in (0, 1), and distinct features")
    if any(value is not None and value < 1 for value in (args.epochs, args.threads)):
        parser.error("Epochs and threads must be positive")
    if not args.score_only and args.mamba_basins is None and args.routes_from is None:
        parser.error("Training requires --routes-from or an explicit --mamba-basins count")
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    try:
        source = json.loads(args.config.read_text(encoding="utf-8"))
        config = config_from_mapping(source, data_root=args.data_root)
        archived_basins = source.get("effective_training_basins")
        if not isinstance(archived_basins, list) or len(set(map(str, archived_basins))) != len(archived_basins):
            raise ValueError("The saved config must contain a unique effective_training_basins list")
        basins = tuple(map(str, archived_basins))
        hp = config.hyperparameters
        if not basins:
            raise ValueError("The saved training cohort is empty")
        if args.mamba_basins is not None and not 0 < args.mamba_basins < len(basins):
            raise ValueError("Choose --mamba-basins so both experts have at least one training basin")
        if config.benchmark.mode != "none":
            raise ValueError("Use a regional CAMELS-CH configuration with benchmark mode 'none'")
        architecture = args.complex_expert or config.model.complex_expert
        if architecture not in MAMBA_ARCHITECTURES:
            architecture = "mamba"
        config = replace(
            config, basins=BasinScopeConfig(basins, "targets_only", basins),
            model=replace(config.model, simple_expert="rbf", complex_expert=architecture),
            strategy=replace(config.strategy, approach="hard_routing",
                             epochs=config.strategy.epochs if args.epochs is None else args.epochs),
            hyperparameters=replace(
                hp, routing_budget_loss_pct=None, interface_weight=0, routing_weight=0, compute_weight=0,
                device=args.device,
                inference_noise_levels=(hp.inference_noise_levels if args.noise_levels is None
                                        else tuple(args.noise_levels)),
            ),
        )
        config.validate()
        period = config.dates.train.resolved()
        dates = {"start": period.start.isoformat(), "end": period.end.isoformat()}
        selected = None
        analyzed = None
        if args.routes_from is not None:
            analyzed = json.loads(args.routes_from.read_text(encoding="utf-8"))
            groups = [analyzed.get(key) for key in ("mamba_basins", "rbf_basins")]
            if any(not isinstance(group, list) for group in groups):
                raise ValueError("The routing plan requires mamba_basins and rbf_basins lists")
            assigned = [str(basin) for group in groups for basin in group]
            if sorted(assigned) != sorted(basins) or analyzed.get("training_dates") != dates:
                raise ValueError("The routing plan must match the archived training basins and dates")
            if not args.score_only and not all(groups):
                raise ValueError("The routing plan must assign training basins to both experts")
            selected = set(map(str, groups[0]))
        catalog = CAMELSCHCatalog(config.data_root)
        dimension = args.dimension if args.mode == "takens" else 1
        scores = []
        for basin in basins:
            try:
                series = catalog.load_series(basin, period.start, period.end)
                grid = training_grid(series, period, args.features)
                score = recurrence_scores(grid, dimension=dimension, delay=args.delay, theiler=args.theiler,
                                          target_rate=args.recurrence_rate, min_line=args.min_line)
            except (OSError, ValueError) as error:
                raise ValueError(f"Basin {basin}: {error}") from error
            scores.append({"basin_id": basin, **score})

        scores.sort(key=lambda row: (-row["determinism"], row["basin_id"]))
        if args.mamba_basins is not None:
            selected = {row["basin_id"] for row in scores[:args.mamba_basins]}
        routes = {}
        for rank, row in enumerate(scores, start=1):
            row["rank"] = rank
            if selected is not None:
                use_mamba = row["basin_id"] in selected
                routes[row["basin_id"]] = use_mamba
                row["expert"] = architecture if use_mamba else "rbf"
        metadata = {
            "source_config": str(args.config.resolve()),
            "training_dates": dates,
            "features": args.features,
            "mode": args.mode,
            "embedding_dimension": dimension,
            "embedding_delay_days": args.delay if dimension > 1 else None,
            "theiler_days": args.theiler,
            "target_recurrence_rate": args.recurrence_rate,
            "minimum_diagonal_days": args.min_line,
            "ranking": "descending determinism, then ascending basin ID",
            "mamba_basins": [basin for basin, use_mamba in routes.items() if use_mamba],
            "rbf_basins": [basin for basin, use_mamba in routes.items() if not use_mamba],
        }
        if analyzed is not None:
            metadata["allocation_analysis"] = analyzed
        args.output_dir.mkdir(parents=True, exist_ok=True)
        routing_path = args.output_dir / "basin_routes.json"
        routing_json = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        if routing_path.exists() and (selected is None or routing_path.read_text(encoding="utf-8") != routing_json):
            raise ValueError("The output directory already contains a different basin routing plan")
        scores_path = args.output_dir / "basin_rqa.csv"
        with scores_path.open("w", newline="", encoding="utf-8") as target:
            columns = ("rank", "basin_id", "expert", "determinism", "recurrence_rate", "radius",
                       "longest_diagonal_days", "observed_days", "embedded_points", "eligible_pairs")
            writer = csv.DictWriter(target, fieldnames=columns)
            writer.writeheader()
            writer.writerows(scores)
        if selected is None:
            print(f"Scored {len(scores)} basins. {scores_path}", flush=True)
        else:
            routing_path.write_text(routing_json, encoding="utf-8")
            print(f"Scored {len(scores)} basins. {architecture}: {len(selected)}, rbf: {len(scores) - len(selected)}.",
                  flush=True)
            print(routing_path, flush=True)
        if args.score_only:
            return

        def progress(fraction, message):
            if "rolling forecasts" not in message:
                print(f"[{fraction:6.1%}] {message}", flush=True)

        result = run_regional_experiment(config, progress, catalog=catalog, basin_routes=routes)
        if result.failures or result.cancelled or not result.predictions:
            raise RuntimeError("; ".join(result.failures) or "No completed forecasts")
        result.resolved_config["rqa_basin_routing"] = metadata
        write_result_artifacts(result, args.output_dir / "forecast")
        print(json.dumps(json_safe({"metrics": result.aggregate_metrics,
                                    "routing": result.routing_diagnostics,
                                    "runtime_seconds": result.runtime_seconds}), indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
