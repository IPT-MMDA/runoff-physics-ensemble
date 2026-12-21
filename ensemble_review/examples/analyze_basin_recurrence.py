"""Measure training-period recurrence against basin-specific surrogate series."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, spearmanr

from complexity_ensemble.configuration import config_from_mapping
from complexity_ensemble.regional import CAMELSCHCatalog
from ensemble_review.examples.train_rqa_basin_routing import DEFAULT_CONFIG, recurrence_scores, training_grid


PRIMARY = dict(dimension=3, delay=7, theiler=30, target_rate=.05, min_line=3)


def seasonal_anomalies(discharge):
    """Remove two annual harmonics from log(1 + daily discharge in mm/day)."""
    days = np.arange(len(discharge))
    annual = 2 * np.pi * days / 365.2425
    design = np.column_stack((np.ones(len(days)), np.sin(annual), np.cos(annual),
                              np.sin(2 * annual), np.cos(2 * annual)))
    logged = np.log1p(discharge)
    coefficients = np.linalg.lstsq(design, logged, rcond=None)[0]
    return logged - design @ coefficients


def iaaft(values, amplitudes, sorted_values, rng, iterations):
    """Match the anomaly distribution exactly and its Fourier amplitudes approximately."""
    surrogate = rng.permutation(values)
    for _ in range(iterations):
        phases = np.angle(np.fft.rfft(surrogate))
        projected = np.fft.irfft(amplitudes * np.exp(1j * phases), n=len(values))
        updated = np.empty_like(surrogate)
        updated[np.argsort(projected, kind="stable")] = sorted_values
        if np.array_equal(surrogate, updated):
            break
        surrogate = updated
    return surrogate


def measure(task):
    basin, discharge, draws, seed, iterations = task
    raw = recurrence_scores(discharge[:, None], **PRIMARY)
    residual = seasonal_anomalies(discharge)
    signal = recurrence_scores(residual[:, None], **PRIMARY)
    rng = np.random.default_rng(seed)
    amplitudes = np.abs(np.fft.rfft(residual))
    sorted_values = np.sort(residual)
    null = np.empty(draws)
    spectral_error = np.empty(draws)
    for i in range(draws):
        synthetic = iaaft(residual, amplitudes, sorted_values, rng, iterations)
        null[i] = recurrence_scores(synthetic[:, None], **PRIMARY)["determinism"]
        spectral_error[i] = np.linalg.norm(np.abs(np.fft.rfft(synthetic)) - amplitudes) / np.linalg.norm(amplitudes)

    def det(values, **settings):
        return recurrence_scores(values[:, None], **(PRIMARY | settings))["determinism"]

    # The halves inherit the same seasonal preprocessing, while each RQA
    # calculation estimates its own radius at the same recurrence density.
    halfway = len(residual) // 2
    return {
        "basin_id": basin,
        "raw_det": raw["determinism"],
        "raw_longest_diagonal_days": raw["longest_diagonal_days"],
        "raw_series_no_embedding_det": det(discharge, dimension=1),
        "anomaly_det": signal["determinism"],
        "anomaly_longest_diagonal_days": signal["longest_diagonal_days"],
        "null_median_det": float(np.median(null)),
        "null_p95_det": float(np.quantile(null, .95)),
        "det_above_null_median": float(signal["determinism"] - np.median(null)),
        "p_value": float((1 + np.count_nonzero(null >= signal["determinism"])) / (1 + draws)),
        "median_relative_spectrum_error": float(np.median(spectral_error)),
        "anomaly_det_delay_3": det(residual, delay=3),
        "anomaly_det_delay_14": det(residual, delay=14),
        "anomaly_det_theiler_90": det(residual, theiler=90),
        "anomaly_det_rr_02": det(residual, target_rate=.02),
        "anomaly_det_rr_10": det(residual, target_rate=.10),
        "anomaly_det_early": det(residual[:halfway]),
        "anomaly_det_late": det(residual[halfway:]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--surrogates", type=int, default=199)
    parser.add_argument("--iaaft-iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--fdr", type=float, default=.05, help="Benjamini–Hochberg threshold for Mamba candidates")
    args = parser.parse_args()
    if min(args.surrogates, args.iaaft_iterations, args.workers) < 1 or args.seed < 0 or not 0 < args.fdr < 1:
        parser.error("Use positive surrogate, iteration and worker counts, a nonnegative seed and an FDR in (0, 1)")

    try:
        archived = json.loads(args.config.read_text(encoding="utf-8"))
        basins = tuple(map(str, archived["effective_training_basins"]))
        if len(basins) < 2 or len(set(basins)) != len(basins):
            raise ValueError("The saved training cohort needs at least two distinct basins")
        config = config_from_mapping(archived, data_root=args.data_root)
        if config.benchmark.mode != "none":
            raise ValueError("Use the archived CAMELS-CH cohort with benchmark mode 'none'")
        period = config.dates.train.resolved()
        catalog = CAMELSCHCatalog(config.data_root)
        tasks = []
        for basin, seed in zip(basins, np.random.SeedSequence(args.seed).spawn(len(basins))):
            series = catalog.load_series(basin, period.start, period.end)
            discharge = training_grid(series, period, ["discharge"])[:, 0]
            if not (np.isfinite(discharge).all() and np.all(discharge >= 0)):
                raise ValueError(f"Basin {basin}: the surrogate analysis requires complete nonnegative daily discharge")
            tasks.append((basin, discharge, args.surrogates, seed, args.iaaft_iterations))

        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, row in enumerate(pool.map(measure, tasks), start=1):
                rows.append(row)
                if index % 10 == 0 or index == len(basins):
                    print(f"Scored {index}/{len(basins)} basins", flush=True)

        p = [row["p_value"] for row in rows]
        for row, q, q_by in zip(rows, false_discovery_control(p), false_discovery_control(p, method="by")):
            row["q_value"] = float(q)
            row["q_value_by"] = float(q_by)
            row["mamba_candidate"] = q <= args.fdr and row["det_above_null_median"] > 0
            row["mamba_candidate"] = bool(row["mamba_candidate"])
        rows.sort(key=lambda row: (row["q_value"], -row["det_above_null_median"], row["basin_id"]))
        mamba = [row["basin_id"] for row in rows if row["mamba_candidate"]]
        basins_rbf = [row["basin_id"] for row in rows if not row["mamba_candidate"]]
        primary = [row["anomaly_det"] for row in rows]
        sensitivity = {
            field: float(spearmanr(primary, [row[field] for row in rows]).statistic)
            for field in ("raw_det", "raw_series_no_embedding_det", "anomaly_det_delay_3", "anomaly_det_delay_14",
                          "anomaly_det_theiler_90", "anomaly_det_rr_02", "anomaly_det_rr_10",
                          "anomaly_det_early", "anomaly_det_late")
        }
        sensitivity["early_vs_late"] = float(spearmanr([row["anomaly_det_early"] for row in rows],
                                                       [row["anomaly_det_late"] for row in rows]).statistic)
        plan = {
            "source_config": str(args.config.resolve()),
            "training_dates": {"start": period.start.isoformat(), "end": period.end.isoformat()},
            "features": ["discharge"],
            "preprocessing": "log1p(mm/day) minus two annual harmonics fitted on training days",
            "recurrence_settings": PRIMARY,
            "null": "IAAFT surrogates of the seasonal anomalies with a matched marginal and approximate spectrum",
            "surrogates_per_basin": args.surrogates,
            "iaaft_max_iterations": args.iaaft_iterations,
            "seed": args.seed,
            "routing_rule": "positive excess DET and one-sided Benjamini–Hochberg adjusted p-value at or below fdr",
            "fdr": args.fdr,
            "by_candidate_count": sum(row["q_value_by"] <= args.fdr and row["det_above_null_median"] > 0 for row in rows),
            "spearman_rank_correlations_with_anomaly_det": {key: value for key, value in sensitivity.items()
                                                             if key != "early_vs_late"},
            "early_vs_late_spearman": sensitivity["early_vs_late"],
            "mamba_basins": mamba,
            "rbf_basins": basins_rbf,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "recurrence_analysis.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        route_path = args.output_dir / "basin_routes.json"
        route_path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Mamba candidates {len(mamba)}, RBF candidates {len(basins_rbf)}. {route_path}", flush=True)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
