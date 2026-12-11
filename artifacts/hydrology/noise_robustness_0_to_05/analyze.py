"""Compare paired test metrics at inference noise 0.0 and 0.5; stdlib only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MODELS = ("pinnmamba", "mamba", "mamba2", "mamba3", "lightmamba")
APPROACHES = ("hard_routing", "static_50_50", "stacking", "learned_gate", "no_routing")
METRICS = ("nse", "kge", "rmse_mm_day")


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    return {
        "n": len(rows),
        "mean_clean": mean(r["clean"] for r in rows),
        "mean_noisy": mean(r["noisy"] for r in rows),
        "mean_absolute_change": mean(r["absolute_change"] for r in rows),
        "median_absolute_change": median(r["absolute_change"] for r in rows),
        "mean_degradation": mean(r["degradation"] for r in rows),
        "median_degradation": median(r["degradation"] for r in rows),
        "improved_count": sum(r["degradation"] < 0 for r in rows),
    }


def main():
    runs = {}
    for path in sorted((ROOT / "artifacts/api/runs").glob("*/run.json")):
        run = json.loads(path.read_text())
        config = run.get("resolved_config", {})
        key = (config.get("model", {}).get("complex_expert"),
               config.get("strategy", {}).get("approach"))
        if key[0] not in MODELS or key[1] not in APPROACHES:
            continue
        if not run.get("inference_noise_evaluation") or run.get("cancelled") or run.get("failures"):
            continue
        if key in runs:
            raise ValueError(f"Multiple eligible runs for {key}; choose explicitly")
        runs[key] = (path, run, config)
    assert set(runs) == {(m, a) for m in MODELS for a in APPROACHES}

    reference = next(iter(runs.values()))[2]
    shared_fields = ("basins", "dates", "forecast", "physics", "estreams_features",
                     "camels_chem_features", "camels_state_features",
                     "hyd_responses_features", "hyd_responses_static")
    pairs, pooled_scores, sources = [], [], []
    for model in MODELS:
        for approach in APPROACHES:
            path, run, config = runs[model, approach]
            for field in shared_fields:
                assert config.get(field) == reference.get(field), (model, approach, field)
            # These optional fields were added after the earliest runs; all other
            # recorded hyperparameters must agree exactly.
            hp = {k: v for k, v in config["hyperparameters"].items()
                  if k not in {"learned_gate_hidden_size", "learned_gate_target_complex_fraction"}}
            ref_hp = {k: v for k, v in reference["hyperparameters"].items()
                      if k not in {"learned_gate_hidden_size", "learned_gate_target_complex_fraction"}}
            assert hp == ref_hp
            assert config["hyperparameters"]["seeds"] == [0]
            assert config["strategy"]["epochs"] == 20
            levels = {r["noise_level"]: r for r in run["inference_noise_evaluation"]["levels"]}
            clean, noisy = levels[0.0], levels[0.5]
            basins = set(clean["per_basin"])
            assert basins == set(noisy["per_basin"]) == set(config["basins"]["target_basins"])
            assert len(basins) == 50
            sources.append({"architecture": model, "approach": approach,
                            "run_id": run["run_id"], "source": str(path.relative_to(ROOT))})
            for metric in METRICS:
                direction = 1 if metric == "rmse_mm_day" else -1
                for basin in sorted(basins):
                    lo, hi = clean["per_basin"][basin][metric], noisy["per_basin"][basin][metric]
                    assert math.isfinite(lo) and math.isfinite(hi)
                    pairs.append({"architecture": model, "approach": approach,
                                  "basin": basin, "metric": metric,
                                  "clean": lo, "noisy": hi,
                                  "absolute_change": abs(hi - lo),
                                  "degradation": direction * (hi - lo)})
                lo, hi = clean["aggregate"][metric], noisy["aggregate"][metric]
                pooled_scores.append({"architecture": model, "approach": approach,
                                      "metric": metric, "clean": lo, "noisy": hi,
                                      "absolute_change": abs(hi - lo),
                                      "degradation": direction * (hi - lo)})

    by_architecture, by_approach, pooled_summary = [], [], []
    for approach in APPROACHES:
        for metric in METRICS:
            subset = [r for r in pairs if r["approach"] == approach and r["metric"] == metric]
            by_approach.append({"approach": approach, "metric": metric, **summarize(subset)})
            pooled = [r for r in pooled_scores if r["approach"] == approach and r["metric"] == metric]
            pooled_summary.append({"approach": approach, "metric": metric, **summarize(pooled)})
            for model in MODELS:
                selected = [r for r in subset if r["architecture"] == model]
                by_architecture.append({"architecture": model, "approach": approach,
                                        "metric": metric, **summarize(selected)})

    write_csv("paired_basin_changes.csv", pairs)
    write_csv("by_architecture.csv", by_architecture)
    write_csv("by_approach.csv", by_approach)
    write_csv("pooled_prediction_scores.csv", pooled_scores)
    write_csv("pooled_prediction_summary.csv", pooled_summary)
    write_csv("source_runs.csv", sources)
    audit = {
        "comparison": "test metrics at noise 0.0 versus 0.5",
        "absolute_change": "abs(metric_0.5 - metric_0.0)",
        "degradation": "metric_0.0 - metric_0.5 for NSE/KGE; metric_0.5 - metric_0.0 for RMSE",
        "by_approach": "Mean/median of 250 paired basin-architecture changes; equal weights",
        "by_architecture": "Mean/median of 50 paired basin changes",
        "pooled_prediction_summary": "Mean/median of five architecture-level changes in pooled-prediction metrics",
        "median_definition": "Median of paired changes, not difference of endpoint medians",
        "complete_runs": len(runs), "shared_config_fields_checked": list(shared_fields),
        "seeds": [0], "epochs": 20, "sources": sources,
    }
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    for row in by_approach:
        print(row["approach"], row["metric"],
              f"mean |change|={row['mean_absolute_change']:.6f}",
              f"median |change|={row['median_absolute_change']:.6f}")
    print("\nNSE winners across basins for each architecture:")
    for model in MODELS:
        rows = [r for r in by_architecture if r["architecture"] == model and r["metric"] == "nse"]
        for statistic in ("mean_absolute_change", "median_absolute_change"):
            winner = min(rows, key=lambda r: r[statistic])
            print(model, statistic, winner["approach"], f"{winner[statistic]:.6f}")


if __name__ == "__main__":
    main()
