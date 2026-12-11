"""Plan/run a five-architecture, data-only regional Mamba benchmark.

Each training run executes in a fresh process so CPU peak RSS and CUDA peak
allocation are attributable to that run. No test scores enter size matching.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import torch

from .configuration import config_from_mapping
from .devices import resolve_device
from .hydrology import build_hydrology_complex_expert
from .regional import _architecture_kwargs, prepare_regional_data
from .result_registry import save_run
from .serialization import json_safe
from .services import execute_experiment


ARCHITECTURES = ("pinnmamba", "mamba", "mamba2", "mamba3", "lightmamba")


def expert_parameters(model, features, static_dim):
    """Count the complex expert alone, preserving the caller's RNG state."""
    _, kwargs = _architecture_kwargs(model, 1)
    with torch.random.fork_rng(devices=[]):
        expert = build_hydrology_complex_expert(model.complex_expert, 1, features, kwargs, static_dim)
    return sum(p.numel() for p in expert.parameters())


def matched_model(model, features, static_dim, target):
    """Match width and head width to a parameter budget; preserve depth/state size.

    Counts are quadratic in head width for PINNMamba and linear for the other
    heads. Derive that polynomial from actual modules, then verify candidates.
    """
    if type(target) is not int or target < 1:
        raise ValueError("target parameter count must be a positive integer")
    candidates = []
    for hidden in range(1, max(64, 4 * model.mamba_hidden_size) + 1):
        if model.complex_expert == "lightmamba" and hidden % 2:
            continue
        if model.complex_expert in {"mamba2", "mamba3"} and 2 * hidden % model.mamba_head_dim:
            continue
        candidate = replace(model, mamba_hidden_size=hidden)
        counts = [expert_parameters(replace(candidate, mamba_feed_forward_size=width), features, static_dim)
                  for width in (1, 2, 3)]
        a = (counts[2] - 2 * counts[1] + counts[0]) / 2
        b = counts[1] - counts[0] - 3 * a
        c = counts[0] - a - b
        discriminant = b * b + 4 * a * (target - c)
        width = ((-b + math.sqrt(max(0., discriminant))) / (2 * a) if a
                 else (target - c) / b)
        for head in {max(1, math.floor(width)), max(1, math.ceil(width))}:
            if head > max(128, 4 * model.mamba_feed_forward_size):
                continue
            trial = replace(candidate, mamba_feed_forward_size=head)
            count = expert_parameters(trial, features, static_dim)
            distance = (abs(math.log2(hidden / model.mamba_hidden_size))
                        + abs(math.log2(head / model.mamba_feed_forward_size)))
            candidates.append((abs(count - target), distance, hidden, head, count, trial))
    if not candidates:
        raise ValueError("No compatible model widths for this head dimension")
    closest = min(candidates, key=lambda row: row[0])
    if closest[0] / target > .05:
        raise ValueError(f"Cannot match {model.complex_expert} to {target} parameters within 5%; closest is {closest[4]}")
    # Prefer similar proportions among sufficiently close sizes. Optimizing the
    # final parameter alone can create a tiny encoder and a huge output head.
    tolerance = .01 if closest[0] / target <= .01 else .05
    eligible = [row for row in candidates if row[0] / target <= tolerance]
    best = min(eligible, key=lambda row: (row[1], row[0], row[2], row[3]))
    return best[-1]


def benchmark_plan(config, features, static_dim, *, architectures=ARCHITECTURES, target_parameters=None):
    if not architectures or len(set(architectures)) != len(architectures) or set(architectures) - set(ARCHITECTURES):
        raise ValueError("architectures must be unique members of " + ", ".join(ARCHITECTURES))
    # Isolate architecture behavior: direct supervised discharge training.
    base = replace(config, strategy=replace(config.strategy, approach="no_routing"),
                   physics=replace(config.physics, name="linear_reservoir", optimization_mode="none"),
                   hyperparameters=replace(config.hyperparameters, physics_weight=0.,
                                           interface_weight=0., routing_weight=0., compute_weight=0.))
    target = (expert_parameters(replace(base.model, complex_expert="mamba"), features, static_dim)
              if target_parameters is None else target_parameters)
    plan = []
    for architecture in architectures:
        model = replace(base.model, complex_expert=architecture)
        for budget in ("configured", "matched"):
            selected = model if budget == "configured" else matched_model(model, features, static_dim, target)
            experiment = replace(base, model=selected)
            experiment.validate()
            count = expert_parameters(selected, features, static_dim)
            plan.append({"architecture": architecture, "budget": budget,
                         "complex_expert_parameters": count,
                         "target_parameters": target if budget == "matched" else None,
                         "budget_error_fraction": abs(count - target) / target if budget == "matched" else None,
                         "config": json_safe(asdict(experiment))})
    return plan


def execute_job(job, directory):
    config = config_from_mapping(job["config"])
    device = resolve_device(config.hyperparameters.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    result = execute_experiment(config)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    cuda_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    result.resolved_config["mamba_benchmark"] = {key: value for key, value in job.items() if key != "config"}
    saved = save_run(result, Path(directory) / "runs")
    actual = result.resolved_config.get("model_implementation", {}).get("complex_expert_parameters")
    if result.failures or not result.predictions or result.cancelled:
        raise RuntimeError("Benchmark experiment failed: " + "; ".join(result.failures or ["no complete predictions"]))
    if actual != job["complex_expert_parameters"]:
        raise RuntimeError(f"Prepared feature dimensions changed: planned {job['complex_expert_parameters']} parameters, got {actual}")
    try:
        import resource
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss *= 1 if sys.platform == "darwin" else 1024
    except ImportError:
        peak_rss = None
    report = result.inference_noise_evaluation
    summary = {
        **{key: value for key, value in job.items() if key != "config"},
        "status": "succeeded", "run_id": saved.run_id, "run_directory": str(saved.path),
        "backend": result.resolved_config["model_implementation"]["backend"],
        "device": str(device), "runtime_seconds": result.runtime_seconds,
        "execution_wall_seconds": elapsed,
        "process_peak_rss_bytes": peak_rss,
        "cuda_peak_allocated_bytes": cuda_peak,
        "memory_scope": "fresh_process_including_loading_and_artifact_writing; CUDA allocation excludes artifact writing",
        "inference_noise_evaluation": report,
    }
    for stat in ("mean", "median"):
        for key, value in report["summary"]["aggregate"][stat].items():
            summary[f"{key}_{stat}"] = value
    return json_safe(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Regional experiment JSON; cohorts/dates/seeds/noise are preserved")
    parser.add_argument("--data-root", type=Path, help="CAMELS-CH root, required for public UI configurations without server paths")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/hydrology/mamba_benchmark"))
    parser.add_argument("--architectures", default=",".join(ARCHITECTURES))
    parser.add_argument("--target-parameters", type=int, help="Matched complex-expert size; default is configured Mamba-1 size")
    parser.add_argument("--plan-only", action="store_true", help="Prepare data and write configurations/counts without training")
    parser.add_argument("--single-job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.single_job:
        summary = execute_job(json.loads(args.single_job.read_text()), args.output_dir)
        (args.output_dir / "result.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        return
    if args.config is None:
        parser.error("--config is required")
    try:
        config = config_from_mapping(json.loads(args.config.read_text()), data_root=args.data_root)
        # Routing is disabled for this benchmark, so avoid its longer context requirements.
        config = replace(config, strategy=replace(config.strategy, approach="no_routing"))
        _, data, _, _ = prepare_regional_data(config)
        jobs = benchmark_plan(config, data.train.inputs.shape[-1], data.train.static_inputs.shape[-1],
                              architectures=tuple(s.strip() for s in args.architectures.split(",") if s.strip()),
                              target_parameters=args.target_parameters)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    (args.output_dir / "plan.json").write_text(json.dumps(jobs, indent=2, allow_nan=False) + "\n")
    for job in jobs:
        print(f"{job['architecture']:12s} {job['budget']:10s} {job['complex_expert_parameters']:8d} parameters", flush=True)
    if args.plan_only:
        return
    # Release the parent's prepared tensor windows before launching child runs.
    del data
    rows = []
    for job in jobs:
        directory = args.output_dir / f"{job['architecture']}_{job['budget']}"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "job.json"
        path.write_text(json.dumps(job, indent=2, allow_nan=False) + "\n")
        print(f"Training {job['architecture']} ({job['budget']})", flush=True)
        process = subprocess.run([sys.executable, "-m", __package__ + ".mamba_benchmark",
                                  "--single-job", str(path), "--output-dir", str(directory)],
                                 capture_output=True, text=True)
        if process.returncode:
            row = {"architecture": job["architecture"], "budget": job["budget"],
                   "status": "failed", "error": process.stderr or process.stdout}
        else:
            row = json.loads((directory / "result.json").read_text())
        rows.append(row)
        (args.output_dir / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        flat = [{key: value for key, value in r.items() if key != "inference_noise_evaluation"} for r in rows]
        with (args.output_dir / "summary.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(key for r in flat for key in r)))
            writer.writeheader()
            writer.writerows(flat)
    if any(row["status"] == "failed" for row in rows):
        raise SystemExit("Some benchmark runs failed; see summary.json")


if __name__ == "__main__":
    main()
