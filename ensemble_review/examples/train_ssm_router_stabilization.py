"""Train or reload the archived Mamba–RBF pairs and evaluate a noise-aware Morse gate."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from complexity_ensemble.configuration import config_from_mapping
from complexity_ensemble.devices import DEVICE_CHOICES, resolve_device
from complexity_ensemble.hydrology import HydrologyRoutedOutput, RoutedHydrologyModel
from complexity_ensemble.inference_noise import (
    MULTIPLICATIVE_FEATURE, NOISE_DEFAULT_RHO, default_noise_features,
    multiplicative_reference_rms, perturb, prediction_metrics,
)
from complexity_ensemble.mamba_checkpoints import MAMBA_ARCHITECTURES as ARCHITECTURES
from complexity_ensemble.mamba_checkpoints import training_contract, training_data_digest
from complexity_ensemble.regional import (
    BasinScopeConfig, DateRange, DateSplitConfig, ForecastConfig, HyperparameterConfig,
    ModelArchitectureConfig, RegionalExperimentConfig, TrainingStrategyConfig,
    _architecture_kwargs, _rolling_issue_blocks, _rolling_test_predictions, _train,
    prepare_regional_data,
)
from complexity_ensemble.serialization import json_safe


ARCHIVED_BASINS = tuple("""
    2009 2011 2016 2019 2024 2029 2030 2033 2044 2053 2056 2063 2078 2084 2085
    2091 2099 2102 2104 2106 2117 2119 2141 2143 2150 2152 2155 2160 2185 2187
    2203 2205 2243 2265 2303 2346 2351 2352 2372 2387 2418 2420 2469 2473 2475
    2481 2494 2602 2606 2620
""".split())
NOISE_LEVELS = (0., .1, .2, .3, .5)
POLICIES = ("hard", "fixed_soft", "debiased_hard", "selective_blend")


def archived_config(data_root):
    return RegionalExperimentConfig(
        data_root=data_root,
        basins=BasinScopeConfig(ARCHIVED_BASINS, "targets_only", ARCHIVED_BASINS),
        dates=DateSplitConfig(DateRange("2010-01-01", "2016-08-06"),
                             DateRange("2016-08-07", "2018-10-18"),
                             DateRange("2018-10-19", "2020-12-31")),
        model=ModelArchitectureConfig(complex_expert="mamba", simple_expert="rbf", mamba_layers=3),
        strategy=TrainingStrategyConfig(approach="hard_routing", epochs=20),
        hyperparameters=HyperparameterConfig(physics_weight=0, routing_weight=.2, inference_noise_levels=NOISE_LEVELS),
        forecast=ForecastConfig("rolling", 3),
    )


def build_model(config, data, device):
    seq, features = data.train.inputs.shape[1:]
    static_dim = data.train.static_inputs.shape[-1]
    simple, complex_model = _architecture_kwargs(config.model, seq * features + static_dim)
    model = RoutedHydrologyModel(
        data.feature_names, seq, data.discharge_scale,
        simple_kind="rbf", complex_kind=config.model.complex_expert, routing="morse",
        complexity_percentile=config.hyperparameters.complexity_percentile,
        gate_temperature=config.hyperparameters.gate_temperature,
        simple_kwargs=simple, complex_kwargs=complex_model, static_dim=static_dim,
    )
    model.configure_physics(config.physics.name, static_dim)
    return model.to(device)


def load_or_train(config, data, device, seed, contract, checkpoint, *, external=False, eval_only=False):
    torch.manual_seed(seed)
    model = build_model(config, data, device)
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "state_dict" in saved:
            if saved.get("training_contract") != contract:
                raise ValueError(f"Training setup differs from {checkpoint}. Use a different output directory "
                                 "or the checkpoint's original configuration.")
            state = saved["state_dict"]
        elif external:
            # The archived December checkpoint is a raw state dict.
            state = saved
        else:
            raise ValueError(f"Pass a legacy state dict explicitly with --checkpoint: {checkpoint}")
        model.load_state_dict(state, strict=True)
        print(f"{config.model.complex_expert} seed {seed} loaded {checkpoint}", flush=True)
        trained = False
    else:
        if eval_only or external:
            raise FileNotFoundError(checkpoint)
        print(f"Training {config.model.complex_expert} + RBF, seed {seed}, {config.strategy.epochs} epochs", flush=True)
        _train(model, data.train, config, seed, device, lambda _, msg: print(msg, flush=True),
               None, {}, 0, 1, data.feature_names)
        if not model.router.is_fitted or any(not torch.isfinite(v).all().item() for v in model.state_dict().values()):
            raise RuntimeError("Cannot save an unfitted or nonfinite model")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=checkpoint.parent, suffix=".pt", delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            torch.save({"format_version": 1, "training_contract": contract,
                        "state_dict": {key: val.detach().cpu() for key, val in model.state_dict().items()}}, staging)
            try:
                os.link(staging, checkpoint)
            except FileExistsError:
                # A concurrent process saved this seed first. Use the same weights it published.
                return load_or_train(config, data, device, seed, contract, checkpoint, eval_only=True)
        finally:
            staging.unlink(missing_ok=True)
        print(f"Saved {checkpoint}", flush=True)
        trained = True
    if not model.router.is_fitted:
        raise RuntimeError(f"Checkpoint has no fitted Morse threshold: {checkpoint}")
    return model.eval(), trained


def lag_correlation(length, rho):
    times = torch.arange(length)
    return torch.tensor(rho, dtype=torch.float64).pow((times[:, None] - times).abs())


def persisted_observation_days(length, feedback_count):
    """Map each held input slot to the date of its direct observation."""
    return torch.arange(length).clamp_max(max(length - feedback_count - 1, 0))


def noise_geometry(model, feature_names, sequence_length, horizon, features, device, dtype, *, rho=0.):
    """Unit-noise covariance in Morse-gradient space, for each feedback lead."""
    size = sequence_length * len(feature_names)
    operator = model.router.morse_gradient(torch.eye(size, dtype=torch.float64)).T
    mask = torch.tensor([name in features for name in feature_names]).repeat(sequence_length, 1)
    correlation = torch.kron(lag_correlation(sequence_length, rho), torch.eye(len(feature_names), dtype=torch.float64))
    flow = feature_names.index("previous_discharge")
    slots = torch.arange(size).reshape(sequence_length, len(feature_names))
    geometry = []
    for feedback_count in range(min(horizon, sequence_length + 1)):
        active = mask.clone()
        if feedback_count:
            # These positions receive the model's previous forecasts, not direct observation noise.
            active[-feedback_count:, flow] = False
        active = active.flatten()
        selected = operator[:, active]
        # A persisted predictor repeats the same issue-day sensor error.
        source = slots[persisted_observation_days(sequence_length, feedback_count)].flatten()[active]
        cov = selected @ correlation[source[:, None], source] @ selected.T
        geometry.append((cov.to(device=device, dtype=dtype), float(cov.trace()), float(cov.square().sum())))
    return geometry


def multiplicative_geometry(model, data, horizon, feature, rho, device):
    seq, features = data.test.inputs.shape[1:]
    column = data.feature_names.index(feature)
    size = seq * features
    operator = model.router.morse_gradient(torch.eye(size, dtype=torch.float64)).T[:, column::features]
    correlation = lag_correlation(seq, rho)
    observed_slots = [
        torch.arange(seq - count) if feature == "previous_discharge"
        else persisted_observation_days(seq, count)
        for count in range(min(horizon, seq + 1))
    ]
    center = float(data.feature_mean[column] / data.feature_scale[column])

    def for_level(log_sd):
        dtype = data.test.inputs.dtype
        slices = []
        for days in observed_slots:
            linear = operator[:, :len(days)]
            log_covariance = log_sd**2 * correlation[days[:, None], days]
            # E[y_i y_j | x] = x_i x_j exp(C_ij) for mean-one lognormal error.
            bias_kernel = (linear.T @ linear) * -torch.expm1(-log_covariance)
            slices.append(tuple(value.to(device=device, dtype=dtype) for value in (
                linear, bias_kernel, torch.expm1(log_covariance),
            )))

        def moments(inputs, gradient, feedback_count, with_sd):
            linear, kernel, covariance = slices[feedback_count]
            observed = inputs[:, :linear.shape[1], column] + center
            bias = ((observed @ kernel) * observed).sum(dim=1)
            if not with_sd:
                return bias, None
            # First-order SD using observed amplitudes for the unknown clean amplitudes.
            projected = (gradient @ linear) * observed
            sd = 2 * ((projected @ covariance) * projected).sum(dim=1).clamp_min(0).sqrt()
            return bias, sd

        return moments

    return for_level


def policy_predictor(model, policy, geometry, noise_level, gap_threshold, boundary_z, discharge_scale,
                     *, multiplicative_moments=None):
    variance = noise_level**2

    def predict(inputs, static, feedback_count):
        flat = inputs.flatten(start_dim=1)
        simple = model.simple_expert(inputs, static)
        complex_value = model.complex_expert(inputs, static)
        if policy in ("hard", "fixed_soft"):
            weight = model.router.complex_weight(flat, hard=policy == "hard")
        else:
            gradient = model.router.morse_gradient(flat)
            with_sd = policy == "selective_blend"
            if multiplicative_moments is not None:
                bias, sd = multiplicative_moments(inputs, gradient, feedback_count, with_sd)
            else:
                covariance, trace, trace_squared = geometry[feedback_count]
                bias = variance * trace
                if with_sd:
                    # Plug-in SD of the squared score under Gaussian sensor noise.
                    squared_trace = variance**2 * trace_squared
                    quadratic = variance * ((gradient @ covariance) * gradient).sum(dim=1)
                    sd = (2 * squared_trace + 4 * (quadratic - squared_trace).clamp_min(0)).sqrt()
            margin = gradient.square().sum(dim=1) - bias - model.router.threshold.square()
            weight = (margin >= 0).to(inputs.dtype)
            if with_sd:
                gap = (model._positive_discharge(complex_value) - model._positive_discharge(simple))
                gap = gap.abs().squeeze(-1) * discharge_scale
                blend = (sd > 0) & (margin.abs() <= boundary_z * sd) & (gap > gap_threshold)
                probability = .5 * (1 + torch.erf(margin / (math.sqrt(2) * sd.clamp_min(1e-8))))
                weight = torch.where(blend, probability, weight)
        discharge = model._positive_discharge(torch.lerp(simple, complex_value, weight[:, None]))
        return HydrologyRoutedOutput(discharge, weight, simple, complex_value)

    return predict


def validation_gap(model, data, config, device, quantile):
    starts = [block[0] for block in _rolling_issue_blocks(
        data.validation, data.target_basins, config.forecast.horizon_days)]
    if not starts:
        raise ValueError("Validation has no forecast issues for expert-disagreement calibration")
    gaps = []
    size = config.hyperparameters.batch_size
    for first in range(0, len(starts), size):
        batch = starts[first:first + size]
        inputs, static = data.validation.inputs[batch].to(device), data.validation.static_inputs[batch].to(device)
        low = model._positive_discharge(model.simple_expert(inputs, static))
        high = model._positive_discharge(model.complex_expert(inputs, static))
        gaps.append((high - low).abs().flatten().cpu())
    threshold = torch.quantile(torch.cat(gaps), quantile) * data.discharge_scale.cpu()
    return float(threshold), len(starts)


def forecast_key(row):
    return row.basin_id, row.issue_date, row.target_date, row.lead_day


def score_rows(rows, clean):
    if not rows or [forecast_key(row) for row in rows] != [forecast_key(row) for row in clean]:
        raise RuntimeError("Forecast policies did not produce the same evaluated windows")
    pairs_by_lead = {"all": list(zip(rows, clean))}
    for pair in pairs_by_lead["all"]:
        pairs_by_lead.setdefault(str(pair[0].lead_day), []).append(pair)
    output = {}
    for lead, pairs in pairs_by_lead.items():
        selected = [row for row, _ in pairs]
        by_basin = {}
        for row in selected:
            by_basin.setdefault(row.basin_id, []).append(row)
        output[lead] = {
            "forecast_count": len(selected),
            "basin_kge": {basin: prediction_metrics(values)["kge"] for basin, values in by_basin.items()},
            "pooled_kge": prediction_metrics(selected)["kge"],
            "mean_mamba_weight": float(np.mean([row.complex_weight for row in selected])),
            "blended_fraction": float(np.mean([0 < row.complex_weight < 1 for row in selected])),
            "route_flip_fraction_vs_clean_hard": float(np.mean([
                (row.complex_weight >= .5) != (reference.complex_weight >= .5) for row, reference in pairs
            ])),
        }
    return output


def aggregate_scores(draws, reference_draws):
    summaries = {}
    for lead in draws[0]:
        scores = [draw[lead] for draw in draws]
        basins = sorted(scores[0]["basin_kge"])
        if any(sorted(score["basin_kge"]) != basins for score in scores):
            raise RuntimeError("Forecasts differ in catchment coverage across noise draws")
        a = np.mean([[score["basin_kge"][b] for b in basins] for score in scores], axis=0)
        hard = np.mean([[draw[lead]["basin_kge"][b] for b in basins] for draw in reference_draws], axis=0)
        result = {key: float(np.mean([score[key] for score in scores])) for key in (
            "pooled_kge", "mean_mamba_weight", "blended_fraction", "route_flip_fraction_vs_clean_hard",
        )}
        result.update({"median_basin_kge": float(np.median(a)), "basin_count": len(basins),
                       "forecast_count_per_draw": scores[0]["forecast_count"],
                       "delta_median_basin_kge_vs_hard": float(np.median(a) - np.median(hard))})
        if len(basins) > 1:
            samples = np.random.default_rng(278).integers(0, len(basins), (2000, len(basins)))
            differences = np.median(a[samples], axis=1) - np.median(hard[samples], axis=1)
            result["paired_basin_ci95"] = np.quantile(differences, [.025, .975]).tolist()
        summaries[lead] = result
    return summaries


@torch.inference_mode()
def evaluate(model, data, config, device, seed, settings):
    discharge_scale = float(data.discharge_scale)
    gap, validation_count = validation_gap(model, data, config, device, settings["disagreement_quantile"])
    rho = settings["noise_rho"]
    features = settings["noise_features"]
    horizon = config.forecast.horizon_days
    multiplicative_feature = MULTIPLICATIVE_FEATURE.get(settings["noise_type"])
    geometry = None
    lognormal = None
    reference_rms = None
    feature_indices = {name: data.feature_names.index(name) for name in features}
    if multiplicative_feature:
        reference_rms = multiplicative_reference_rms(data, multiplicative_feature)
        lognormal = multiplicative_geometry(model, data, horizon, multiplicative_feature, rho, device)
    else:
        geometry = noise_geometry(model, data.feature_names, config.hyperparameters.sequence_length,
                                  horizon, features, device, data.test.inputs.dtype, rho=rho)

    def replay(split_data, policy, level, moments=None):
        predictor = policy_predictor(model, policy, geometry, level, gap, settings["boundary_z"], discharge_scale,
                                     multiplicative_moments=moments)
        return _rolling_test_predictions(model, split_data, config, seed, device, stacking_weight=None,
                                         ood_detector=None, compute_physics=False, batch_predictor=predictor)

    clean = replay(data, "hard", 0.)
    levels = []
    for level in settings["noise_levels"]:
        draws = {policy: [] for policy in POLICIES}
        observed_noise = []
        cv = level / reference_rms if lognormal else None
        log_sd = math.sqrt(math.log1p(cv**2)) if cv is not None else None
        moments = lognormal(log_sd) if lognormal and level else None
        noise_seeds = settings["noise_seeds"] if level else (None,)
        for noise_seed in noise_seeds:
            split_data = data if noise_seed is None else perturb(data, level, noise_seed, features, rho=rho, log_sd=log_sd)
            observed_noise.append({name: float((split_data.test.inputs[..., col] - data.test.inputs[..., col])
                                                .square().mean().sqrt()) for name, col in feature_indices.items()})
            hard = clean if level == 0 else replay(split_data, "hard", level)
            hard_scores = score_rows(hard, clean)
            draws["hard"].append(hard_scores)
            for policy in POLICIES[1:]:
                if policy != "fixed_soft" and (level == 0 or (geometry is not None and geometry[0][1] == 0)):
                    scores = hard_scores
                else:
                    scores = score_rows(replay(split_data, policy, level, moments), clean)
                draws[policy].append(scores)
            print(f"Evaluated noise {level:g}, draw {noise_seed}", flush=True)
        levels.append({
            "noise_level": level, "noise_seeds": list(noise_seeds),
            "multiplicative_error_cv": cv,
            "realized_standardized_rms_by_feature_and_draw": observed_noise,
            "summary": {policy: aggregate_scores(scores, draws["hard"]) for policy, scores in draws.items()},
            "by_draw": draws,
        })
    return {"validation_issues": validation_count, "disagreement_cutoff_mm_day": gap,
            "morse_threshold": float(model.router.threshold), "levels": levels,
            "unit_noise_squared_score_bias_by_lead": [item[1] for item in geometry] if geometry is not None else None,
            "multiplicative_training_reference_rms_standardized": reference_rms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="?", choices=ARCHITECTURES, help="Omit to run all three Mamba–RBF pairs")
    parser.add_argument("--config", type=Path, help="Use an archived regional config as the training template")
    parser.add_argument("--data-root", type=Path, help="CAMELS-CH dataset root")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--threads", type=int, help="Torch CPU threads")
    parser.add_argument("--noise-levels", nargs="+", type=float, default=NOISE_LEVELS,
                        help="Target RMS per perturbed feature, in training-standardized units")
    parser.add_argument("--noise-seeds", nargs="+", type=int, default=(0,), help="Independent test noise draws")
    parser.add_argument("--noise-type", choices=tuple(NOISE_DEFAULT_RHO), default="gaussian",
                        help="IID additive, AR(1) additive, or one-channel mean-preserving multiplicative noise")
    parser.add_argument("--noise-rho", type=float, help="Override the latent lag-one correlation for structured noise")
    parser.add_argument("--noise-features", nargs="+", help="Perturb only these features in the standardized input")
    parser.add_argument("--disagreement-quantile", type=float, default=.75)
    parser.add_argument("--boundary-z", type=float, default=1., help="Maximum absolute standardized margin to blend")
    parser.add_argument("--checkpoint", type=Path, help="Explicit checkpoint, including the archived raw Mamba state dict")
    parser.add_argument("--eval-only", action="store_true", help="Require checkpoints and skip training")
    parser.add_argument("--plan-only", action="store_true", help="Print the run setup without loading data or training")
    args = parser.parse_args()
    if args.checkpoint and args.model is None:
        parser.error("--checkpoint requires one explicit --model")
    if not args.config and not args.data_root:
        parser.error("Pass --data-root or a saved --config containing the data path")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    if any(not math.isfinite(level) or level < 0 for level in args.noise_levels):
        parser.error("Noise levels must be finite and nonnegative")
    if args.noise_rho is not None and (not 0 <= args.noise_rho < 1 or (args.noise_type == "gaussian" and args.noise_rho)):
        parser.error("Use --noise-rho in [0, 1) with structured noise. The gaussian baseline is independent")
    if any(seed < 0 or seed + 300007 >= 2**64 for seed in args.noise_seeds):
        parser.error("Noise seeds must be nonnegative and fit PyTorch's seed range")
    if not 0 <= args.disagreement_quantile <= 1 or not math.isfinite(args.boundary_z) or args.boundary_z <= 0:
        parser.error("Use a quantile in [0, 1] and a finite positive --boundary-z")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


def run(args):
    base = (config_from_mapping(json.loads(args.config.read_text()), data_root=args.data_root)
            if args.config else archived_config(args.data_root))
    if (base.strategy.approach != "hard_routing" or base.hyperparameters.complexity_method != "morse"
            or base.forecast.mode != "rolling" or base.model.simple_expert != "rbf"
            or base.physics.name != "linear_reservoir" or base.benchmark.mode != "none"):
        raise ValueError("Use a CAMELS-CH hard Morse-routed Mamba/RBF rolling config with linear-reservoir physics")
    base = replace(base, hyperparameters=replace(base.hyperparameters, device=args.device, routing_budget_loss_pct=None))
    arches = (args.model,) if args.model else ARCHITECTURES
    configs = [replace(base, model=replace(base.model, complex_expert=arch)) for arch in arches]
    for config in configs:
        config.validate()
    seeds = base.hyperparameters.seeds
    if args.checkpoint and len(seeds) != 1:
        raise ValueError("An explicit checkpoint requires one training seed in the configuration")
    noise_features = args.noise_features
    multiplicative_feature = MULTIPLICATIVE_FEATURE.get(args.noise_type)
    if multiplicative_feature:
        if noise_features is not None and noise_features != [multiplicative_feature]:
            raise ValueError(f"{args.noise_type} perturbs only {multiplicative_feature}")
        noise_features = [multiplicative_feature]
    rho = NOISE_DEFAULT_RHO[args.noise_type] if args.noise_rho is None else args.noise_rho
    settings = {"noise_levels": sorted({0., *args.noise_levels}), "noise_seeds": sorted(set(args.noise_seeds)),
                "noise_type": args.noise_type, "noise_rho": rho,
                "noise_features": noise_features, "disagreement_quantile": args.disagreement_quantile,
                "boundary_z": args.boundary_z}
    if args.plan_only:
        print(json.dumps(json_safe({"configs": [asdict(config) for config in configs], "evaluation": settings,
                                    "checkpoint_root": args.output_dir, "import_checkpoint": args.checkpoint,
                                    "eval_only": args.eval_only}), indent=2, allow_nan=False))
        return
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    checkpoint_paths = {(arch, seed): args.checkpoint or args.output_dir / arch / f"trained_seed_{seed}.pt"
                        for arch in arches for seed in seeds}
    if args.eval_only or args.checkpoint:
        missing = [str(path) for path in checkpoint_paths.values() if not path.is_file()]
        if missing:
            raise ValueError("Missing checkpoints: " + ", ".join(missing))
    _, data, _, _ = prepare_regional_data(configs[0])
    if data.skipped_basins:
        raise ValueError(f"The configured cohort is incomplete: {data.skipped_basins}")
    available = default_noise_features(data.feature_names)
    chosen = tuple(noise_features or available)
    if set(chosen) - set(available) or len(set(chosen)) != len(chosen):
        raise ValueError(f"Choose distinct noise features from {available}")
    settings["noise_features"] = [name for name in available if name in chosen]
    data_digest = training_data_digest(data)
    for config in configs:
        arch = config.model.complex_expert
        for seed in seeds:
            checkpoint = checkpoint_paths[arch, seed]
            started = time.perf_counter()
            model, trained = load_or_train(config, data, device, seed, training_contract(config, seed, data_digest),
                                           checkpoint, external=bool(args.checkpoint), eval_only=args.eval_only)
            setup_seconds = time.perf_counter() - started
            checkpoint_id = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            started = time.perf_counter()
            result = evaluate(model, data, config, device, seed, settings)
            metadata = {"format_version": 2, "settings": settings, "checkpoint_sha256": checkpoint_id,
                        "rolling_observations": "issue_day_persistence",
                        "forecast": asdict(config.forecast), "test_dates": asdict(config.dates.test),
                        "test_basins": data.target_basins}
            key = hashlib.sha256(json.dumps(json_safe(metadata), sort_keys=True).encode()).hexdigest()[:12]
            directory = args.output_dir / arch / f"seed_{seed}" / key
            directory.mkdir(parents=True, exist_ok=True)
            report = {**metadata, **result, "model": arch, "simple_expert": "rbf", "seed": seed,
                      "checkpoint": str(checkpoint.resolve()), "trained_this_run": trained, "device": str(device),
                      "setup_or_training_seconds": setup_seconds, "evaluation_seconds": time.perf_counter() - started,
                      "noise_level_units": "Expected RMS in training-standardized units per perturbed feature. "
                                           "Multiplicative RMS is matched on training-reference amplitudes.",
                      "primary_metric": "median of catchment KGE averaged over the requested noise draws"}
            (directory / "report.json").write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
            header = f"{'noise':>7s} {'policy':>17s} {'median KGE':>12s} {'ΔKGE vs hard':>13s} {'flips':>9s} {'blended':>9s}"
            print(f"\n{arch} + RBF, seed {seed}, {args.noise_type} noise (rho={rho:g})\n{header}")
            for level in report["levels"]:
                for policy, scopes in level["summary"].items():
                    score = scopes["all"]
                    print(f"{level['noise_level']:7.2f} {policy:>17s} {score['median_basin_kge']:12.4f} "
                          f"{score['delta_median_basin_kge_vs_hard']:+13.4f} "
                          f"{score['route_flip_fraction_vs_clean_hard']:9.2%} {score['blended_fraction']:9.2%}")
            print(f"Report {directory / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
