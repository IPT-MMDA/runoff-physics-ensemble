"""Reproducible sensor noise and summaries across inference conditions."""
from dataclasses import replace
from datetime import timedelta
from math import isfinite, sqrt
from statistics import mean, median

import torch

from .hydrology_comparison import _metrics


METRICS = ("nse", "kge", "rmse_mm_day")
NOISE_DEFAULT_RHO = {"gaussian": 0., "ar1": .7, "rainfall-lognormal": .5, "discharge-lognormal": .9}
MULTIPLICATIVE_FEATURE = {"rainfall-lognormal": "precipitation", "discharge-lognormal": "previous_discharge"}


def default_noise_features(names):
    return tuple(name for name in names if name not in ("day_sin", "day_cos") and not name.endswith("_available"))


def noisy_test_data(data, level, seed, *, estimator=None, batch_size=64, temporal_correlation=0.):
    """One Gaussian draw per basin/day/feature, shared by overlapping windows.

    Levels are standard deviations in training-standardized units. Calendar,
    availability flags, static attributes, missing values and targets stay fixed.
    The same unit draws are scaled for each level, making comparisons paired.
    Optional stationary AR(1) errors keep the same marginal standard deviation.
    """
    if not 0 <= temporal_correlation < 1:
        raise ValueError("temporal_correlation must be in [0, 1)")
    if level == 0:
        return data
    split = data.test
    generator = torch.Generator().manual_seed(seed + 300007)
    names = data.feature_names
    mask = torch.tensor([name not in {"day_sin", "day_cos"}
                         and not name.endswith("_available") for name in names])
    inputs = split.inputs.clone()
    history = None if split.routing_inputs is None else split.routing_inputs.clone()
    for basin in sorted(set(split.basin_ids)):
        rows = [i for i, name in enumerate(split.basin_ids) if name == basin]
        length = max(inputs.shape[1], history.shape[1] if history is not None else 0)
        first = min(split.target_dates[i] for i in rows) - timedelta(days=length)
        last = max(split.target_dates[i] for i in rows)
        draws = torch.randn(((last - first).days, len(names)), generator=generator)
        if temporal_correlation:
            from scipy.signal import lfilter

            rho = temporal_correlation
            # The first draw already has the stationary marginal distribution.
            samples = draws.numpy()
            if len(samples) > 1:
                samples[1:], _ = lfilter([sqrt(1 - rho**2)], [1., -rho], samples[1:], axis=0,
                                        zi=rho * samples[:1])
        draws = draws * mask * level
        ends = torch.tensor([(split.target_dates[i] - first).days for i in rows])
        for values, original in ((inputs, split.inputs), (history, split.routing_inputs)):
            if values is None:
                continue
            days = ends[:, None] - torch.arange(values.shape[1], 0, -1)[None, :]
            delta = draws[days]
            for feature, name in enumerate(names):
                flag = name + "_available"
                if flag in names:
                    flag_index = names.index(flag)
                    available = (original[rows, :, flag_index] * data.feature_scale[flag_index]
                                 + data.feature_mean[flag_index]) > 0.5
                    delta[:, :, feature] *= available
            values[rows] += delta
    physical = split.physical_inputs + (inputs - split.inputs) * data.feature_scale
    features = split.routing_features
    if estimator is not None and history is not None:
        features = torch.cat([estimator.estimate(history[i:i + batch_size])
                              for i in range(0, len(history), batch_size)])
    return replace(data, test=replace(split, inputs=inputs, physical_inputs=physical,
                                     routing_inputs=history, routing_features=features))


def multiplicative_reference_rms(data, feature):
    column = data.feature_names.index(feature)
    train_values = data.train.physical_inputs[..., column]
    if (train_values < 0).any() or (data.test.physical_inputs[..., column] < 0).any():
        raise ValueError(f"Lognormal perturbations require nonnegative {feature}")
    reference_rms = float(train_values.square().mean().sqrt() / data.feature_scale[column])
    if not isfinite(reference_rms) or reference_rms <= 0:
        raise ValueError(f"Cannot calibrate multiplicative noise for {feature}")
    return reference_rms


def perturb(data, level, seed, features, *, rho=0., log_sd=None):
    if level == 0:
        return data
    noisy = noisy_test_data(data, level if log_sd is None else 1., seed, temporal_correlation=rho)
    if log_sd is not None:
        column = data.feature_names.index(features[0])
        latent = noisy.test.inputs[..., column] - data.test.inputs[..., column]
        # Mean-one factors preserve dry days and scale errors with the signal.
        physical = data.test.physical_inputs.clone()
        physical[..., column] *= torch.exp(log_sd * latent - .5 * log_sd**2)
        inputs = data.test.inputs.clone()
        inputs[..., column] = (physical[..., column] - data.feature_mean[column]) / data.feature_scale[column]
        return replace(data, test=replace(data.test, inputs=inputs, physical_inputs=physical))
    if set(features) == set(default_noise_features(data.feature_names)):
        return noisy
    mask = torch.tensor([name in features for name in data.feature_names])
    return replace(noisy, test=replace(noisy.test,
        inputs=torch.where(mask, noisy.test.inputs, data.test.inputs),
        physical_inputs=torch.where(mask, noisy.test.physical_inputs, data.test.physical_inputs),
    ))


def prediction_metrics(rows):
    if not rows:
        return {}
    nse, kge, rmse = _metrics(torch.tensor([r.predicted_mm_day for r in rows]),
                             torch.tensor([r.observed_mm_day for r in rows]))
    return {"nse": nse, "kge": kge, "rmse_mm_day": rmse}


def metric_scopes(rows):
    return {
        "aggregate": prediction_metrics(rows),
        "per_basin": {basin: prediction_metrics([r for r in rows if r.basin_id == basin])
                      for basin in sorted({r.basin_id for r in rows})},
        "by_lead_day": {str(lead): prediction_metrics([r for r in rows if r.lead_day == lead])
                        for lead in sorted({r.lead_day for r in rows})},
    }


def noise_evaluation(predictions, reference_level):
    levels = [{"noise_level": level, **metric_scopes(rows),
               "per_seed": {str(seed): metric_scopes([r for r in rows if r.seed == seed])
                            for seed in sorted({r.seed for r in rows})}}
              for level, rows in sorted(predictions.items())]

    def summarize(scopes):
        # Undefined metrics stay undefined, rather than silently dropping levels.
        return {stat: {key: reducer([scope[key] for scope in scopes])
                      if all(isfinite(scope[key]) for scope in scopes) else float("nan")
                      for key in METRICS}
                for stat, reducer in (("mean", mean), ("median", median))} if scopes and all(scopes) else {}

    return {
        "reference_level": reference_level,
        "distribution": "additive_gaussian",
        "units": "training_feature_standard_deviations",
        "aggregation": "equal_weight_across_noise_levels_after_pooling_seeds",
        "levels": levels,
        "summary": {
            "aggregate": summarize([row["aggregate"] for row in levels]),
            **{scope: {key: summarize([row[scope][key] for row in levels])
                       for key in (levels[0][scope] if levels else {})}
               for scope in ("per_basin", "by_lead_day")},
        },
    }
