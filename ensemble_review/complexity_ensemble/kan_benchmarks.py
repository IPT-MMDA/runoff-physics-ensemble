"""Independent, daily rainfall–runoff benchmarks for the KAN experiment.

HBV uses the lumped HBV-light structure of Seibert & Vis (2012),
https://doi.org/10.5194/hess-16-3315-2012 . GR4J follows Perrin et al.
(2003), https://doi.org/10.1016/S0022-1694(03)00225-7 , with the original
two-parameter CemaNeige snow routine (Valéry et al., 2014). Single-layer
CemaNeige uses the mean-temperature USACE snow fraction, as documented by
airGR: https://hydrogr.github.io/airGR/ . These are independent NumPy
implementations of the published equations, not wrappers of HBV-light/airGR.

Local-only controls fit all coefficients per target. Transfer variants calibrate
source donors, select a transfer rule on source-validation basins, and freeze
the transferred coefficients or adapt only three within source-derived bounds.
Only the supplied training mask enters each calibration objective. Weather advances all states, including
unlabelled days; no discharge is assimilated. The KAN diversion switch does
not change these established structures.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import torch


LOCAL_BENCHMARK_MODELS = ("hbv_target_target", "gr4j_cemaneige_target_target", "climatology_target_target")
TRANSFER_BENCHMARK_MODELS = tuple(f"{model}_source_{variant}" for model in ("hbv", "gr4j_cemaneige")
                                  for variant in ("target", "tuned"))
BENCHMARK_MODELS = (*LOCAL_BENCHMARK_MODELS, *TRANSFER_BENCHMARK_MODELS)
BENCHMARK_LABELS = {
    "hbv_target_target": "HBV · local-only masked calibration",
    "gr4j_cemaneige_target_target": "GR4J + CemaNeige · local-only masked calibration",
    "climatology_target_target": "Seasonal climatology · local-only monthly means",
    "hbv_source_target": "HBV · source → target · frozen",
    "hbv_source_tuned": "HBV · source → target · limited adaptation",
    "gr4j_cemaneige_source_target": "GR4J + CemaNeige · source → target · frozen",
    "gr4j_cemaneige_source_tuned": "GR4J + CemaNeige · source → target · limited adaptation",
}
ADAPTABLE_PARAMETERS = {"hbv": ("FC", "CFMAX", "K1"), "gr4j_cemaneige": ("X1", "X3", "Kf")}

# name, lower bound, upper bound, starting value, logarithmic search
HBV_PARAMETERS = (
    ("TT", -2., 2., 0., False), ("CFMAX", .5, 10., 3., True),
    ("SFCF", .5, 1.5, 1., False), ("CFR", 0., .1, .05, False),
    ("CWH", 0., .2, .1, False), ("FC", 30., 1500., 250., True),
    ("LP", .2, 1., .7, False), ("BETA", 1., 6., 2., False),
    ("PERC", .01, 10., 1., True), ("UZL", 0., 100., 20., False),
    ("K0", .05, .9, .3, True), ("K1", .005, .3, .05, True),
    ("K2", .0001, .1, .01, True), ("MAXBAS", 1., 7., 2.5, False),
)
GR4J_PARAMETERS = (
    ("X1", 10., 3000., 350., True), ("X2", -20., 20., 0., False),
    ("X3", 1., 1000., 90., True), ("X4", .5, 10., 1.7, True),
    ("CTG", 0., .999, .5, False), ("Kf", .5, 10., 3., True),
)


def parameter_specs(method):
    if method == "hbv_target_target":
        return HBV_PARAMETERS
    if method == "gr4j_cemaneige_target_target":
        return GR4J_PARAMETERS
    raise ValueError(f"Unknown conceptual benchmark: {method}")


def _physical(normalized, specs):
    values = np.asarray(normalized, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    out = []
    for v, (_, low, high, _, logarithmic) in zip(values, specs):
        out.append(np.exp(np.log(low) + v * np.log(high / low)) if logarithmic else low + v * (high - low))
    return np.asarray(out)


def triangular_weights(maxbas):
    """Daily integrals of HBV's symmetric triangular routing kernel."""
    t = np.arange(8.)[:, None] / np.asarray(maxbas)[None, :]
    cdf = np.where(t < .5, 2 * t ** 2, 1 - 2 * (1 - t) ** 2)
    cdf = np.where(t >= 1, 1., cdf)
    return np.diff(cdf, axis=0)


def gr4j_weights(x4):
    t = np.arange(21.)[:, None] / np.asarray(x4)[None, :]
    s1 = np.minimum(t, 1.) ** 2.5
    s2 = np.where(t <= 1, .5 * np.minimum(t, 1.) ** 2.5,
                  1 - .5 * np.maximum(2 - t, 0.) ** 2.5)
    return np.diff(s1, axis=0), np.diff(s2, axis=0)


def _route(queue, weights, inflow):
    queue += weights * inflow
    flow = queue[0].copy()
    queue[:-1] = queue[1:]
    queue[-1] = 0.
    return flow


def simulate_hbv(forcing, parameters, token=None):
    """Return (days, population) runoff; all stores start empty before warm-up."""
    from .kan_case_study import _check_cancel
    tt, cfmax, scf, cfr, cwh, fc, lp, beta, perc, uzl, k0, k1, k2, maxbas = parameters
    snow, snow_water, soil, upper, lower = [np.zeros_like(tt) for _ in range(5)]
    weights = triangular_weights(maxbas)
    queue = np.zeros_like(weights)
    output = np.empty((len(forcing), len(tt)))
    for i, (precip, temp, pet) in enumerate(forcing):
        if i % 64 == 0:
            _check_cancel(token)
        snowfall = np.where(temp < tt, precip * scf, 0.)
        rainfall = np.where(temp < tt, 0., precip)
        snow += snowfall
        melt = np.minimum(snow, cfmax * np.maximum(temp - tt, 0.))
        snow -= melt
        snow_water += rainfall + melt
        freeze = np.minimum(snow_water, cfr * cfmax * np.maximum(tt - temp, 0.))
        snow += freeze
        snow_water -= freeze
        liquid = np.maximum(snow_water - cwh * snow, 0.)
        snow_water -= liquid
        recharge = liquid * (soil / fc) ** beta
        soil += liquid - recharge
        recharge += np.maximum(soil - fc, 0.)
        soil = np.minimum(soil, fc)
        soil -= np.minimum(soil, pet * np.minimum(soil / (lp * fc), 1.))
        upper += recharge
        percolation = np.minimum(upper, perc)
        upper -= percolation
        lower += percolation
        q0 = np.minimum(upper, k0 * np.maximum(upper - uzl, 0.))
        upper -= q0
        q1 = k1 * upper
        upper -= q1
        q2 = k2 * lower
        lower -= q2
        output[i] = _route(queue, weights, q0 + q1 + q2)
    return output


def simulate_gr4j(forcing, parameters, snow_threshold, token=None, *, initial_stores=(0., 0.)):
    """Original GR4J plus original, non-hysteretic, single-layer CemaNeige."""
    from .kan_case_study import _check_cancel
    x1, x2, x3, x4, ctg, kf = parameters
    snow, thermal, production, routing = [np.zeros_like(x1) for _ in range(4)]
    production += initial_stores[0]
    routing += initial_stores[1]
    w1, w2 = gr4j_weights(x4)
    queue1, queue2 = np.zeros_like(w1), np.zeros_like(w2)
    output = np.empty((len(forcing), len(x1)))
    for i, (precip, temp, pet) in enumerate(forcing):
        if i % 64 == 0:
            _check_cancel(token)
        solid = precip * np.clip((3. - temp) / 4., 0., 1.)
        snow += solid
        thermal = np.minimum(ctg * thermal + (1 - ctg) * temp, 0.)
        potential_melt = np.where(thermal == 0., np.minimum(snow, kf * max(temp, 0.)), 0.)
        melt = (.1 + .9 * np.minimum(snow / snow_threshold, 1.)) * potential_melt
        snow -= melt
        liquid = precip - solid + melt
        pn, en = np.maximum(liquid - pet, 0.), np.maximum(pet - liquid, 0.)
        ratio = production / x1
        wet, dry = np.tanh(pn / x1), np.tanh(en / x1)
        ps = x1 * (1 - ratio ** 2) * wet / (1 + ratio * wet)
        es = production * (2 - ratio) * dry / (1 + (1 - ratio) * dry)
        production += ps - es
        percolation = production * (1 - (1 + (production / (2.25 * x1)) ** 4) ** -.25)
        production -= percolation
        effective = pn - ps + percolation
        q9 = _route(queue1, w1, .9 * effective)
        q1 = _route(queue2, w2, .1 * effective)
        exchange = x2 * (routing / x3) ** 3.5
        routing = np.maximum(routing + q9 + exchange, 0.)
        qr = routing * (1 - (1 + (routing / x3) ** 4) ** -.25)
        routing -= qr
        output[i] = qr + np.maximum(q1 + exchange, 0.)
    return output


def fit_benchmark(method, item, mask, config, seed, token=None, progress=None, *,
                  initial_parameters=None, adjustable=None, radius=None):
    """Fit on permitted target labels only; return prediction and portable audit."""
    from .kan_case_study import _check_cancel
    _check_cancel(token)
    allowed = mask.detach().cpu().numpy().astype(bool)
    observed = item.observed.detach().cpu().numpy().astype(float)
    indices = np.flatnonzero(allowed)
    if len(indices) < 3 or not np.isfinite(observed[allowed]).all():
        raise ValueError("Benchmarks require at least three finite permitted training labels")
    common = {"training_scope": "target", "training_labels": len(indices),
              "training_first": item.dates[indices[0]].isoformat(),
              "training_last": item.dates[indices[-1]].isoformat(),
              "discharge_assimilation": False, "test_labels_used": False,
              "compute_device": "cpu", "diversion_enabled": False}
    if method == "climatology_target_target":
        months = np.array([d.month for d in item.dates])
        fallback = float(observed[allowed].mean())
        monthly = {str(m): float(observed[allowed & (months == m)].mean())
                   if np.any(allowed & (months == m)) else fallback for m in range(1, 13)}
        prediction = np.array([monthly[str(m)] for m in months])
        report = {**common, "parameters": monthly, "parameter_count": len(set(months[allowed])),
                  "missing_month_policy": "Mean of all permitted training labels",
                  "optimizer": "Monthly sample means", "converged": True}
    else:
        from scipy.optimize import differential_evolution
        specs = parameter_specs(method)
        forcing = item.forcing.detach().cpu().numpy().astype(float)
        # Annual snowfall climatology uses training-period weather, not test weather.
        climate = np.array([date.fromisoformat(config.train_start) <= d <= date.fromisoformat(config.train_end)
                            for d in item.dates])
        annual_solid = float((forcing[climate, 0] * np.clip((3 - forcing[climate, 1]) / 4, 0, 1)).mean() * 365.25)
        snow_threshold = max(.9 * annual_solid, 1e-6)

        initial = np.array([(np.log(default / low) / np.log(high / low) if logarithmic else
                             (default - low) / (high - low)) for _, low, high, default, logarithmic in specs])
        if initial_parameters is not None:
            initial = normalized_parameters(initial_parameters, specs)
        active = [i for i, spec in enumerate(specs) if adjustable is None or spec[0] in adjustable]
        frozen = [i for i in range(len(specs)) if i not in active]
        bounds = [(max(0., initial[i] - radius), min(1., initial[i] + radius))
                  if radius is not None else (0., 1.) for i in active]

        def simulate(values, weather):
            values = np.asarray(values)
            if values.ndim == 1:
                values = values[:, None]
            full = np.repeat(initial[:, None], values.shape[1], axis=1)
            full[active] = values
            parameters = _physical(full, specs)
            if initial_parameters is not None:
                for i in frozen:
                    parameters[i] = initial_parameters[specs[i][0]]
            return (simulate_hbv(weather, parameters, token) if method == "hbv_target_target" else
                    simulate_gr4j(weather, parameters, snow_threshold, token))

        trace = []
        last = indices[-1] + 1
        target = observed[allowed, None]
        variance = max(float(np.var(target)), .01)

        def objective(values):
            _check_cancel(token)
            prediction = simulate(values, forcing[:last])[indices]
            scores = np.mean((prediction - target) ** 2, axis=0) / variance
            return np.where(np.isfinite(scores), scores, 1e100)

        def callback(intermediate_result):
            trace.append(float(intermediate_result.fun))
            if progress:
                progress(len(trace), float(intermediate_result.fun))
            _check_cancel(token)

        fit = differential_evolution(objective, bounds, seed=seed,
            maxiter=config.benchmark_iterations, popsize=config.benchmark_population,
            x0=initial[active], vectorized=True, updating="deferred", polish=False, tol=.001,
            callback=callback)
        prediction = simulate(fit.x, forcing)[:, 0]
        final = initial.copy(); final[active] = fit.x
        physical = _physical(final, specs)[:, 0]
        if initial_parameters is not None:
            for i in frozen:
                physical[i] = initial_parameters[specs[i][0]]
        report = {**common, "parameters": dict(zip((s[0] for s in specs), physical.tolist())),
                  "parameter_count": len(active), "structural_parameter_count": len(specs),
                  "parameter_bounds": {s[0]: list(s[1:3]) for s in specs},
                  "optimizer": "Differential evolution", "objective": "Training MSE / training variance",
                  "training_nmse": float(fit.fun), "iterations": int(fit.nit),
                  "iteration_limit": config.benchmark_iterations, "population_multiplier": config.benchmark_population,
                  "converged": bool(fit.success), "optimizer_message": str(fit.message),
                  "trace": trace, "initial_states": "Empty stores and routing queues before forcing-only warm-up",
                  "snow_layers": 1, "glacier_melt": False,
                  "reference": ("https://doi.org/10.5194/hess-16-3315-2012" if method == "hbv_target_target" else
                                "https://hydrogr.github.io/airGR/"),
                  "implementation": "Independent NumPy implementation of the published lumped structure"}
        if initial_parameters is not None:
            report.update(initial_parameters=dict(initial_parameters),
                          adapted_parameters=[specs[i][0] for i in active],
                          frozen_parameters=[s[0] for i, s in enumerate(specs) if i not in active],
                          normalized_adaptation_radius=radius,
                          normalized_calibration_bounds={specs[i][0]: list(bound) for i, bound in zip(active, bounds)})
        if method == "gr4j_cemaneige_target_target":
            report.update(cemaneige_snow_threshold_mm=snow_threshold,
                          snow_fraction="USACE mean-temperature transition from -1 to +3 Celsius",
                          cemaneige_hysteresis=False)
    if not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError(f"Nonfinite or negative {method} simulation")
    return torch.from_numpy(prediction), report


def normalized_parameters(parameters, specs):
    return np.clip([np.log(parameters[name] / low) / np.log(high / low) if logarithmic else
                    (parameters[name] - low) / (high - low) for name, low, high, _, logarithmic in specs], 0., 1.)


def _snow_threshold(item, config):
    forcing = item.forcing.detach().cpu().numpy().astype(float)
    start, end = date.fromisoformat(config.train_start), date.fromisoformat(config.train_end)
    weather = forcing[[start <= d <= end for d in item.dates]]
    return max(.9 * float(np.mean(weather[:, 0] * np.clip((3 - weather[:, 1]) / 4, 0, 1))) * 365.25, 1e-6)


def _predict_parameters(model, item, parameters, config, token=None, end=None):
    specs = parameter_specs(model + "_target_target")
    values = np.array([parameters[s[0]] for s in specs])[:, None]
    weather = item.forcing.detach().cpu().numpy().astype(float)[:end]
    output = (simulate_hbv(weather, values, token) if model == "hbv" else
              simulate_gr4j(weather, values, _snow_threshold(item, config), token))
    return output[:, 0]


def _weather_descriptor(item, config):
    """Training-weather similarity only; no discharge or target test weather."""
    start, end = date.fromisoformat(config.train_start), date.fromisoformat(config.train_end)
    weather = item.forcing.detach().cpu().numpy()[[start <= d <= end for d in item.dates]].astype(float)
    return np.array([np.log1p(weather[:, 0].mean()), weather[:, 1].mean(),
                     np.log1p(weather[:, 2].mean()), (weather[:, 1] < 0).mean(),
                     (weather[:, 0] < .1).mean()])


def transferred_parameters(fitted, item, config):
    specs = parameter_specs(fitted["model"] + "_target_target")
    if fitted["strategy"] == "source_median":
        normalized = np.median([normalized_parameters(d["parameters"], specs) for d in fitted["donors"]], axis=0)
        values = _physical(normalized, specs)[:, 0]
        return dict(zip((s[0] for s in specs), values.tolist())), [d["basin_id"] for d in fitted["donors"]]
    descriptors = np.array([d["weather_descriptor"] for d in fitted["donors"]])
    scale = descriptors.std(axis=0)
    scale = np.where(scale > 1e-6, scale, np.inf)
    distance = np.mean(((_weather_descriptor(item, config) - descriptors) / scale) ** 2, axis=1)
    donor = fitted["donors"][int(np.argmin(distance))]
    return dict(donor["parameters"]), [donor["basin_id"]]


def _selection_mask(item, config):
    """Treat source-validation basins as pseudo-targets for adaptation selection."""
    from .kan_masking import monthly_week_dates
    allowed = item.train.detach().cpu().clone()
    if config.observation_policy == "monthly_week":
        dates = monthly_week_dates(d for d, keep in zip(item.dates, allowed.tolist()) if keep)
        allowed &= torch.tensor([d in dates for d in item.dates])
    else:
        indices = allowed.nonzero().flatten()
        allowed[:] = False
        allowed[indices[:min(config.observation_budgets)]] = True
    if int(allowed.sum()) < 3:
        raise ValueError("Transfer adaptation selection needs at least three permitted training observations in each source-validation basin")
    return allowed


def fit_source_transfer(model, data, config, seed, *, tune, token=None, progress=None):
    """Fit sources once; select transfer/adaptation only on source-validation basins."""
    from .kan_case_study import _check_cancel
    local_method = model + "_target_target"
    fitted = {"model": model, "donors": [], "strategy": "source_median",
              "source_validation_basins": list(config.validation_basins)}
    for index, basin in enumerate(config.source_basins):
        _check_cancel(token)
        _, report = fit_benchmark(local_method, data[basin], data[basin].train, config, seed, token,
            (lambda iteration, loss: progress(f"{model}: source {basin}, calibration {iteration}/{config.benchmark_iterations}")) if progress else None)
        fitted["donors"].append({"basin_id": basin, "weather_descriptor": _weather_descriptor(data[basin], config).tolist(),
                                 **report, "training_scope": "source"})
        if progress:
            progress(f"{model}: calibrated source {index + 1}/{len(config.source_basins)}")

    def validation_loss(item, prediction):
        mask = item.validation.detach().cpu().numpy().astype(bool)[:len(prediction)]
        observed = item.observed.detach().cpu().numpy()[:len(prediction)][mask].astype(float)
        return float(np.mean((prediction[mask] - observed) ** 2) / max(np.var(observed), .01))

    strategy_scores = {}
    for strategy in ("source_median", "nearest_weather_donor"):
        fitted["strategy"] = strategy
        losses = []
        for basin in config.validation_basins:
            _check_cancel(token)
            item = data[basin]
            params, _ = transferred_parameters(fitted, item, config)
            last = int(item.validation.nonzero()[-1]) + 1
            prediction = _predict_parameters(model, item, params, config, token, end=last)
            losses.append(validation_loss(item, prediction))
        strategy_scores[strategy] = float(np.mean(losses))
    fitted["strategy"] = min(strategy_scores, key=strategy_scores.get)
    fitted["strategy_validation_nmse"] = strategy_scores
    fitted["adaptable_parameters"] = list(ADAPTABLE_PARAMETERS[model])
    fitted["adaptation_radius"] = None
    if tune:
        selection_masks = {basin: _selection_mask(data[basin], config) for basin in config.validation_basins}
        fitted["adaptation_selection_training_dates"] = {
            basin: [d.isoformat() for d, keep in zip(data[basin].dates, mask.tolist()) if keep]
            for basin, mask in selection_masks.items()}
        radius_scores = {}
        for radius in (.05, .15, .30):
            losses = []
            for basin in config.validation_basins:
                _check_cancel(token)
                item = data[basin]
                params, _ = transferred_parameters(fitted, item, config)
                prediction, _ = fit_benchmark(local_method, item, selection_masks[basin], config,
                    seed, token,
                    (lambda iteration, loss: progress(f"{model}: source-validation {basin}, adaptation radius {radius}, calibration {iteration}/{config.benchmark_iterations}")) if progress else None,
                    initial_parameters=params, adjustable=ADAPTABLE_PARAMETERS[model], radius=radius)
                losses.append(validation_loss(item, prediction.numpy()))
            radius_scores[str(radius)] = float(np.mean(losses))
        best = min(radius_scores, key=radius_scores.get)
        fitted["adaptation_radius"] = float(best)
        fitted["adaptation_validation_nmse"] = radius_scores
        fitted["adaptation_selection_policy"] = ("Masked source-validation training observations for adaptation; source-validation period for scoring; "
            "monthly-week policy or smallest default first-N budget; equal basin NMSE. No target labels.")
    return fitted


def predict_transfer(method, fitted, item, mask, config, seed, token=None, progress=None):
    params, donors = transferred_parameters(fitted, item, config)
    tuned = method.endswith("_tuned")
    if tuned:
        prediction, report = fit_benchmark(fitted["model"] + "_target_target", item, mask, config, seed, token, progress,
            initial_parameters=params, adjustable=fitted["adaptable_parameters"], radius=fitted["adaptation_radius"])
    else:
        prediction = torch.from_numpy(_predict_parameters(fitted["model"], item, params, config, token))
        report = {"parameters": params, "initial_parameters": dict(params), "parameter_count": 0,
                  "adapted_parameters": [], "frozen_parameters": list(params), "training_labels": 0,
                  "training_first": None, "training_last": None, "optimizer": "Frozen source transfer",
                  "converged": True, "compute_device": "cpu", "diversion_enabled": False,
                  "discharge_assimilation": False, "test_labels_used": False}
        if fitted["model"] == "gr4j_cemaneige":
            report["cemaneige_snow_threshold_mm"] = _snow_threshold(item, config)
    report.update(training_scope="source_then_target" if tuned else "source", transfer_strategy=fitted["strategy"],
                  donor_basins=donors, source_training_basins=[d["basin_id"] for d in fitted["donors"]],
                  source_validation_basins=fitted["source_validation_basins"])
    return prediction, report
