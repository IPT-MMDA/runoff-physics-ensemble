"""Parameter bounds and NumPy reference simulations for HBV and GR4J–CemaNeige."""

import numpy as np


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


def simulate_hbv(forcing, parameters):
    """Return (days, population) runoff; all stores start empty before warm-up."""
    tt, cfmax, scf, cfr, cwh, fc, lp, beta, perc, uzl, k0, k1, k2, maxbas = parameters
    snow, snow_water, soil, upper, lower = [np.zeros_like(tt) for _ in range(5)]
    weights = triangular_weights(maxbas)
    queue = np.zeros_like(weights)
    output = np.empty((len(forcing), len(tt)))
    for i, (precip, temp, pet) in enumerate(forcing):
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


def simulate_gr4j(forcing, parameters, snow_threshold, *, initial_stores=(0., 0.)):
    """Original GR4J plus original, non-hysteretic, single-layer CemaNeige."""
    x1, x2, x3, x4, ctg, kf = parameters
    snow, thermal, production, routing = [np.zeros_like(x1) for _ in range(4)]
    production += initial_stores[0]
    routing += initial_stores[1]
    w1, w2 = gr4j_weights(x4)
    queue1, queue2 = np.zeros_like(w1), np.zeros_like(w2)
    output = np.empty((len(forcing), len(x1)))
    for i, (precip, temp, pet) in enumerate(forcing):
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
