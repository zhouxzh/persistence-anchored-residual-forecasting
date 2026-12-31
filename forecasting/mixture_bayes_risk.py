"""Gaussian component likelihoods and conditional means in the observed coordinates."""

import numpy as np
from scipy.special import softmax
from .change_mechanisms import H, J, RHO, EXPOSURES, AMPLITUDES

DECAY = 1 - RHO**H


def whiten(x, kind):
    if kind == "walk":
        return np.column_stack((x[:, 0] / np.sqrt(384), np.diff(x, axis=1)))
    z = np.column_stack((x[:, 0] * np.sqrt(1 - RHO**2), x[:, 1:] - RHO * x[:, :-1]))
    if kind == "variance":
        z[:, J >= -11] /= 3
    return z


class Observation:
    def __init__(self, x, rep, kind="ar"):
        self.kind = kind
        self.diff = rep == "differences"
        self.q = whiten(np.ones((1, len(J))), kind)[0]
        self.precision = self.q @ self.q
        self.z, self.last = self.project(x)
        jac = -np.log(384) / 2 if kind == "walk" else np.log(1 - RHO**2) / 2
        if kind == "variance":
            jac -= 12 * np.log(3)
        if self.diff:
            jac -= np.log(self.precision) / 2
        self.log_density = jac - 0.5 * (self.z**2).sum(1)
        self.base = -self.last[:, None] * DECAY

    def project(self, y):
        z = whiten(y, self.kind)
        shift = z @ self.q / self.precision if self.diff else np.zeros(len(y))
        return z - shift[:, None] * self.q, y[:, -1] - shift

    def trend(self, a, d):
        v, u = self.project(np.maximum(J + d, 0)[None, :])
        response = H + u[0] * DECAY
        return self.base + a * np.tanh(a * (self.z @ v.T)) * response

    def trend_table(self, amps, exposures, zero):
        params = [(a * s, d) for a in amps for d in exposures for s in [-1, 1]]
        weights = np.full(len(params), (1 - zero) / len(params))
        if zero:
            params.append((0, 0))
            weights = np.r_[weights, zero]
        b, k = np.asarray(params).T
        v, u = self.project(b[:, None] * np.maximum(J + k[:, None], 0))
        offset = b[:, None] * H + u[:, None] * DECAY
        return self.z @ v.T - 0.5 * (v * v).sum(1) + np.log(weights), offset

    def signed_truth(self, a, d, sign):
        _, u = self.project(np.maximum(J + d, 0)[None, :])
        return self.base + sign * a * (H + u[0] * DECAY)

    def posterior(self, amps, exposures, zero=0):
        scores, offset = self.trend_table(amps, exposures, zero)
        return self.base + softmax(scores, axis=1) @ offset


def mixture_means(x, rep, nodes=128):
    ar = Observation(x, rep)
    scores, offset = ar.trend_table(AMPLITUDES, EXPOSURES, 0.125)
    trend = ar.base + softmax(scores, axis=1) @ offset
    # Integrate each phase by a periodic trapezoid rule. Use sine/cosine
    # sufficient statistics so the likelihood only needs two projections.
    angles = np.arange(nodes) * 2 * np.pi / nodes
    basis = np.stack([np.cos(angles), np.sin(angles)])
    phases = np.array([[0], [np.pi / 2]])
    log_weights = [scores + np.log(0.4)]
    offsets = [offset]
    cases = [(0, 0, 0, 0.05)] + [
        (a, d, s * np.pi / 3, 0.35 / 28)
        for a in (1, 2)
        for d in EXPOSURES
        for s in (-1, 1)
    ]
    for size, d, shift, mass in cases:

        def wave(t):
            angle = 2 * np.pi * t / 48 + phases
            return 2 * np.sin(angle) + size * (t >= 1 - d) * np.sin(angle + shift)

        y = wave(J)
        z, last = ar.project(y)
        scaled = z.T @ basis
        log_weights.append(
            (ar.z @ z.T) @ basis - 0.5 * (scaled**2).sum(0) + np.log(mass / nodes)
        )
        offsets.append(basis.T @ (wave(H) - y[:, [-1]] + last[:, None] * DECAY))
    var = Observation(x, rep, "variance")
    walk = Observation(x, rep, "walk")
    logs = np.column_stack(
        log_weights
        + [
            np.full(len(x), np.log(0.05)),
            var.log_density - ar.log_density + np.log(0.05),
            walk.log_density - ar.log_density + np.log(0.1),
        ]
    )
    weights = softmax(logs, axis=1)
    full = (
        ar.base
        + weights[:, :-3] @ np.vstack(offsets)
        + weights[:, [-2]] * (var.base - ar.base)
        - weights[:, [-1]] * ar.base
    )
    return trend, full


def references(x, rep, a, d, nodes=128, complete=True):
    ar = Observation(x, rep)
    trend, full = mixture_means(x, rep, nodes)
    out = dict(known_grid=ar.trend(a, d), full_mixture=full)
    if complete:
        out.update(
            unknown_amplitude=ar.posterior(AMPLITUDES, [d]),
            unknown_exposure=ar.posterior([a], EXPOSURES),
            trend_only=trend,
        )
    return out
