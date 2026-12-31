"""Stationary AR backgrounds and change mechanisms at a common forecast origin."""

import numpy as np
from scipy.signal import lfilter

RHO = 0.55
HISTORY = 384
HORIZON = 24
TIME = np.arange(-383, 25)
H = np.arange(1, 25)
J = TIME[:HISTORY]
AMPLITUDES = (0.001, 0.01, 0.025, 0.05, 0.1, 0.5)
EXPOSURES = (0, 4, 8, 12, 24, 48, 96)
# Each tuple specifies representation, exposure. History length stays fixed.
DESIGNS = {
    "levels_then_differences": (("levels", 12), ("differences", 48), (0.01, 0.05, 0.5)),
    "differences_then_levels": (
        ("differences", 12),
        ("levels", 48),
        (0.001, 0.01, 0.05),
    ),
    "levels_only": (("levels", 4), ("levels", 48), (0.01, 0.05)),
}
INFORMATION = (
    "known_grid",
    "unknown_amplitude",
    "unknown_exposure",
    "trend_only",
    "full_mixture",
)


def parent_paths(rng, n, variance_change=False, *, rho=RHO, innovation_sd=1.0):
    # Exact stationary marginal at -383, independent of subsequent innovations.
    noise = rng.normal(scale=innovation_sd, size=(n, len(TIME)))
    noise[:, 0] /= np.sqrt(1 - rho**2)
    if variance_change:
        noise[:, TIME >= -11] *= 3
    return lfilter([1], [1, -rho], noise, axis=1)


def direction(rng, n):
    return rng.choice([-1.0, 1.0], (n, 1))


def split(paths):
    return paths[:, :HISTORY], paths[:, HISTORY:] - paths[:, [HISTORY - 1]]


def paired_trend(background, sign, a, d):
    return (
        background[:, :HISTORY] + a * sign * np.maximum(J + d, 0),
        split(background)[1] + a * sign * H,
    )


def training_sample(rng, n, info, a=None, d=None):
    background = parent_paths(rng, n)
    amp = (
        rng.choice(AMPLITUDES, (n, 1)) if a is None else np.full((n, 1), a, dtype=float)
    )
    exposure = rng.choice(EXPOSURES, (n, 1)) if d is None else np.full((n, 1), d)
    if info in ("trend_only", "full_mixture"):
        amp[rng.random(n) < 0.125] = 0
    if info == "shared_grid":
        amp = np.exp(rng.uniform(np.log(0.001), np.log(0.5), (n, 1)))
        exposure = rng.choice([4, 12, 48], (n, 1))
    paths = background + direction(rng, n) * amp * np.maximum(TIME + exposure, 0)
    if info == "full_mixture":
        group = rng.choice(6, n, p=[0.4, 0.4, 0.05, 0.05, 0.05, 0.05])
        for k in range(1, 6):
            mask = group == k
            count = int(mask.sum())
            if k == 1:
                phase = 2 * np.pi * TIME / 48 + rng.uniform(0, 2 * np.pi, (count, 1))
                shift = direction(rng, count) * np.pi / 3
                size = rng.choice([1.0, 2.0], (count, 1))
                size[rng.random(count) < 0.125] = 0
                paths[mask] = (
                    background[mask]
                    + 2 * np.sin(phase)
                    + size * (TIME >= 1 - exposure[mask]) * np.sin(phase + shift)
                )
            elif k in (2, 3):
                increments = rng.normal(size=(count, len(TIME)))
                increments[:, 0] *= np.sqrt(384)
                paths[mask] = increments.cumsum(1)
                if k == 3:
                    paths[mask] += (
                        direction(rng, count)
                        * 5
                        * (TIME >= rng.integers(1, 25, (count, 1)))
                    )
            elif k == 4:
                paths[mask] = parent_paths(rng, count, True)
            else:
                paths[mask] = background[mask]
    context = (
        np.column_stack((amp[:, 0], exposure[:, 0])) if info == "shared_grid" else None
    )
    return (*split(paths), context)


def observed(x, representation):
    if representation == "levels":
        return x
    if representation == "differences":
        return np.diff(x, axis=1)
    raise ValueError(representation)
