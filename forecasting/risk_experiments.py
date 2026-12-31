"""Numerical reference experiments. No learned model or test-set tuning."""

import numpy as np
from scipy.integrate import quad
from scipy.special import softmax
import pandas as pd
from .change_mechanisms import (
    J,
    H,
    RHO,
    DESIGNS,
    AMPLITUDES,
    parent_paths,
    direction,
    paired_trend,
)
from .mixture_bayes_risk import Observation, DECAY, references, mixture_means


def mean_square(y):
    return (y * y).mean(-1)


def amplitude_grid(count):
    return sorted(set(AMPLITUDES).union(np.geomspace(0.001, 0.5, count).tolist()))


def comparison_grid(count):
    for name, (left, right, anchors) in DESIGNS.items():
        for a in amplitude_grid(count):
            yield name, left, right, a, a in anchors


def design_parameters(rep, d):
    obs = Observation(np.zeros((1, len(J))), rep)
    v, u = obs.project(np.maximum(J + d, 0)[None, :])
    response = H + u[0] * DECAY
    background = np.mean((1 - RHO ** (2 * H)) / (1 - RHO**2))
    if obs.diff:
        background += mean_square(DECAY) / obs.precision
    return np.sum(v * v), mean_square(response), background


def covariance_check(rep, d):
    # Independent joint covariance of observed background and future residual.
    time = np.r_[J, H]
    cov = RHO ** np.abs(time[:, None] - time) / (1 - RHO**2)
    mat = np.eye(len(time))
    X = mat[: len(J)]
    if rep == "differences":
        X = np.diff(X, axis=0)
    residual = mat[-len(H) :] - mat[len(J) - 1]
    q = X @ np.maximum(time + d, 0)
    history = X @ cov @ X.T
    cross = residual @ cov @ X.T
    regression = np.linalg.solve(history, cross.T).T
    return (
        q @ np.linalg.solve(history, q),
        mean_square(H - regression @ q),
        np.trace(residual @ cov @ residual.T - regression @ cross.T) / len(H),
    )


def binary_mmse(t):
    # Even form of the binary Gaussian MMSE.
    if t > 1500:
        return 0.0
    return (
        np.exp(-t / 2)
        * quad(
            lambda x: np.exp(-x * x / 2) / np.cosh(np.sqrt(t) * x), 0, 15, epsabs=1e-13
        )[0]
        * np.sqrt(2 / np.pi)
    )


def known_risk(a, rep, d):
    k, w, c = design_parameters(rep, d)
    return c + w * a * a * binary_mmse(k * a * a)


def boundary_risk(background, sign, a, rep, d):
    """Importance sampling under zero observed trend, targeting the signed truth.

    With log likelihood ratio l = log p(+b)/p(0), the log odds
    against the mirror are 2*(l + K*a*a/2). Evaluate in log space.
    """
    k, w, c = design_parameters(rep, d)
    neutral = Observation(background[:, : len(J)], rep)
    slope, offset = neutral.project(np.maximum(J + d, 0)[None, :])
    score = a * sign[:, 0] * (neutral.z @ slope[0])
    response = H + offset[0] * DECAY
    np.testing.assert_allclose(
        neutral.trend(a, d) - neutral.base,
        a * sign * np.tanh(score[:, None]) * response,
        rtol=1e-10,
        atol=1e-10,
    )
    log_weight = score - 0.5 * k * a * a
    return c + 4 * w * a * a * np.exp(log_weight - 2 * np.logaddexp(0.0, 2 * score))


def risk_experiment(folder, config, rng, heartbeat):
    paths = config["oracle_paths"]
    grid = config["grid_size"]
    nodes = config["phase_nodes"]
    background = parent_paths(rng, paths)
    sign = direction(rng, paths)
    rows = []
    for rep, d in sorted({x for t in DESIGNS.values() for x in t[:2]}):
        np.testing.assert_allclose(
            design_parameters(rep, d), covariance_check(rep, d), atol=1e-9, rtol=1e-10
        )
    for design, left, right, a, key in comparison_grid(grid):
        heartbeat()
        side = []
        for rep, d in (left, right):
            x, y = paired_trend(background, sign, a, d)
            k, w, c = design_parameters(rep, d)
            exact = known_risk(a, rep, d)
            trials = []
            for start in range(0, paths, config["oracle_batch"]):
                index = slice(start, start + config["oracle_batch"])
                xx = x[index]
                ref = references(xx, rep, a, d, nodes)
                truth = Observation(xx, rep).signed_truth(a, d, sign[index])
                trials.append(
                    {
                        name: c + mean_square(value - truth)
                        for name, value in ref.items()
                    }
                )
            losses = {
                name: np.concatenate([v[name] for v in trials]) for name in trials[0]
            }
            # Convergence audit on the same fixed subset at twice the resolution.
            num = min(paths, 128)
            phase_change = np.max(
                np.abs(
                    mixture_means(x[:num], rep, nodes)[1]
                    - mixture_means(x[:num], rep, 2 * nodes)[1]
                )
            )
            if (
                not np.isfinite(phase_change)
                or phase_change > config["phase_tolerance"]
            ):
                raise ValueError(("phase convergence", rep, d, a, phase_change))
            side.append((losses, exact, phase_change, k, w, c))
        l, r = side
        exact = l[1] - r[1]
        boundary = boundary_risk(background, sign, a, *left) - boundary_risk(
            background, sign, a, *right
        )
        boundary_error = boundary.std(ddof=1) / np.sqrt(paths)
        if abs(boundary.mean() - exact) > max(0.005, 8 * boundary_error):
            raise ValueError(
                ("boundary sampling discrepancy", design, a, boundary.mean(), exact)
            )
        if key:
            wanted = {
                "levels_then_differences": (-1, 1, -1),
                "differences_then_levels": (1, -1, 1),
                "levels_only": (-1, 1),
            }
            if wanted[design][DESIGNS[design][2].index(a)] * exact <= 0:
                raise ValueError("known-grid sign mismatch")
        diffs = {key_: l[0][key_] - r[0][key_] for key_ in l[0]}
        diffs.update(
            amplitude_effect=diffs["unknown_amplitude"] - diffs["known_grid"],
            exposure_effect=diffs["unknown_exposure"] - diffs["known_grid"],
            interaction=diffs["trend_only"]
            - diffs["unknown_amplitude"]
            - diffs["unknown_exposure"]
            + diffs["known_grid"],
            mechanism_effect=diffs["full_mixture"] - diffs["trend_only"],
        )
        for name, values in diffs.items():
            rows.append(
                dict(
                    design=design,
                    amplitude=a,
                    anchor=key,
                    information=name,
                    risk_difference=values.mean(),
                    mcse=values.std(ddof=1) / np.sqrt(paths),
                    known_exact=exact,
                    known_boundary_estimate=boundary.mean(),
                    known_boundary_mcse=boundary_error,
                    ordinary_grid_alert=abs(diffs["known_grid"].mean() - exact)
                    > max(0.005, 8 * diffs["known_grid"].std(ddof=1) / np.sqrt(paths)),
                    phase_max_change=max(l[2], r[2]),
                    left_information=l[3],
                    right_information=r[3],
                    left_cost=l[4],
                    right_cost=r[4],
                    background_difference=l[5] - r[5],
                    n=paths,
                )
            )
            if name == "known_grid" and abs(values.mean() - exact) > max(
                0.005, 8 * rows[-1]["mcse"]
            ):
                # Ordinary Monte Carlo must still pass outside the rare-error regime.
                if min(l[3], r[3]) * a * a < 9:
                    raise ValueError(("MC discrepancy", rows[-1]))
            if (
                name == "full_mixture"
                and a == 0.5
                and design == "levels_then_differences"
            ):
                if not (
                    exact < -0.01170 and values.mean() + 6 * rows[-1]["mcse"] > 0.083161
                ):
                    raise ValueError("B3 reference mismatch")
        if key:
            np.savez_compressed(folder / f"paired_oracle_{design}_{a}.npz", **diffs)
    table = pd.DataFrame(rows)
    table[table.information.isin(["known_grid", "full_mixture"])].to_csv(
        folder / "bayesian_risk_reversal.csv", index=False
    )
    table.to_csv(folder / "change_parameter_uncertainty.csv", index=False)


def discrete_risk(a, support, prior, k):
    shift = np.sqrt(k) * (support - a)

    def integrand(z):
        posterior = softmax(np.log(prior) + shift * z - 0.5 * shift**2)
        return (
            (posterior @ (support - a)) ** 2 * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
        )

    result, error = quad(integrand, -14, 14, points=[0], epsabs=1e-12, limit=160)
    return result, error + (np.max(np.abs(support - a)) ** 2) * 2 * np.exp(-98)


def sign_experiment(folder):
    rows = []
    for word in ("+-+-+-", "++--+-", "-+-++-", "+-+-+-+-+-+-"):
        for spacing in (4, 8, 20, 24 / len(word), 48 / len(word)):
            for unused in (1e-4, 0.001, 0.05, 0.5, 1.0):
                anchors = spacing * np.arange(1, len(word) + 1)
                support = np.concatenate([anchors, anchors + 0.5, anchors + 3])
                weights = np.r_[
                    np.ones(len(word)),
                    [1 if c == "-" else unused for c in word],
                    [1 if c == "+" else unused for c in word],
                ]
                support = np.r_[support, -support]
                weights = np.tile(weights, 2)
                weights /= weights.sum()
                for a, label in zip(anchors, word):
                    p, e = discrete_risk(a, support, weights, 1.0)
                    q, f = discrete_risk(a, support, weights, 4.0)
                    delta = p - 4 * q
                    margin = delta if label == "+" else -delta
                    if (
                        spacing == 20
                        and unused == 0.001
                        and margin <= 0.039 + e + 4 * f
                    ):
                        raise ValueError("Fixed support sign check failed")
                    rows.append(
                        dict(
                            word=word,
                            spacing=spacing,
                            radius=max(support),
                            auxiliary_weight=unused,
                            amplitude=a,
                            label=label,
                            difference=delta,
                            margin=margin,
                            quadrature_error_estimate=e + 4 * f,
                            resolved=abs(delta) > e + 4 * f,
                        )
                    )
    pd.DataFrame(rows).to_csv(folder / "multiple_risk_reversals.csv", index=False)
