"""Paired block inference. No path, horizon or initialization serves as a replicate."""

import numpy as np
import pandas as pd
from scipy.stats import t
from .records import record, atomic, read, sha, complete, seed_for
from .learning_experiments import COLUMNS

PRIMARY = "levels_then_differences"
KEYS = ["design", "amplitude", "information", "model", "anchor", "in_prior"]
INDEX = ["block"] + KEYS
JOINT = [
    (m, i) for m in ("mamba", "transformer") for i in ("known_grid", "full_mixture")
]


def paired(root, names, split):
    rows = []
    for name in names:
        folder = root / name
        if not complete(folder):
            raise ValueError("incomplete block: " + name)
        raw = pd.read_csv(
            folder / "conditional_risk_by_amplitude.csv", float_precision="round_trip"
        )
        rows.append(raw[raw.split == split])
    avg = pd.concat(rows).groupby(INDEX + ["side"])[COLUMNS].mean()
    left = avg.xs(0, level="side")
    right = avg.xs(1, level="side")
    if not left.index.equals(right.index):
        raise ValueError("unpaired")
    np.testing.assert_allclose(
        left.persistence, right.persistence, rtol=1e-10, atol=1e-10
    )
    return (
        left.join(right, lsuffix="_left", rsuffix="_right")
        .assign(difference=left.loss - right.loss)
        .reset_index()
    )


def primary(data):
    return data[
        (data.design == PRIMARY)
        & (data.amplitude == 0.5)
        & data.information.isin(["known_grid", "full_mixture"])
    ]


def power_plan(root, development, config, remaining):
    # Design sensitivity, not observed or post hoc power. Use only development variance.
    df = primary(paired(root, development, "test"))
    panel = df.pivot(
        index="block", columns=["model", "information"], values="difference"
    )
    sample = panel[JOINT].values * np.array([-1, 1, -1, 1])
    sd = sample.std(0, ddof=1)
    cov = np.cov(sample.T)
    corr = cov / np.maximum(1e-24, np.outer(sd, sd))
    corr = 0.75 * corr + 0.25 * np.eye(4)
    rng = np.random.default_rng(seed_for(config["seed"], "power"))
    errors = rng.multivariate_normal(np.zeros(4), corr, config["bootstrap_draws"])
    seconds = max(read(root / n / "timing.json")["elapsed"] for n in development) * 1.4
    # B3-only block has 16 neural fits, budget 20% of full block.
    full = min(config["max_blocks"], int(remaining * 0.75 / seconds))
    extra = max(
        0,
        min(
            config["max_primary_blocks"] - full,
            int((remaining - full * seconds) / (0.20 * seconds)),
        ),
    )
    if full < config["min_blocks"]:
        raise RuntimeError("insufficient time for minimum complete blocks")
    results = []
    for n in sorted({full, full + extra}):
        critical = t.ppf(1 - config["alpha"], n - 1)
        required = (critical - errors.min(axis=1)) / np.sqrt(n)
        mde = float(np.quantile(required, config["power_target"]))
        for scale in [1.0, 1.5, 2.0]:
            results.append(
                dict(
                    blocks=n,
                    sd_multiplier=scale,
                    standardized_mde=mde,
                    raw_mde=(mde * sd * scale).tolist(),
                    sensitivity={
                        str(effect): float((required <= effect / scale).mean())
                        for effect in [0.1, 0.2, 0.3, 0.5, 0.8, 1.0]
                    },
                )
            )
    return dict(
        full_blocks=full,
        additional_primary_blocks=extra,
        seconds_budget_per_block=seconds,
        component_order=JOINT,
        sd=sd.tolist(),
        regularized_correlation=corr.tolist(),
        sensitivity=results,
        interpretation="Normal planning approximation at equal standardized signed effects; not a power guarantee.",
    )


def holm(ps):
    p = np.array(ps)
    order = p.argsort()
    q = np.empty_like(p, dtype=float)
    q[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return q


def stats(y, alpha=0.05):
    n = len(y)
    effect = np.mean(y)
    sd = np.std(y, ddof=1)
    se = sd / np.sqrt(n)
    if not np.isfinite(se) or se == 0:
        return dict(n=n, estimate=effect, p_positive=1.0, p_negative=1.0, p_two=1.0)
    bound = t.ppf(1 - alpha, n - 1) * se
    margin = t.ppf(1 - alpha / 2, n - 1) * se
    p1 = t.sf(effect / se, n - 1)
    p2 = t.cdf(effect / se, n - 1)
    return dict(
        n=n,
        estimate=effect,
        se=se,
        standardized=effect / sd,
        lower=effect - margin,
        upper=effect + margin,
        lower_one_sided=effect - bound,
        upper_one_sided=effect + bound,
        p_positive=p1,
        p_negative=p2,
        p_two=2 * min(p1, p2),
    )


def export(folder, name, df):
    atomic(folder / (name + ".csv"), lambda f: df.to_csv(f, index=False))


def calibration(df, folder):
    audit = []
    for (model, info), group in primary(df).groupby(["model", "information"]):
        cutoff = 0.12 if info == "full_mixture" else np.sqrt(0.01170)
        columns = (
            ["full_distance_left", "full_distance_right"]
            if info == "full_mixture"
            else ["grid_distance_left"]
        )
        for metric in columns:
            bound = stats(group[metric], 0.05 / 12).get("upper_one_sided", np.inf)
            audit.append(
                dict(
                    model=model,
                    information=info,
                    metric=metric,
                    threshold=cutoff,
                    rms_upper=np.sqrt(max(0, bound)),
                    passes=bound < cutoff**2,
                )
            )
    export(folder, "calibration_error_bounds", pd.DataFrame(audit))


def summarize(df, folder, config):
    rows = []
    for key, group in df.groupby(KEYS):
        row = dict(zip(KEYS, key))
        row.update(stats(group.difference))
        for side in ["left", "right"]:
            for col in COLUMNS:
                field = col + "_" + side
                row[field] = group[field].mean()
            risk = row["loss_" + side]
            base = row["persistence_" + side]
            row["relative_gain_" + side] = 1 - risk / base if base else np.nan
            row["excess_over_reference_" + side] = risk - row["reference_loss_" + side]
        row["difference_relative_to_persistence"] = (
            row["estimate"] / base if base else np.nan
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    tab = primary(table)
    result = []
    for model, group in tab.groupby("model"):
        one = group.set_index("information")
        p = max(
            one.loc["known_grid", "p_negative"], one.loc["full_mixture", "p_positive"]
        )
        result.append(dict(model=model, p_reversal=p))
    if len(result) != 4:
        raise RuntimeError("incomplete model panel")
    tests = pd.DataFrame(result)
    tests["holm_adjusted"] = holm(tests.p_reversal)
    export(folder, "model_reversal_tests", tests)
    joint = float(
        tests.set_index("model").loc[["mamba", "transformer"], "p_reversal"].max()
    )
    secondary = table[
        table.anchor
        & ~table.index.isin(tab.index)
        & (table.information != "shared_grid")
    ].copy()
    secondary["holm_adjusted_two_sided"] = holm(secondary.p_two)
    export(folder, "secondary_anchor_tests", secondary)
    export(folder, "conditional_risk_estimates", table)
    record(
        folder / "joint_direction_test.json",
        dict(
            p_intersection_union=joint,
            all_four_directions_supported=joint < config["alpha"],
            smoke_only=config.get("smoke_only", False),
        ),
    )
    return table


def fixed_panel_contrasts(df, folder):
    # Only full blocks are used in paired ablations and cross-architecture comparisons.
    rows = []
    anchor = df[df.anchor]
    for (design, a, model), group in anchor.groupby(["design", "amplitude", "model"]):
        x = group.pivot(index="block", columns="information", values="difference")
        contrasts = dict(
            amplitude=x.unknown_amplitude - x.known_grid,
            exposure=x.unknown_exposure - x.known_grid,
            interaction=x.trend_only
            - x.unknown_amplitude
            - x.unknown_exposure
            + x.known_grid,
            mechanism=x.full_mixture - x.trend_only,
            shared_minus_independent=x.shared_grid - x.known_grid,
        )
        for name, y in contrasts.items():
            rows.append(
                dict(design=design, amplitude=a, model=model, contrast=name, **stats(y))
            )
    for (design, a, info), group in anchor.groupby(
        ["design", "amplitude", "information"]
    ):
        x = group.pivot(index="block", columns="model", values="difference")
        for name, y in dict(
            mamba_minus_transformer=x.mamba - x.transformer,
            mlp_minus_linear=x.mlp - x.linear,
        ).items():
            rows.append(
                dict(
                    design=design,
                    amplitude=a,
                    information=info,
                    contrast=name,
                    **stats(y)
                )
            )
    out = pd.DataFrame(rows)
    out["holm_adjusted_two_sided"] = holm(out.p_two)
    export(folder, "paired_ablation_contrasts", out)


def bands(df, folder, config):
    rows = []
    rng = np.random.default_rng(seed_for(config["seed"], "bands"))
    for key, g in df[df.information.isin(["shared_grid", "full_mixture"])].groupby(
        ["design", "model", "information"]
    ):
        wide = g.pivot(index="block", columns="amplitude", values="difference")
        x = wide.to_numpy()
        n = len(x)
        error = (
            rng.standard_normal((config["bootstrap_draws"], n))
            @ (x - x.mean(0))
            / np.sqrt(n * (n - 1))
        )
        width = np.quantile(abs(error).max(1), 0.95)
        for a, mean in zip(wide.columns, x.mean(0)):
            rows.append(
                dict(
                    design=key[0],
                    model=key[1],
                    information=key[2],
                    amplitude=a,
                    estimate=mean,
                    band_low=mean - width,
                    band_high=mean + width,
                    n_blocks=n,
                )
            )
    export(folder, "exploratory_simultaneous_bands", pd.DataFrame(rows))
