"""Paired B3 learning curves, optimization controls and background shifts."""

import numpy as np
import pandas as pd
from scipy.stats import t
from .change_mechanisms import (
    RHO,
    DESIGNS,
    direction,
    paired_trend,
    parent_paths,
    training_sample,
)
from .residual_models import MODELS, fit
from .mixture_bayes_risk import references
from .records import record, read, seed_for, atomic, sha, complete
from .learning_experiments import data_digest


def settings(cfg, model):
    n, e, w = cfg["train_paths"], cfg["epochs"], cfg["model_width"]
    yield "baseline", cfg
    yield "small_sample", dict(cfg, train_paths=n // 4)
    yield "large_sample", dict(cfg, train_paths=n * 4)
    if model == "linear":
        return
    yield "small_equal_updates", dict(cfg, train_paths=n // 4, epochs=e * 4)
    yield "large_equal_updates", dict(cfg, train_paths=n * 4, epochs=max(1, e // 4))
    yield "short_training", dict(cfg, epochs=max(1, e // 4))
    yield "extended_training", dict(cfg, epochs=e * 2)
    yield "standard_adamw", dict(cfg, engine="eager")
    if model in ("transformer", "mamba"):
        yield "narrow_encoder", dict(cfg, model_width=w // 2)
        yield "wide_encoder", dict(cfg, model_width=w * 2)


def backgrounds(seed, n):
    # Same Gaussian innovations across interventions. Additional controls fix marginal variance.
    for name, rho, scale in [
        ("baseline", RHO, 1.0),
        ("weak_dependence", 0.2, 1.0),
        ("strong_dependence", 0.85, 1.0),
        ("low_noise", RHO, 0.5),
        ("high_noise", RHO, 2.0),
        ("weak_fixed_variance", 0.2, np.sqrt((1 - 0.2**2) / (1 - RHO**2))),
        ("strong_fixed_variance", 0.85, np.sqrt((1 - 0.85**2) / (1 - RHO**2))),
    ]:
        yield name, parent_paths(
            np.random.default_rng(seed), n, rho=rho, innovation_sd=scale
        )


def sensitivity_block(folder, cfg, heartbeat):
    block = seed_for(cfg["seed"], folder.name)
    lock = sha(folder.parent / "lock.json")
    n = cfg["test_paths"]
    sign = direction(np.random.default_rng(seed_for(block, "direction")), n)
    outputs = []
    files = {}
    for side, (rep, d) in enumerate(DESIGNS["levels_then_differences"][:2]):
        tests = {
            name: paired_trend(z, sign, 0.5, d)
            for name, z in backgrounds(seed_for(block, "test"), n)
        }
        means = references(tests["baseline"][0], rep, 0.5, d, cfg["phase_nodes"], False)
        for info in ("known_grid", "full_mixture"):
            a, exposure = (0.5, d) if info == "known_grid" else (None, None)

            def sample(split, count):
                return training_sample(
                    np.random.default_rng(seed_for(block, info, exposure, split)),
                    count,
                    info,
                    a,
                    exposure,
                )

            pool = sample("train", 4 * cfg["train_paths"])
            valid = sample("validation", cfg["validation_paths"])
            signature = data_digest(pool + valid)
            for model in MODELS:
                key = seed_for(block, model, rep, info)
                for scenario, c in settings(cfg, model):
                    task = f"{model}_{rep}_{info}_{scenario}"
                    heartbeat(task)
                    directory = folder / task
                    directory.mkdir(exist_ok=True)
                    path = directory / "metrics.json"
                    if not complete(directory):
                        count = c["train_paths"]
                        train = tuple(None if x is None else x[:count] for x in pool)
                        predict, history = fit(
                            model,
                            rep,
                            train,
                            valid,
                            c,
                            key,
                            lambda: None,
                            lambda _: None,
                            heartbeat,
                        )
                        rows = []
                        for name, (x, y) in tests.items():
                            if scenario != "baseline" and name != "baseline":
                                continue
                            pred = predict(x, None)
                            loss = float(np.mean((pred - y) ** 2))
                            persistence = float(np.mean(y**2))
                            rows.append(
                                dict(
                                    block=folder.name,
                                    model=model,
                                    information=info,
                                    side=side,
                                    scenario=(
                                        name if scenario == "baseline" else scenario
                                    ),
                                    mse=loss,
                                    persistence=persistence,
                                    gain=persistence - loss,
                                    reference_distance=(
                                        float(np.mean((pred - means[info]) ** 2))
                                        if name == "baseline"
                                        else None
                                    ),
                                    train_paths=count,
                                    selected_epoch=(
                                        int(np.argmin(history)) + 1
                                        if model != "linear"
                                        else None
                                    ),
                                    updates=(
                                        c["epochs"] * (count // c["batch_size"])
                                        if model != "linear"
                                        else 0
                                    ),
                                )
                            )
                        record(
                            path,
                            dict(
                                rows=rows,
                                validation_mse=history,
                                seed=key,
                                pool_hash=signature,
                                run_lock=lock,
                            ),
                        )
                        record(
                            directory / "manifest.json",
                            dict(files={"metrics.json": sha(path)}),
                        )
                        del predict
                    saved = read(path)
                    if (saved["seed"], saved["pool_hash"], saved["run_lock"]) != (
                        key,
                        signature,
                        lock,
                    ):
                        raise ValueError(task)
                    outputs.extend(saved["rows"])
                    files[task + "/manifest.json"] = sha(directory / "manifest.json")
    table = folder / "paired_sensitivity.csv"
    atomic(table, lambda f: pd.DataFrame(outputs).to_csv(f, index=False))
    files[table.name] = sha(table)
    record(folder / "manifest.json", dict(files=files, run_lock=lock))


def summarize_sensitivity(root, names, folder):
    data = pd.concat(
        [pd.read_csv(root / name / "paired_sensitivity.csv") for name in names]
    )
    groups = ["model", "information", "scenario"]
    risk = data.pivot(index=["block"] + groups, columns="side", values="mse")
    if risk.isna().any().any():
        raise ValueError("missing paired loss")
    diff = (risk[0] - risk[1]).rename("difference").reset_index()
    keys = ["block", "model", "information"]
    baseline = diff[diff.scenario == "baseline"][keys + ["difference"]].rename(
        columns={"difference": "control"}
    )
    diff = diff.merge(baseline, on=keys, validate="many_to_one", how="left")
    diff["change"] = diff.difference - diff.control
    if diff.change.isna().any():
        raise ValueError("missing control")
    rows = []
    for group, frame in diff.groupby(groups):
        count = len(frame)
        if count != len(names):
            raise ValueError("incomplete sensitivity panel")
        row = dict(zip(groups, group), blocks=count)
        for col in ("difference", "change"):
            mean = frame[col].mean()
            half = t.ppf(0.975, count - 1) * frame[col].sem()
            row.update(
                {col: mean, col + "_lower": mean - half, col + "_upper": mean + half}
            )
        rows.append(row)
    atomic(
        folder / "exploratory_sensitivity.csv",
        lambda f: pd.DataFrame(rows).to_csv(f, index=False),
    )
