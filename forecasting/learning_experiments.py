"""Build unique fits and pair them across exposures using common test parents."""

from collections import defaultdict
import hashlib
import numpy as np
import pandas as pd
import torch
from .change_mechanisms import (
    parent_paths,
    direction,
    training_sample,
    paired_trend,
    INFORMATION,
    AMPLITUDES,
)
from .mixture_bayes_risk import references
from .risk_experiments import comparison_grid, mean_square
from .residual_models import fit, MODELS
from .records import atomic, sha, record, complete, seed_for


def tasks(grid_size, primary_only):
    tasks = defaultdict(list)
    for design, left, right, a, key in comparison_grid(grid_size):
        if primary_only and (design != "levels_then_differences" or a != 0.5):
            continue
        infos = list(INFORMATION if key else ("full_mixture",)) + ["shared_grid"]
        if primary_only:
            infos = ["known_grid", "full_mixture"]
        for side, (rep, d) in enumerate([left, right]):
            for info in infos:
                aa = a if info in ("known_grid", "unknown_exposure") else None
                dd = d if info in ("known_grid", "unknown_amplitude") else None
                tasks[rep, info, aa, dd].append((design, side, a, d, key))
    return tasks


def evaluation_cache(config, block, plan, split, heartbeat):
    rng = np.random.default_rng(seed_for(block, split))
    n = config[split + "_paths"]
    parent = parent_paths(rng, n)
    sign = direction(rng, n)
    cache = {}
    for (rep, info, aa, dd), entries in plan.items():
        for design, side, a, d, key in entries:
            k = (rep, a, d)
            if k in cache:
                continue
            heartbeat()
            x, y = paired_trend(parent, sign, a, d)
            # Remaining mixtures are needed if this same side is also an anchor.
            full = any(
                (r == rep and ak == a and dk == d)
                for r, i, ak, dk in plan
                if i == "known_grid"
            )
            chunks = [
                references(x[j : j + 256], rep, a, d, config["phase_nodes"], full)
                for j in range(0, n, 256)
            ]
            means = {i: np.concatenate([t[i] for t in chunks]) for i in chunks[0]}
            cache[k] = (means, y)
    return cache, parent, sign


def evaluate(predict, entries, rep, info, cache):
    forecast = {}
    table, parent, sign = cache
    for design, side, a, d, key in entries:
        if (a, d) in forecast:
            continue
        x, _ = paired_trend(parent, sign, a, d)
        meta = np.tile([a, d], (len(x), 1)) if info == "shared_grid" else None
        pred = predict(x, meta)
        refs, target = table[rep, a, d]
        oracle = refs["known_grid"]
        mix = refs["known_grid" if info == "shared_grid" else info]
        uncertainty = mix - oracle
        residual = pred - mix
        cross = 2 * (uncertainty * residual).mean(1)
        distance = mean_square(pred - oracle)
        np.testing.assert_allclose(
            distance,
            mean_square(uncertainty) + mean_square(residual) + cross,
            rtol=1e-10,
            atol=1e-10,
        )
        noise = -2 * ((target - oracle) * (pred - oracle)).mean(1)
        loss = mean_square(pred - target)
        np.testing.assert_allclose(
            loss - mean_square(oracle - target),
            distance + noise,
            rtol=1e-10,
            atol=1e-10,
        )
        values = np.column_stack(
            [
                loss,
                mean_square(target),
                mean_square(oracle - target),
                mean_square(mix - target),
                distance,
                mean_square(uncertainty),
                mean_square(residual),
                cross,
                noise,
                mean_square(pred - refs["full_mixture"]),
            ]
        )
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite path loss")
        forecast[a, d] = values
    return np.stack([forecast[a, d] for _, _, a, d, _ in entries])


COLUMNS = [
    "loss",
    "persistence",
    "grid_loss",
    "reference_loss",
    "grid_distance",
    "parameter_distance",
    "learning_distance",
    "interaction",
    "noise_cross",
    "full_distance",
]


def data_digest(samples):
    h = hashlib.sha256()
    for array in samples:
        if array is not None:
            h.update(np.ascontiguousarray(array).view(np.uint8))
    return h.hexdigest()


def block_experiment(folder, config, primary_only, heartbeat):
    block = seed_for(config["seed"], folder.name)
    plan = tasks(config["grid_size"], primary_only)
    models = ("mamba", "transformer") if primary_only else MODELS
    caches = {}
    output = []
    run_lock = sha(folder.parent / "lock.json")
    manifests = {}
    fit_count = 0
    for (rep, info, a, d), entries in plan.items():
        data_seed = seed_for(block, info, a, d)
        training = training_sample(
            np.random.default_rng(seed_for(data_seed, "fit")),
            config["train_paths"],
            info,
            a,
            d,
        )
        valid = training_sample(
            np.random.default_rng(seed_for(data_seed, "validation")),
            config["validation_paths"],
            info,
            a,
            d,
        )
        signature = data_digest(training + valid)
        for model in models:
            for init in range(1 if model == "linear" else config["initializations"]):
                task = f"{model}_{rep}_{info}_amplitude_{a}_exposure_{d}_init_{init}"
                heartbeat(task)
                directory = folder / task
                directory.mkdir(exist_ok=True)
                fit_count += 1
                checkpoint = directory / "checkpoint.pt"
                key = seed_for(block, model, init, info, rep, a, d)

                def save(state):
                    atomic(
                        checkpoint,
                        lambda f: torch.save(
                            dict(signature=signature, seed=key, state=state), f
                        ),
                    )

                def load():
                    if not checkpoint.exists():
                        return None
                    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    if data["signature"] != signature or data["seed"] != key:
                        raise ValueError("checkpoint mismatch")
                    return data["state"]

                if complete(directory):
                    import json

                    saved = json.loads((directory / "manifest.json").read_text())
                    if (
                        saved["training_hash"] != signature
                        or saved["run_lock"] != run_lock
                        or saved["model_seed"] != key
                    ):
                        raise ValueError("incompatible previously completed fit")
                else:
                    predict, history = fit(
                        model, rep, training, valid, config, key, load, save, heartbeat
                    )
                    files = {}
                    for split in ("calibration", "test"):
                        if split not in caches:
                            caches[split] = evaluation_cache(
                                config, block, plan, split, heartbeat
                            )
                        values = evaluate(predict, entries, rep, info, caches[split])
                        path = directory / (split + ".npz")
                        atomic(path, lambda f: np.savez(f, metrics=values))
                        files[path.name] = sha(path)
                        if split == "calibration":
                            record(
                                directory / "calibration_seal.json",
                                dict(digest=files[path.name], seed=key),
                            )
                            files["calibration_seal.json"] = sha(
                                directory / "calibration_seal.json"
                            )
                    record(
                        directory / "manifest.json",
                        dict(
                            files=files,
                            training_hash=signature,
                            block_seed=block,
                            training_seed=data_seed,
                            model_seed=key,
                            entries=entries,
                            validation_mse=history,
                            columns=COLUMNS,
                            run_lock=sha(folder.parent / "lock.json"),
                        ),
                    )
                    checkpoint.unlink(missing_ok=True)
                    del predict
                manifests[task + "/manifest.json"] = sha(directory / "manifest.json")
                for split in ("calibration", "test"):
                    with np.load(directory / (split + ".npz")) as data:
                        values = data["metrics"].mean(1)
                    for (design, side, amp, exposure, anchor), row in zip(
                        entries, values
                    ):
                        output.append(
                            dict(
                                block=folder.name,
                                model=model,
                                init=init,
                                design=design,
                                side=side,
                                representation=rep,
                                exposure=exposure,
                                amplitude=amp,
                                anchor=anchor,
                                in_prior=amp in AMPLITUDES,
                                information=info,
                                split=split,
                                **dict(zip(COLUMNS, row)),
                            )
                        )
    path = folder / "conditional_risk_by_amplitude.csv"
    expected = (
        sum(len(items) for items in plan.values())
        * 2
        * sum(1 if model == "linear" else config["initializations"] for model in models)
    )
    assert len(output) == expected
    df = pd.DataFrame(output)
    atomic(path, lambda f: df.to_csv(f, index=False))
    manifests[path.name] = sha(path)
    record(
        folder / "manifest.json",
        dict(
            files=manifests,
            fits=fit_count,
            rows=len(output),
            block_seed=block,
            run_lock=sha(folder.parent / "lock.json"),
        ),
    )
