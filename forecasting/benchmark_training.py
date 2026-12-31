"""Throughput study with fixed data, seeds, validation and a concurrent-worker barrier."""

from pathlib import Path
import time, multiprocessing as mp, json
import numpy as np
import torch
from .change_mechanisms import training_sample
from .records import read, record, sha
from .residual_models import fit, MODELS


def worker(rank, count, engine, barrier, folder, repeats):
    config = dict(read(Path("experiment.json")), engine=engine)
    rng = np.random.default_rng(94732)
    train = training_sample(rng, config["train_paths"], "full_mixture")
    valid = training_sample(rng, config["validation_paths"], "full_mixture")

    def run(model, seed, cfg):
        predict, loss = fit(
            model,
            "levels",
            train,
            valid,
            cfg,
            seed,
            lambda: None,
            lambda _: None,
            lambda: None,
        )
        return predict(valid[0], None), loss

    for model in MODELS[1:]:
        run(model, 310 + rank, dict(config, epochs=1))
    torch.cuda.synchronize()
    barrier.wait(timeout=180)
    start = time.perf_counter()
    for i in range(rank, repeats * 3, count):
        model = MODELS[1 + i % 3]
        pred, loss = run(model, 59111 + i, config)
        np.savez(folder / f"{i}.npz", loss=loss, pred=pred)
    torch.cuda.synchronize()
    record(
        folder / f"worker{rank}.json",
        dict(
            seconds=time.perf_counter() - start,
            peak_allocated=torch.cuda.max_memory_allocated(),
        ),
    )


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    ctx = mp.get_context("spawn")
    summary = {}
    for engine, count in [
        ("eager", 1),
        ("fused", 1),
        ("graph", 1),
        ("graph", 2),
        ("graph", 4),
    ]:
        name = f"{engine}_{count}"
        folder = root / name
        folder.mkdir()
        barrier = ctx.Barrier(count)
        jobs = [
            ctx.Process(
                target=worker, args=(rank, count, engine, barrier, folder, args.repeats)
            )
            for rank in range(count)
        ]
        for j in jobs:
            j.start()
        for j in jobs:
            j.join()
            if j.exitcode != 0:
                raise RuntimeError(name)
        times = [read(f) for f in folder.glob("worker*.json")]
        elapsed = max(x["seconds"] for x in times)
        item = dict(
            batch_seconds=elapsed,
            fits_per_min=60 * 3 * args.repeats / elapsed,
            peak_allocated_bytes=sum(x["peak_allocated"] for x in times),
        )
        if engine == "graph":
            for m, model in enumerate(MODELS[1:]):
                err = []
                discrepancy = []
                for i in range(m, args.repeats * 3, 3):
                    with np.load(root / "fused_1" / f"{i}.npz") as ref, np.load(
                        folder / f"{i}.npz"
                    ) as cur:
                        err.append(abs(min(cur["loss"]) / min(ref["loss"]) - 1))
                        discrepancy.append(abs(cur["pred"] - ref["pred"]).max())
                item[model] = dict(
                    max_relative_validation_delta=float(max(err)),
                    max_point_delta=float(max(discrepancy)),
                )
        summary[name] = item
        print(name, item, flush=True)
        record(root / "summary.json", summary)
    record(
        root / "checksums.json",
        {str(f.relative_to(root)): sha(f) for f in root.rglob("*") if f.is_file()},
    )


if __name__ == "__main__":
    main()
