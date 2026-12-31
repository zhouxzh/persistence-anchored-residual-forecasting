"""Single-host, restartable experiment with a fixed UTC wall-clock deadline."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
from importlib.metadata import version
import numpy as np
from .records import read, record, sha, seed_for, complete
from .risk_experiments import risk_experiment, sign_experiment
from .learning_experiments import block_experiment
from .training_sensitivity import sensitivity_block, summarize_sensitivity
from .inference import (
    power_plan,
    paired,
    calibration,
    summarize,
    fixed_panel_contrasts,
    bands,
)


class BudgetExceeded(RuntimeError):
    pass


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def file_inventory(folder):
    return {
        p.name: sha(p)
        for p in folder.iterdir()
        if p.is_file() and p.name != "manifest.json"
    }


def execute(root, config_path, smoke):
    cfg = read(config_path)
    cfg["smoke_only"] = smoke
    digest = sha(config_path)
    revision = command("git", "rev-parse", "HEAD")
    if not smoke:
        if command("git", "status", "--porcelain"):
            raise RuntimeError("dirty source tree")
        if revision != command("git", "rev-parse", "origin/main"):
            raise RuntimeError("push and verify first")
    lock = root / "lock.json"
    packages = {
        p: version(p)
        for p in ["numpy", "scipy", "pandas", "torch", "mamba-ssm", "matplotlib"]
    }
    code_hashes = {str(p): sha(p) for p in Path("forecasting").glob("*.py")}
    if not lock.exists():
        started = time.time()
        deadline = started + min(168, cfg["limit_hours"]) * 3600
        record(
            lock,
            dict(
                config=cfg,
                config_sha256=digest,
                revision=revision,
                code=code_hashes,
                start=started,
                deadline=deadline,
                python=sys.version,
                system=platform.platform(),
                packages=packages,
                gpu=command(
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.free",
                    "--format=csv",
                ),
                free_bytes=shutil.disk_usage(root).free,
            ),
        )
    frozen = read(lock)
    if (
        frozen["config"] != cfg
        or frozen["code"] != code_hashes
        or frozen["revision"] != revision
        or frozen["packages"] != packages
        or frozen["config_sha256"] != digest
    ):
        raise ValueError(
            "resume requires identical configuration, source and environment"
        )
    deadline = frozen["deadline"]
    cutoff = deadline - cfg["reserve_hours"] * 3600

    def stop(signum, frame):
        raise BudgetExceeded(f"received {signum}")

    signal.signal(signal.SIGALRM, stop)
    signal.signal(signal.SIGTERM, stop)
    signal.alarm(max(1, int(deadline - time.time())))
    if not smoke and os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise RuntimeError("GPU disabled")
    if (root / "report" / "manifest.json").exists() and complete(root / "report"):
        for name, digest in read(root / "report" / "verified_blocks.json")[
            "manifests"
        ].items():
            if sha(root / name / "manifest.json") != digest or not complete(
                root / name, True
            ):
                raise ValueError(name)
        print("Report already complete")
        return
    state = {"pid": os.getpid(), "started": frozen["start"], "deadline": deadline}

    def heartbeat(task=None):
        if task is not None:
            state["task"] = task
        now = time.time()
        record(root / "progress.json", dict(state, heartbeat=now))
        if now >= deadline or (state.get("stage") != "report" and now >= cutoff):
            raise BudgetExceeded("wall time exhausted")
        if shutil.disk_usage(root).free < cfg["minimum_free_gib"] * 1024**3:
            raise BudgetExceeded("free-space guard")

    def stage(name, fn):
        folder = root / name
        folder.mkdir(exist_ok=True)
        state.update(stage=name, task="starting")
        heartbeat()
        timer = folder / "started.json"
        if not timer.exists():
            record(timer, dict(time=time.time()))
        start = read(timer)["time"]
        if complete(folder):
            if not (folder / "timing.json").exists():
                record(folder / "timing.json", dict(elapsed=time.time() - start))
            return
        print(time.strftime("%FT%TZ", time.gmtime()), name, flush=True)
        for i in range(cfg["attempts"]):
            try:
                fn(folder)
                record(folder / "timing.json", dict(elapsed=time.time() - start))
                if not (folder / "manifest.json").exists():
                    record(
                        folder / "manifest.json",
                        dict(files=file_inventory(folder), run_lock=sha(lock)),
                    )
                if not complete(folder, True):
                    raise RuntimeError("incomplete output")
                return
            except (OSError, RuntimeError) as ex:
                record(
                    root / f"failure_{name}_{time.time_ns()}.json",
                    dict(error=traceback.format_exc(), state=state),
                )
                if isinstance(ex, BudgetExceeded) or i + 1 == cfg["attempts"]:
                    raise
                time.sleep(3)

    def oracle(folder):
        risk_experiment(
            folder,
            cfg,
            np.random.default_rng(seed_for(cfg["seed"], "oracle")),
            heartbeat,
        )

    def run_block(name):
        stage(
            name,
            lambda f: block_experiment(f, cfg, name.startswith("primary_"), heartbeat),
        )
        if not (root / name / "timing.json").exists():
            raise RuntimeError("missing timing log")

    stage("bayes", oracle)
    stage("support", sign_experiment)
    development = [f"development_{i:03d}" for i in range(cfg["development_blocks"])]
    for name in development:
        run_block(name)
    plan = root / "frozen_design.json"
    if not plan.exists():
        design = power_plan(root, development, cfg, 0.75 * (cutoff - time.time()))
        design.update(
            sensitivity_blocks=cfg["sensitivity_blocks"],
            lock_sha256=sha(lock),
            frozen_at=time.time(),
        )
        record(plan, design)
        record(root / "design_hash.json", dict(sha256=sha(plan)))
    design = read(plan)
    if sha(plan) != read(root / "design_hash.json")["sha256"] or design[
        "lock_sha256"
    ] != sha(lock):
        raise ValueError("design changed")
    full = [f"formal_{i:03d}" for i in range(design["full_blocks"])]
    extra = [f"primary_{i:03d}" for i in range(design["additional_primary_blocks"])]
    # Interleave primary-only and full blocks. Never select by observed effects.
    queue = []
    for i in range(max(len(full), len(extra))):
        queue += full[i : i + 1] + extra[i : i + 1]

    sensitivity = [f"sensitivity_{i:03d}" for i in range(design["sensitivity_blocks"])]

    def report(folder):
        manifests = {}
        for name in ["bayes", "support"] + development + queue + sensitivity:
            if not complete(root / name, True):
                raise ValueError(name)
            manifests[name] = sha(root / name / "manifest.json")
            heartbeat(name)
        record(
            folder / "verified_blocks.json",
            dict(manifests=manifests, plan_sha256=sha(plan)),
        )
        calibration(paired(root, queue, "calibration"), folder)
        record(
            folder / "sealed_calibration.json",
            dict(sha256=sha(folder / "calibration_error_bounds.csv")),
        )
        data = paired(root, queue, "test")
        summarize(data, folder, cfg)
        panel = data[data.block.isin(full)]
        fixed_panel_contrasts(panel, folder)
        bands(panel, folder, cfg)
        summarize_sensitivity(root, sensitivity, folder)
        from .plots import render

        render(root, folder)

    try:
        for name in queue:
            run_block(name)
        for name in sensitivity:
            stage(name, lambda f: sensitivity_block(f, cfg, heartbeat))
    except BudgetExceeded:
        completed = [
            name
            for name in queue + sensitivity
            if (root / name / "manifest.json").exists()
        ]
        record(
            root / "partial_coverage.json",
            dict(
                planned=queue + sensitivity,
                completed=completed,
                inference="incomplete design; no confirmatory verdict",
            ),
        )
        raise
    stage("report", report)
    record(
        root / "progress.json",
        dict(state, stage="complete", heartbeat=time.time(), task="verified"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.directory.resolve()
    if not root.is_relative_to(Path("runs").resolve()):
        parser.error("use runs/<name>")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "process.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            execute(
                root,
                Path("tests/smoke.json" if args.smoke else "experiment.json"),
                args.smoke,
            )
        except BaseException:
            if (root / "progress.json").exists():
                status = read(root / "progress.json")
                status.update(stopped_at=time.time(), status="stopped")
                record(root / "progress.json", status)
            record(
                root / f"stopped_{time.time_ns()}.json",
                dict(error=traceback.format_exc()),
            )
            raise


if __name__ == "__main__":
    main()
