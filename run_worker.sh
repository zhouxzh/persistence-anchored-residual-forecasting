#!/usr/bin/env bash
set -eu
export PATH="$HOME/anaconda3/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
root=runs/confirmation_v2
exec >> "$root/worker.log" 2>&1
date -u
git rev-parse HEAD
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
remaining=604800
if [[ -s "$root/lock.json" ]]; then
    remaining=$(conda run -n sci-agent python -c 'import time,json; print(int(json.load(open("runs/confirmation_v2/lock.json"))["deadline"]-time.time()))')
fi
(( remaining > 0 )) || exit 2
trap 'echo "$?" > "$root/worker.exit"' EXIT
timeout --kill-after=30s "${remaining}s" conda run --no-capture-output -n sci-agent python -m forecasting.run_experiment "$root"
