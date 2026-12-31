#!/usr/bin/env bash
# Start or resume one isolated seven-day experiment from the repository root.
set -euo pipefail
cd "$(dirname "$0")"
name=change_mechanisms
dir=runs/confirmation_v2
if tmux has-session -t "=$name" 2>/dev/null; then
    echo "Existing session $name" >&2
    exit 1
fi
mkdir -p "$dir"
export PATH="$HOME/anaconda3/bin:$PATH"
command -v conda >/dev/null
git diff --quiet && git diff --cached --quiet || exit 1
tmux new-session -d -s "$name" -c "$PWD" "bash run_worker.sh"
echo "See $dir/progress.json and $dir/worker.log"
