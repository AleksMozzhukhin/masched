#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <experiment-folder-or-name>" >&2
  exit 1
fi

arg="$1"
if [[ -d "$arg" ]]; then
  exp_path="$arg"
else
  exp_path="data_examples/$arg"
fi

if [[ ! -d "$exp_path" ]]; then
  echo "Experiment folder '$exp_path' not found." >&2
  exit 1
fi

timestamp="$(date +%Y-%m-%d,%H-%M-%S)"
run_name="snakeviz_profile_${timestamp}"
stats_path="${exp_path}/${run_name}.prof"

echo "Profiling ${exp_path} → ${stats_path}"
PYTHONPATH=. python3 -m cProfile -o "$stats_path" main.py "$exp_path" -n "$run_name"

echo "Profile saved. Launching SnakeViz viewer..."
snakeviz "$stats_path"
