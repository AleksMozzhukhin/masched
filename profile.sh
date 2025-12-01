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
run_name="pyspy_profile_${timestamp}"
output_path="${exp_path}/${run_name}.svg"

echo "Profiling ${exp_path} → ${output_path}"
sudo -E PYTHONPATH=. py-spy record \
  -o "$output_path" \
  -- python3 main.py "$exp_path" -n "$run_name"
