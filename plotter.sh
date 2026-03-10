#!/bin/bash
if [ -z "$1" ]; then
  echo "usage: $0 <experiment_folder> [run_dir_name_or_path]"
  exit 1
fi
EXPERIMENT_DIR="data_examples/$1"
if [ -d "$1" ]; then
  EXPERIMENT_DIR="$1"
fi

resolve_run_directory() {
  local experiment_dir="$1"
  local run_selector="$2"
  local resolved=""

  if [ -z "$run_selector" ]; then
    resolved=$(ls -td "$experiment_dir"/*/ 2>/dev/null | while read -r d; do
      d="${d%/}"
      if [ -d "$d/iteration0" ]; then
        echo "$d"
        break
      fi
    done)
    if [ -z "$resolved" ]; then
      echo "No runs found in: $experiment_dir" >&2
      return 1
    fi
    echo "$resolved"
    return 0
  fi

  if [ -d "$run_selector" ]; then
    resolved="$run_selector"
  elif [ -d "$experiment_dir/$run_selector" ]; then
    resolved="$experiment_dir/$run_selector"
  else
    # Поиск по имени директории прямо внутри эксперимента.
    resolved=$(find "$experiment_dir" -mindepth 1 -maxdepth 1 -type d -name "$run_selector" -print -quit 2>/dev/null)
  fi

  if [ -z "$resolved" ] || [ ! -d "$resolved" ]; then
    echo "Results directory not found by selector '$run_selector' in experiment '$experiment_dir'" >&2
    return 1
  fi
  if [ ! -d "$resolved/iteration0" ]; then
    echo "results_dir does not contain iteration0: $resolved" >&2
    return 1
  fi

  echo "$resolved"
  return 0
}

LATEST_RUN=$(resolve_run_directory "$EXPERIMENT_DIR" "$2") || exit 1

python3 plotter.py "$EXPERIMENT_DIR" --results-dir "$LATEST_RUN" --window 1 --ymax 20
