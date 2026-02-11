#!/bin/bash
if [ -z "$1" ]; then
  echo "usage: $0 <experiment_folder> [results_dir]"
  exit 1
fi
EXPERIMENT_DIR="data_examples/$1"
if [ -d "$1" ]; then
  EXPERIMENT_DIR="$1"
fi

if [ -n "$2" ]; then
  if [ -d "$2" ]; then
    LATEST_RUN="$2"
  else
    LATEST_RUN="$EXPERIMENT_DIR/$2"
  fi
  if [ ! -d "$LATEST_RUN/iteration0" ]; then
    echo "results_dir does not contain iteration0: $LATEST_RUN"
    exit 1
  fi
else
  LATEST_RUN=$(ls -td "$EXPERIMENT_DIR"/*/ 2>/dev/null | while read -r d; do
    d="${d%/}"
    if [ -d "$d/iteration0" ]; then
      echo "$d"
      break
    fi
  done)
  if [ -z "$LATEST_RUN" ]; then
    echo "No runs found in: $EXPERIMENT_DIR"
    exit 1
  fi
fi

python3 plotter.py "$EXPERIMENT_DIR" --results-dir "$LATEST_RUN" --window 1 --ymax 0.7
