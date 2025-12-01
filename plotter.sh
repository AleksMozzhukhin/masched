#!/bin/bash
if [ -z "$1" ]; then
  echo "usage: $0 <experiment_folder>"
  exit 1
fi
EXPERIMENT_DIR="data_examples/$1"
LATEST_RUN=$(ls -td "$EXPERIMENT_DIR"/* | head -1)
python3 plotter.py "$EXPERIMENT_DIR" --results-dir "$LATEST_RUN" --window 1 --ymax 0.7
