#!/usr/bin/env bash
# Runs the tests and every experiment with the commands of README.md.
set -e
cd "$(dirname "$0")"
python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp4
python -m exp.exp5
OMP_NUM_THREADS=1 python -m exp.exp6
OMP_NUM_THREADS=1 python -m exp.exp3
OMP_NUM_THREADS=1 python -m exp.exp7
