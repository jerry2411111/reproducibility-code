#!/usr/bin/env bash
# Every training run in the paper, on one GPU, in order:
#   learning-rate tuning (9 runs) -> learning-rate selection (held-out rule events only)
#   -> main runs (3 sizes x 5 seeds) -> pipeline report. Stops at the first failure.
# Runs already marked DONE are skipped, so relaunching resumes.
# Usage (from the repo root, after scripts/setup_env.sh):
#   nohup bash scripts/run_all.sh > logs/run_all.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
mkdir -p logs results
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "stage lr"
$PY -u -m lookahead.stages run lr > logs/lr.log 2>&1
$PY -m lookahead.analysis select-lr --write | tee results/select_lr.txt
test -f configs/selected_lr.json

stamp "stage main"
$PY -u -m lookahead.stages run main > logs/main.log 2>&1
$PY -m lookahead.analysis report --stage main --epoch 2.0 > results/main_report_e2.0.txt
$PY -m lookahead.analysis report --stage main --epoch 4.0 > results/main_report_e4.0.txt
stamp "all runs done; next: bash scripts/reproduce_paper.sh"
