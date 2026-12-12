#!/usr/bin/env bash
# Every number, table and figure of the paper from the finished runs (CPU only, a few minutes).
#   bash scripts/reproduce_paper.sh [out_dir]          (default out_dir: paper_data)
# Needs runs/lr and runs/main from scripts/run_all.sh (or LOOKAHEAD_RUNS pointing to them).
# With no runs present, it redraws the figures and recomputes the significance tests from the
# summary files already in paper_data/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=${1:-paper_data}
RUNS=${LOOKAHEAD_RUNS:-runs}
export PYTHONPATH=.
mkdir -p "$OUT"

if [ -d "$RUNS/main" ]; then
  $PY scripts/paper_analysis.py --out "$OUT"      # numbers.tex, analysis.json, lines.json, tab_runs.tex
  $PY scripts/before_after.py   --out "$OUT"      # before_after.json  (Fig 3)
  $PY scripts/firm_raw.py       --out "$OUT"      # firm_raw.json      (Fig 6)
  $PY scripts/systems_metrics.py --out "$OUT"     # systems.json       (Table 4: throughput, memory, hours)
else
  echo "no $RUNS/main: using the summary files in $OUT"
fi
if [ -d "$RUNS/lr" ]; then
  $PY scripts/lr_effect.py      --out "$OUT"      # lr_effect.json     (Fig 7)
fi
$PY scripts/significance.py --data "$OUT"         # significance.json  (Table 3)
$PY scripts/acm_figs.py     --paper "$OUT"        # figs/acm_*.pdf     (Figs 1-7)
