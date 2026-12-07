#!/usr/bin/env bash
# Paired factorial study (graph x shallow branch): the six arms on the feature-scarcity
# panels (7 gene levels x 5 frozen splits), on any Linux machine with a GPU and conda.
#
#   bash factorial_study.sh                  # sanity gates -> runs -> tables, figures, report
#   SKIP_SANITY=1 bash factorial_study.sh    # sanity checks already passed on THIS machine
#   NUM_WORKERS=0 bash factorial_study.sh    # DataLoader workers (default: config value)
#   ENV_NAME=gnn                             # conda env (see setup_env.sh)
#
# Run run_feature_collapse.sh first: the KG and MOL+S arms are its two curves, which these
# scripts read from results/feature_collapse/ and do not retrain.
#
# Order, as in the optional cluster launchers under scripts/slurm/ (not needed here):
#   1. MOL arm (scripts/no_shallow): sanity gate, 35 runs, comparison, graph topology,
#      figures, report;
#   2. KG+S, SH-kg and SH-tf arms (scripts/four_arms): sanity gate with one reproduction of
#      the KG arm, 3 x 35 runs, six-arm contrasts, per-class F1, figures.
# Each sanity check exits non-zero if it fails, and the runners re-check its JSON, so
# nothing is trained after a failed gate. Runs are resumable: a run whose JSON exists is
# skipped, so after an interruption launch the same command again.
set -euo pipefail
cd "$(dirname "$0")"

ENV_NAME="${ENV_NAME:-gnn}"
SKIP_SANITY="${SKIP_SANITY:-0}"
NUM_WORKERS="${NUM_WORKERS:-}"
export MPLBACKEND=Agg

run() { conda run --no-capture-output -n "$ENV_NAME" python -u "$@"; }
NW=()
[ -n "$NUM_WORKERS" ] && NW=(--num-workers "$NUM_WORKERS")

if [ ! -f results/feature_collapse/collapse_mognntf_summary.csv ] \
   || ! ls -d results/feature_collapse/mokghgnn_g* >/dev/null 2>&1; then
    echo "results/feature_collapse/ is missing or incomplete: run 'bash run_feature_collapse.sh' first." >&2
    exit 1
fi

echo "==> [1/2] MOL arm: molecular graph without the shallow branch (scripts/no_shallow)"
if [ "$SKIP_SANITY" != "1" ]; then
    run scripts/no_shallow/sanity_check.py --repeats 2 --regenerate-panels ${NW[@]+"${NW[@]}"}
fi
run scripts/no_shallow/run_no_shallow.py ${NW[@]+"${NW[@]}"}
run scripts/no_shallow/compare.py
run scripts/no_shallow/graph_topology.py
run scripts/no_shallow/plot_comparison.py
run scripts/no_shallow/plot_paper_figure.py
run scripts/no_shallow/report.py

echo "==> [2/2] KG+S, SH-kg and SH-tf arms and the six-arm analysis (scripts/four_arms)"
if [ "$SKIP_SANITY" != "1" ]; then
    run scripts/four_arms/sanity_check.py --repro 1
fi
run scripts/four_arms/run_four_arms.py ${NW[@]+"${NW[@]}"}
run scripts/four_arms/compare.py
run scripts/four_arms/per_class_four_arms.py
run scripts/four_arms/plot_four_arms.py
run scripts/four_arms/plot_per_class_four_arms.py --labels neutral \
    --label-file scripts/four_arms/subtype_labels.csv

echo ""
echo "==> done. Tables and figures: results/no_shallow/ and results/four_arms/"
