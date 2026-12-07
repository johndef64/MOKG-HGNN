#!/usr/bin/env bash
# Feature-collapse study — MOKG-HGNN (heterogeneous, this model).
# For each gene count in the grid, rebuild the template with that many genes
# (per seed, leakage-free) and train the hetero model. Results go under
# $OUT_ROOT/mokghgnn_g<N>/<timestamp>/ (default OUT_ROOT=results/feature_collapse; it must be
# a folder under results/).
#
# The hypothesis: as genes shrink, the multi-scale KG scaffold
# (pathway/GO/disease) keeps performance up while a molecular-only model collapses.
#
# Usage (from the repo root):
#   bash scripts/kg_hgnn/collapse_mokghgnn.sh
#   SEEDS="42 43 44 45 46" GENE_GRID="700 500 300 150 100 50 20" bash scripts/kg_hgnn/collapse_mokghgnn.sh
#   BACKBONE=rgcn CONFIG=configs/config_kg_hgnn_rgcn.yml bash scripts/kg_hgnn/collapse_mokghgnn.sh
#   bash scripts/kg_hgnn/collapse_mokghgnn.sh --resume   # after an interruption: skip the
#       (genes, seed) pairs that already have a finished run with the same config
#       (RESUME=1 does the same). Without it every pair is trained again, and a second
#       run of the same pair makes scripts/no_shallow and scripts/four_arms stop
#       ("ambiguous reference"). The graph of a pair is named by genes and seed only, so
#       --resume assumes the default TOP_TF, TOP_MIRNA, GO_MIN_SUPPORT and METAPATH: to
#       change them, use a different OUT_ROOT.
#
# Defaults = the published curve (paper Table S2, KG arm of the factorial study):
# hetero_sage with configs/best_model_config.yml.
set -euo pipefail

ENV_NAME="${ENV_NAME:-gnn}"
CONFIG="${CONFIG:-configs/best_model_config.yml}"    # final MOKG-HGNN model (hetero_sage)
BACKBONE="${BACKBONE:-hetero_sage}"
GENE_GRID="${GENE_GRID:-700 500 300 150 100 50 20}"  # feature-collapse grid (down)
SEEDS="${SEEDS:-42 43 44 45 46}"                     # split seeds (default 5)
MODEL_SEED="${MODEL_SEED:-2025}"                     # fixed model init seed
TOP_TF="${TOP_TF:-200}"
TOP_MIRNA="${TOP_MIRNA:-100}"
GO_MIN_SUPPORT="${GO_MIN_SUPPORT:-3}"
METAPATH="${METAPATH:-}"
OUT_ROOT="${OUT_ROOT:-results/feature_collapse}"
# normalise: no leading ./ and no trailing /, so that the recorded experiment name is
# always the same and --resume keeps recognising finished runs
OUT_ROOT="${OUT_ROOT#./}"
while [ "${OUT_ROOT%/}" != "$OUT_ROOT" ]; do OUT_ROOT="${OUT_ROOT%/}"; done
case "$OUT_ROOT" in
    results/*) EXP_ROOT="${OUT_ROOT#results/}" ;;   # runs go to results/<EXP_ROOT>/mokghgnn_gN
    *) echo "OUT_ROOT must be a folder under results/ (got: $OUT_ROOT)" >&2; exit 1 ;;
esac
RESUME="${RESUME:-0}"
case "${1:-}" in
  --resume) RESUME=1 ;;
  "") ;;
  *) echo "unknown argument: $1 (use --resume)" >&2; exit 1 ;;
esac

export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
run() { conda run --no-capture-output -n "$ENV_NAME" python -u "$@"; }

# Finished run of this experiment with exactly this config (confusion_matrix.csv is the
# last file the runner writes, so an interrupted run never matches). Serves --resume.
FINDRUN="$(mktemp --suffix=.py)"
trap 'rm -f "$FINDRUN"' EXIT
cat > "$FINDRUN" <<'PY'
import glob, json, os, sys, yaml
results_dir, exp, run_cfg = sys.argv[1:4]
def key(c):
    # data.hetero_dir is left out: in new runs it is the folder of template_path, which is
    # compared; runs of v1.1.0 and earlier recorded the shared data/prior_knowledge/hetero.
    c = json.loads(json.dumps(c, default=str))
    c.get("data", {}).pop("hetero_dir", None)
    return c
want = key(yaml.safe_load(open(run_cfg)))
for d in sorted(glob.glob(os.path.join(results_dir, exp, "*", "")), reverse=True):
    try:
        done = os.path.exists(os.path.join(d, "confusion_matrix.csv"))
        if done and key(json.load(open(os.path.join(d, "config.json")))) == want:
            print(d)
            break
    except (OSError, ValueError):
        continue
PY

echo "############################################################"
echo "# MOKG-HGNN feature-collapse | backbone=$BACKBONE"
echo "# genes: $GENE_GRID | seeds: $SEEDS | out: $OUT_ROOT | resume: $RESUME"
echo "############################################################"

for G in $GENE_GRID; do
  for S in $SEEDS; do
    SPLIT_DIR="data/training/splits/splits_seed_${S}"
    FS_DIR="data/training/feature_selection/collapse_g${G}_seed${S}"
    TEMPLATE="data/prior_knowledge/hetero/collapse_g${G}_seed${S}.pt"
    # template + node_*.csv of THIS graph, together (the dataset aligns the features
    # to the node_*.csv of hetero_dir): no level or seed overwrites another's
    GRAPH_DIR="data/prior_knowledge/hetero/collapse_g${G}_seed${S}"
    EXP="${EXP_ROOT}/mokghgnn_g${G}"
    echo ""
    echo "===== MOKG-HGNN | genes=$G | split seed=$S ====="

    # 0) per-run config, first so --resume can skip the pair. results_dir stays
    #    "results"; experiment_name carries the collapse sub-path
    #    (feature_collapse/mokghgnn_gN) so runs land under OUT_ROOT.
    RUN_CFG="$(mktemp --suffix=.yml)"
    MKCFG="$(mktemp --suffix=.py)"
    cat > "$MKCFG" <<'PY'
import sys, yaml
src, dst, mseed, split_dir, template, hetero_dir, exp, backbone = sys.argv[1:9]
cfg = yaml.safe_load(open(src))
cfg["project"]["seed"] = int(mseed)
cfg["project"]["experiment_name"] = exp        # e.g. feature_collapse/mokghgnn_g300
cfg["paths"]["results_dir"] = "results"
cfg["data"]["split_dir"] = split_dir
cfg["data"]["template_path"] = template
cfg["data"]["hetero_dir"] = hetero_dir
cfg["model"]["backbone"] = backbone
yaml.safe_dump(cfg, open(dst, "w"))
PY
    run "$MKCFG" "$CONFIG" "$RUN_CFG" "$MODEL_SEED" "$SPLIT_DIR" "$TEMPLATE" "$GRAPH_DIR" "$EXP" "$BACKBONE"
    rm -f "$MKCFG"

    if [ "$RESUME" = "1" ]; then
        DONE_DIR="$(run "$FINDRUN" results "$EXP" "$RUN_CFG" | tail -1)"
        if [ -n "$DONE_DIR" ]; then
            echo "[resume] genes=$G seed=$S already done -> $DONE_DIR"
            rm -f "$RUN_CFG"
            continue
        fi
    fi

    # 1) split (idempotent)
    run -m multiomics_kg_hgnn.pancancer_prediction.preprocessing.make_splits --seeds "$S"

    # 2) feature selection with THIS gene count + template (per seed)
    run -m multiomics_kg_hgnn.pancancer_prediction.preprocessing.feature_selection \
        --split-dir "$SPLIT_DIR" \
        --top-genes "$G" --top-tf "$TOP_TF" --top-mirna "$TOP_MIRNA" \
        --out-dir "$FS_DIR"
    run scripts/preprocessing/priors/build_hetero_graph.py \
        --gene-list "$FS_DIR/selected_genes.csv" \
        --tf-list "$FS_DIR/selected_tf.csv" \
        --mirna-list "$FS_DIR/selected_mirna.txt" \
        --go-min-support "$GO_MIN_SUPPORT" $METAPATH \
        --out-dir "$GRAPH_DIR" --force
    # the .pt copy keeps the name read by scripts/four_arms and scripts/no_shallow
    cp "$GRAPH_DIR/hetero_graph_template.pt" "$TEMPLATE"

    # 4) train
    run scripts/kg_hgnn/train.py --config "$RUN_CFG"
    rm -f "$RUN_CFG"
  done
done

echo ""
echo "==> MOKG-HGNN feature-collapse done. Results under: $OUT_ROOT/mokghgnn_g*/"
