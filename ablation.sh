#!/usr/bin/env bash
# Ablation study (paper-style): one factor at a time, starting from the FULL
# configuration, so each variant isolates the contribution of one graph/model
# component. For MOKG-HGNN (heterogeneous).
#
# Variants (each run over SEEDS, model seed fixed):
#   full             baseline: metapath + disease + full readout + all omics
#   no_metapath      drop miRNA-miRNA / TF-TF co-target layers        (rebuild graph)
#   no_disease       drop the disease scale from the graph            (rebuild graph)
#   readout_mol      readout only from the molecular scale (gene)     (config only)
#   readout_pathway  readout = gene + pathway                          (config only)
#   no_cnv           drop the CNV omic channel                         (config only)
#   no_mirna         drop the miRNA omic features                      (config only)
#
# "rebuild graph" variants build their own template; "config only" variants reuse
# the FULL template (faster). Results under $OUT_ROOT/<variant>/<timestamp>/, where
# OUT_ROOT defaults to results/ablation_<BACKBONE> (so backbones never mix).
#
# Usage (from the repo root):
#   bash ablation.sh
#   BACKBONE=hetero_sage CONFIG=configs/config_kg_hgnn_sage.yml bash ablation.sh
#   SEEDS="42 43 44" VARIANTS="full no_metapath no_disease" bash ablation.sh
#   bash ablation.sh --resume        # continue an interrupted study (skip done variants)
set -euo pipefail

# --resume: skip any VARIANT that already has all its runs completed on disk
# (N_SEEDS run dirs with metrics.json). A partially-done variant is cleared and
# redone. Lets you continue after an interruption without redoing finished
# variants. Any other argument -> error.
RESUME=0
case "${1:-}" in
    --resume) RESUME=1 ;;
    "")       ;;
    *) echo "unknown argument: $1 (use --resume)" >&2; exit 1 ;;
esac

ENV_NAME="${ENV_NAME:-gnn}"
# defaults = the published ablation (results/ablation_hetero_sage, paper Table IV)
CONFIG="${CONFIG:-configs/config_kg_hgnn_sage.yml}"
BACKBONE="${BACKBONE:-hetero_sage}"
SEEDS="${SEEDS:-42 43 44 45 46}"
MODEL_SEED="${MODEL_SEED:-2025}"
TOP_GENES="${TOP_GENES:-700}"
TOP_TF="${TOP_TF:-200}"
TOP_MIRNA="${TOP_MIRNA:-100}"
GO_MIN_SUPPORT="${GO_MIN_SUPPORT:-3}"
# backbone-aware default: each backbone lands in its OWN folder, so hgt/sage/rgcn
# ablations never mix (override with an explicit OUT_ROOT if you want).
OUT_ROOT="${OUT_ROOT:-results/ablation_${BACKBONE}}"
VARIANTS="${VARIANTS:-full no_metapath no_disease no_pathway no_go readout_mol readout_pathway no_cnv no_mirna}"

export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
run() { conda run --no-capture-output -n "$ENV_NAME" python -u "$@"; }
mkdir -p "$OUT_ROOT"

# --- per-variant knobs -------------------------------------------------------
# graph build flags (empty = full graph with metapath + disease)
graph_flags() {
  case "$1" in
    no_metapath) echo "" ;;                                # drop metapath (keep all scales)
    no_disease)  echo "--metapath --no-disease" ;;         # drop disease scale
    no_pathway)  echo "--metapath --no-pathway" ;;         # drop pathway scale
    no_go)       echo "--metapath --no-go" ;;              # drop GO scale (+ GO->GO hierarchy)
    *)           echo "--metapath" ;;                      # full graph (all scales + metapath)
  esac
}
# does this variant need its own template? (else reuse the FULL one)
needs_rebuild() {
  case "$1" in no_metapath|no_disease|no_pathway|no_go) return 0 ;; *) return 1 ;; esac;
}
# how many COMPLETED runs (dirs with metrics.json) a variant already has on disk.
# used by --resume to decide whether a (variant, seed) still needs running.
completed_runs() {
  local dir="$1"
  [ -d "$dir" ] || { echo 0; return; }
  find "$dir" -mindepth 2 -maxdepth 2 -name metrics.json 2>/dev/null | wc -l | tr -d ' '
}
# config overrides (dotted key=value, space separated). empty = no override.
# For scale-removing variants also drop that scale from the readout (the model
# filters missing scales anyway, but keeping them consistent is cleaner).
config_overrides() {
  case "$1" in
    no_disease)      echo "model.readout_types=[gene,pathway,GO_term]" ;;
    no_pathway)      echo "model.readout_types=[gene,GO_term]" ;;
    no_go)           echo "model.readout_types=[gene,pathway]" ;;
    readout_mol)     echo "model.readout_types=[gene]" ;;
    readout_pathway) echo "model.readout_types=[gene,pathway]" ;;
    no_cnv)          echo "data.use_cnv=false" ;;
    no_mirna)        echo "data.use_mirna=false" ;;
    *)               echo "" ;;
  esac
}

# config generator: applies model seed, split, template, backbone, experiment
# name and any dotted overrides for the variant.
MKCFG="$(mktemp --suffix=.py)"
trap 'rm -f "$MKCFG"' EXIT
cat > "$MKCFG" <<'PY'
import sys, yaml
src, dst, mseed, split_dir, template, hetero_dir, exp, backbone = sys.argv[1:9]
overrides = sys.argv[9:]  # "dotted.key=value"
cfg = yaml.safe_load(open(src))
cfg["project"]["seed"] = int(mseed)
cfg["project"]["experiment_name"] = exp
cfg["paths"]["results_dir"] = "results"
cfg["data"]["split_dir"] = split_dir
cfg["data"]["template_path"] = template
# hetero_dir MUST match the template: node_*.csv there define feature<->node
# alignment. A shared hetero_dir gets overwritten by the next variant's build,
# desyncing node counts from a saved .pt -> CUDA index assert. Keep them together.
cfg["data"]["hetero_dir"] = hetero_dir
cfg["model"]["backbone"] = backbone
for ov in overrides:
    key, val = ov.split("=", 1)
    # parse the value as YAML so [gene] -> list, false -> bool, 16 -> int
    val = yaml.safe_load(val)
    d = cfg
    ks = key.split(".")
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = val
yaml.safe_dump(cfg, open(dst, "w"))
PY

echo "############################################################"
echo "# ABLATION | backbone=$BACKBONE | seeds: $SEEDS"
echo "# variants: $VARIANTS | out: $OUT_ROOT"
echo "############################################################"

# number of seeds we expect per variant (a variant is "done" when it has this
# many completed runs on disk).
N_SEEDS="$(echo $SEEDS | wc -w | tr -d ' ')"

for V in $VARIANTS; do
  GF="$(graph_flags "$V")"
  OV="$(config_overrides "$V")"
  echo ""
  echo "===================== variant: $V ====================="

  # --resume: if this variant already has all N_SEEDS completed runs, skip it.
  if [ "$RESUME" = "1" ]; then
    HAVE="$(completed_runs "$OUT_ROOT/$V")"
    if [ "$HAVE" -ge "$N_SEEDS" ]; then
      echo "  [resume] '$V' already has $HAVE/$N_SEEDS completed runs -> SKIP"
      continue
    elif [ "$HAVE" -gt 0 ]; then
      # partial variant: clear its incomplete runs so we redo it cleanly (a
      # variant's runs share one folder and can't be matched to a seed by name).
      echo "  [resume] '$V' partial ($HAVE/$N_SEEDS) -> clearing and redoing this variant"
      rm -rf "$OUT_ROOT/$V"
    fi
  fi
  echo "  graph_flags='$GF' | overrides='$OV' | rebuild=$(needs_rebuild "$V" && echo yes || echo no)"

  for S in $SEEDS; do
    SPLIT_DIR="data/training/splits/splits_seed_${S}"
    FS_DIR="data/training/feature_selection/splits_seed_${S}"
    echo ""
    echo "----- $V | split seed $S -----"

    # 1) split + feature selection (shared across variants for this seed)
    run -m multiomics_kg_hgnn.pancancer_prediction.preprocessing.make_splits --seeds "$S"
    if [ ! -f "$FS_DIR/selected_genes.csv" ]; then
      run -m multiomics_kg_hgnn.pancancer_prediction.preprocessing.feature_selection \
          --split-dir "$SPLIT_DIR" \
          --top-genes "$TOP_GENES" --top-tf "$TOP_TF" --top-mirna "$TOP_MIRNA" \
          --out-dir "$FS_DIR"
    fi

    # 2) template + its node_*.csv, kept TOGETHER in a per-(variant,seed) dir.
    #    The dataset aligns features to node_*.csv in hetero_dir, NOT to the .pt.
    #    If we only saved the .pt (shared hetero_dir), the next variant's build
    #    would overwrite those CSVs and desync node counts -> CUDA index assert.
    #    Build straight into HDIR so template and CSVs always match.
    if needs_rebuild "$V"; then
      HDIR="data/prior_knowledge/hetero/ablation_${V}_seed${S}"
      if [ ! -f "$HDIR/hetero_graph_template.pt" ]; then
        run scripts/preprocessing/priors/build_hetero_graph.py \
            --gene-list "$FS_DIR/selected_genes.csv" --tf-list "$FS_DIR/selected_tf.csv" \
            --mirna-list "$FS_DIR/selected_mirna.txt" --go-min-support "$GO_MIN_SUPPORT" \
            $GF --out-dir "$HDIR" --force
      fi
    else
      # FULL graph: build once per seed (with metapath), reuse for config-only variants
      HDIR="data/prior_knowledge/hetero/ablation_full_seed_${S}"
      if [ ! -f "$HDIR/hetero_graph_template.pt" ]; then
        run scripts/preprocessing/priors/build_hetero_graph.py \
            --gene-list "$FS_DIR/selected_genes.csv" --tf-list "$FS_DIR/selected_tf.csv" \
            --mirna-list "$FS_DIR/selected_mirna.txt" --go-min-support "$GO_MIN_SUPPORT" \
            --metapath --out-dir "$HDIR" --force
      fi
    fi
    TEMPLATE="$HDIR/hetero_graph_template.pt"

    # 3) per-run config + train. experiment_name is derived from OUT_ROOT (which is
    #    backbone-aware) so runs land under $OUT_ROOT/<variant>/ — exactly where the
    #    aggregator reads them. (Previously hard-coded to "ablation/<variant>", which
    #    ignored OUT_ROOT and mixed backbones.)
    RUN_CFG="$(mktemp --suffix=.yml)"
    run "$MKCFG" "$CONFIG" "$RUN_CFG" "$MODEL_SEED" "$SPLIT_DIR" "$TEMPLATE" "$HDIR" \
        "${OUT_ROOT#results/}/${V}" "$BACKBONE" $OV
    run scripts/kg_hgnn/train.py --config "$RUN_CFG"
    rm -f "$RUN_CFG"
  done
done

echo ""
echo "########## AGGREGATE ##########"
run scripts/kg_hgnn/ablation_aggregate.py --results "$OUT_ROOT"
echo ""
echo "==> ablation done. Table + plot in: $OUT_ROOT/"
