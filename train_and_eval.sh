#!/usr/bin/env bash
# Train + evaluate the heterogeneous model — no make, no sudo.
# Single run, or multi-seed (--runs N) following MOGNN-TF's protocol:
#   * SPLIT seed varies (42, 43, ...): independent stratified partitions.
#   * MODEL init seed is FIXED across splits (isolates split variance).
#   * feature selection + template are REBUILT per split (leakage-free), exactly
#     as MOGNN-TF recomputes variance_FS on each split's train fold.
# Results per run go to results/<experiment>/<timestamp>/; at the end the mean
# +/- s.d. of every metric is aggregated from the per-run metrics.json.
#
# Usage (from the repo root):
#   bash train_and_eval.sh                 # single run (seed 42)
#   bash train_and_eval.sh --runs 5        # seeds 42..46, per-seed graph, aggregate
#   bash train_and_eval.sh --runs 5 --resume   # after an interruption: skip the seeds
#                                              # already finished with the same config
#
# Each graph lives in its own folder, named after everything that defines it
# (data/prior_knowledge/hetero/g<genes>_tf<tf>_mi<mirna>_go<support>[_flags]_seed<S>/,
# template + node_*.csv together), so different gene levels, panels or builder flags
# never overwrite each other, and parallel jobs on different graphs do not clash.
#
# Knobs (env vars): CONFIG, MODEL_SEED, START_SEED, TOP_GENES, TOP_TF,
#                   TOP_MIRNA, GO_MIN_SUPPORT, METAPATH, RESUME=1 (same as --resume),
#                   REBUILD=1 (rebuild feature selection + graph even if already built)
set -euo pipefail

ENV_NAME="${ENV_NAME:-gnn}"
CONFIG="${CONFIG:-configs/config_kg_hgnn.yml}"
MODEL_SEED="${MODEL_SEED:-2025}"          # fixed model init seed (MOGNN-TF style)
START_SEED="${START_SEED:-42}"            # first split seed
TOP_GENES="${TOP_GENES:-700}"
TOP_TF="${TOP_TF:-200}"
TOP_MIRNA="${TOP_MIRNA:-100}"
GO_MIN_SUPPORT="${GO_MIN_SUPPORT:-3}"
METAPATH="${METAPATH:-}"                  # "--metapath" to add miRNA-miRNA / TF-TF
# extra flags forwarded verbatim to build_hetero_graph.py, e.g. to drop a scale
# for the ablation-driven "optimized" model:  GRAPH_FLAGS="--no-go"
GRAPH_FLAGS="${GRAPH_FLAGS:-}"
BACKBONE="${BACKBONE:-}"                  # hgt | hetero_sage | rgcn (empty -> config default)

RESUME="${RESUME:-0}"
REBUILD="${REBUILD:-0}"                   # 1: rebuild feature selection + graph even if present

RUNS=1
while [ $# -gt 0 ]; do
    case "$1" in
        --run|--runs) RUNS="${2:?--runs needs a number}"; shift 2 ;;
        --resume)     RESUME=1; shift ;;
        *) echo "unknown argument: $1 (use --runs N [--resume])" >&2; exit 1 ;;
    esac
done

# Move a freshly built folder into place. If another job got there first with the
# same graph, keep its copy (identical) and drop ours; REBUILD=1 replaces it.
place_dir() {
    local tmp="$1" dst="$2"
    if [ "$REBUILD" = "1" ]; then rm -rf "$dst"; fi
    mv -T "$tmp" "$dst" 2>/dev/null || true
    rm -rf "$tmp"    # left over if another job placed it first (or on Windows, if locked)
}

# Graph identity: every knob that changes the graph goes into the folder name.
GRAPH_TAG="g${TOP_GENES}_tf${TOP_TF}_mi${TOP_MIRNA}_go${GO_MIN_SUPPORT}"
[ -n "$METAPATH" ] && GRAPH_TAG+="_metapath"
for f in $GRAPH_FLAGS; do GRAPH_TAG+="_${f#--}"; done
GRAPH_TAG="$(printf '%s' "$GRAPH_TAG" | tr -c 'A-Za-z0-9_.-' '_')"

export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
# --no-capture-output + python -u: stream the training log LIVE. Without it,
# `conda run` buffers the child's stdout and epochs appear only when the process
# ends, which looks like the run is "stuck".
run() { conda run --no-capture-output -n "$ENV_NAME" python -u "$@"; }

# read results_dir + experiment_name from the YAML (one small helper on disk,
# more portable than piping a heredoc through `conda run python -`)
HELPER="$(mktemp --suffix=.py)"
FINDRUN="$(mktemp --suffix=.py)"
trap 'rm -f "$HELPER" "$FINDRUN"' EXIT
cat > "$HELPER" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
print(cfg.get("paths", {}).get("results_dir", "results"))
print(cfg["project"]["experiment_name"])
PY
_cfg_info="$(run "$HELPER" "$CONFIG")"
RESULTS_DIR="$(echo "$_cfg_info" | sed -n 1p)"
EXP_NAME="$(echo "$_cfg_info" | sed -n 2p)"

# Finished run of a given per-run config: newest folder under results/<experiment>/
# whose config.json equals that config and that holds the last file a run writes
# (confusion_matrix.csv). Replaces "newest folder" (ls -t), which picks another job's
# run when two jobs share an experiment, and serves --resume.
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

RUN_DIRS=()   # collect the run dir of each seed for aggregation

for i in $(seq 0 $((RUNS - 1))); do
    SPLIT_SEED=$((START_SEED + i))
    SPLIT_DIR="data/training/splits/splits_seed_${SPLIT_SEED}"
    FS_DIR="data/training/feature_selection/fs_g${TOP_GENES}_tf${TOP_TF}_mi${TOP_MIRNA}_seed${SPLIT_SEED}"
    GRAPH_DIR="data/prior_knowledge/hetero/${GRAPH_TAG}_seed${SPLIT_SEED}"
    TEMPLATE="$GRAPH_DIR/hetero_graph_template.pt"
    echo ""
    echo "########## run $((i + 1))/$RUNS | split seed $SPLIT_SEED | model seed $MODEL_SEED | graph $GRAPH_TAG ##########"

    # 1) per-run config: fixed model seed, this split's dir, this graph's template
    #    AND its node_*.csv (hetero_dir: the dataset aligns the features to them),
    #    optional backbone override. Prints the effective experiment_name so we
    #    collect the run dir from the right folder (backbones don't mix).
    RUN_CFG="$(mktemp --suffix=.yml)"
    MKCFG="$(mktemp --suffix=.py)"
    cat > "$MKCFG" <<'PY'
import sys, yaml
src, dst, mseed, split_dir, template, hetero_dir, backbone = sys.argv[1:8]
cfg = yaml.safe_load(open(src))
cfg["project"]["seed"] = int(mseed)
cfg["data"]["split_dir"] = split_dir
cfg["data"]["template_path"] = template
cfg["data"]["hetero_dir"] = hetero_dir
if backbone:
    cfg["model"]["backbone"] = backbone
    # keep runs of different backbones in separate result folders
    cfg["project"]["experiment_name"] = f"{cfg['project']['experiment_name']}_{backbone}"
yaml.safe_dump(cfg, open(dst, "w"))
print(cfg["project"]["experiment_name"])   # effective experiment name
PY
    RUN_EXP="$(run "$MKCFG" "$CONFIG" "$RUN_CFG" "$MODEL_SEED" "$SPLIT_DIR" "$TEMPLATE" "$GRAPH_DIR" "$BACKBONE" | tail -1)"
    rm -f "$MKCFG"

    # --resume: this seed already finished with exactly this config -> reuse it
    if [ "$RESUME" = "1" ]; then
        DONE_DIR="$(run "$FINDRUN" "$RESULTS_DIR" "$RUN_EXP" "$RUN_CFG" | tail -1)"
        if [ -n "$DONE_DIR" ]; then
            echo "==> resume: split seed $SPLIT_SEED already done -> $DONE_DIR"
            RUN_DIRS+=("$DONE_DIR")
            rm -f "$RUN_CFG"
            continue
        fi
    fi

    # 2) split for this seed (idempotent)
    run -m multiomics_kg_hgnn.pancancer_prediction.preprocessing.make_splits --seeds "$SPLIT_SEED"

    # 3) per-seed feature selection (variance on THIS split's train) + template,
    #    each in its own folder. Built once and then reused (same inputs, same files);
    #    written to a temporary folder and moved into place only when complete, so
    #    parallel jobs on the same graph (e.g. three backbones) never read half a graph.
    if [ "$REBUILD" = "1" ] || [ ! -d "$FS_DIR" ]; then
        TMP="${FS_DIR}.tmp.$$"; rm -rf "$TMP"
        run -m multiomics_kg_hgnn.pancancer_prediction.preprocessing.feature_selection \
            --split-dir "$SPLIT_DIR" \
            --top-genes "$TOP_GENES" --top-tf "$TOP_TF" --top-mirna "$TOP_MIRNA" \
            --out-dir "$TMP"
        place_dir "$TMP" "$FS_DIR"
    fi
    if [ "$REBUILD" = "1" ] || [ ! -f "$TEMPLATE" ]; then
        TMP="${GRAPH_DIR}.tmp.$$"; rm -rf "$TMP"
        run scripts/preprocessing/priors/build_hetero_graph.py \
            --gene-list "$FS_DIR/selected_genes.csv" \
            --tf-list "$FS_DIR/selected_tf.csv" \
            --mirna-list "$FS_DIR/selected_mirna.txt" \
            --go-min-support "$GO_MIN_SUPPORT" $METAPATH $GRAPH_FLAGS \
            --out-dir "$TMP" --force
        place_dir "$TMP" "$GRAPH_DIR"
    fi

    # 4) train
    run scripts/kg_hgnn/train.py --config "$RUN_CFG"

    # the run dir of THIS run (matched by its config, not by "newest folder")
    THIS_DIR="$(run "$FINDRUN" "$RESULTS_DIR" "$RUN_EXP" "$RUN_CFG" | tail -1)"
    rm -f "$RUN_CFG"
    [ -n "$THIS_DIR" ] || { echo "run dir not found for split seed $SPLIT_SEED" >&2; exit 1; }
    RUN_DIRS+=("$THIS_DIR")
done

# --- aggregate mean +/- s.d. across runs (from each run's metrics.json) -------
echo ""
echo "########## AGGREGATE over $RUNS run(s) ##########"
AGG="$(mktemp --suffix=.py)"
cat > "$AGG" <<'PY'
import sys, json, os, statistics as st
dirs = sys.argv[1:]
metrics = {}
for d in dirs:
    m = json.load(open(os.path.join(d.rstrip("/\\"), "metrics.json")))
    for k, v in m.items():
        metrics.setdefault(k, []).append(float(v))
print(f"runs: {len(dirs)}")
for k, vals in metrics.items():
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    print(f"  {k:24s} {st.mean(vals):.4f} +/- {sd:.4f}   (n={len(vals)})")
PY
run "$AGG" "${RUN_DIRS[@]}"
rm -f "$AGG"
