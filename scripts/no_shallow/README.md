# Paired comparison without the shallow branch in the molecular model

Part of the paired factorial study. It removes the shallow MLP branch (theta2) from the
molecular model MOGNN-TF only, in the paired feature-scarcity experiment, and compares it with
the series already obtained, which are only read:

- **MS**: multi-scale MOKG-HGNN (HeteroSAGE), 7 levels x 5 splits;
- **WS**: molecular MOGNN-TF with the shallow branch, same panels and splits;
- **NS**: molecular MOGNN-TF without the shallow branch (new, 35 runs).

Rule: no existing file of the pipeline is modified; the experiment reuses the existing code
by import. As for the other experiments of the repository, the code is in `scripts/` and the
outputs in `results/`.

## What it reuses (by import, without copying)

| Element | Where | How it is used |
|---|---|---|
| Paired-experiment script | `scripts/collapse_mognntf.py` | `_panel` (panel per level and split) and `_set` (config overrides) |
| Unified feature selection and miRNA/TF survival | `src/.../preprocessing/feature_selection.py`, `scripts/kg_hgnn/survived_features.py` | called by `_panel` |
| Molecular model with the shallow branch | `benchmark/MOGNN-TF/multiomics_gnn/models/gcn_tf.py` (class `GCN`, flag `parallel`) | subclass `GCNNoShallow` |
| Molecular config of the paired experiment | `benchmark/MOGNN-TF/configs/config_final.yml` | copied to `configs/mognntf_no_shallow.yaml`, only `model.parallel` changes |
| Data loading, training, evaluation | `ExperimentDataLoader`, `ExperimentRunner` | unchanged |
| Frozen splits | `data/training/splits/splits_seed_{42..46}/` | read by the runner |
| Multi-scale results | `results/feature_collapse/mokghgnn_g*/<ts>/` | read only |
| Molecular results with the shallow branch | `results/feature_collapse/collapse_mognntf_summary.csv`, `mognntf_g*/run_*/used_config.yaml` | read only |
| Published table (check) | `supplementary/tables/S2_feature_collapse.csv` | read only |

## Files

```
scripts/no_shallow/
├── README.md
├── preliminary_check.md    preliminary check (written before the code)
├── common.py               shared helpers (paths, panels, hashes, one run, reading the series)
├── model_no_shallow.py     variant without the shallow branch + structural and functional check
├── sanity_check.py         splits, panels, config, variant, existing series, reproduction
├── run_no_shallow.py       the 35 runs (resumable, gated by the sanity check)
├── compare.py              CSV + Markdown tables, reading criteria, post hoc sensitivity
├── plot_comparison.py      4 figures in PDF + PNG 300 dpi
├── graph_topology.py       connectivity of the two graphs per (level, split)
├── plot_paper_figure.py    three-panel composite figure
└── report.py               assembles REPORT_no_shallow.md

configs/mognntf_no_shallow.yaml   config of the variant (only model.parallel: false)

results/no_shallow/               outputs (not in git)
├── sanity_check.json
├── panels/                 regenerated panel per (level, split) + panel.json
├── runs/                   one JSON per run
├── runs_raw/               MOGNN-TF run folders (checkpoints, logs, confusion matrix)
├── sanity_runs/            reproduction runs of the model with the shallow branch
├── tables/  figures/
└── REPORT_no_shallow.md
```

## How to run

The whole factorial study, this arm included, runs from the repository root with
`bash factorial_study.sh` (see the root `README.md`). The individual steps, in the `gnn`
environment:

```bash
conda run --no-capture-output -n gnn python -u scripts/no_shallow/model_no_shallow.py
conda run --no-capture-output -n gnn python -u scripts/no_shallow/sanity_check.py --repeats 2
conda run --no-capture-output -n gnn python -u scripts/no_shallow/run_no_shallow.py
conda run -n gnn python scripts/no_shallow/compare.py
conda run -n gnn python scripts/no_shallow/graph_topology.py
conda run -n gnn python scripts/no_shallow/plot_comparison.py
conda run -n gnn python scripts/no_shallow/plot_paper_figure.py
conda run -n gnn python scripts/no_shallow/report.py
```

`run_no_shallow.py` starts only if `results/no_shallow/sanity_check.json` reports
`passed: true` and was produced with the same torch version: on a new machine, run
`sanity_check.py` again. A GPU model different from the one of the sanity check is allowed
but flagged: every JSON records its GPU and the report lists them. The command is resumable:
it skips the runs whose JSON already exists. `--smoke` runs 3 epochs in
`results/no_shallow/smoke/` only to test the pipeline; those runs never enter the comparison.

## Windows

- With `num_workers: 1` (config value), on Windows every pass over a DataLoader spawns a new
  Python process: epochs of 130 to 700 s, runs of hours. Use `--num-workers 0` in both
  `sanity_check.py` and `run_no_shallow.py` (the runner requires the same value as the
  reproduction), or `NUM_WORKERS=0 bash factorial_study.sh`. It is an execution parameter only:
  the batch indices are drawn by the weighted sampler in the main process with its own
  generator, and the base seed of the DataLoader is drawn in the same way with 0 or N workers.
- The original runner deletes `checkpoints/` after the test; on Windows a transient lock on the
  `.pth` files just written can raise `PermissionError` and lose the run. `common.py` retries
  the deletion (in its own process only, no effect on the numbers).

## Protocol (unchanged from the original)

- Levels: 700, 500, 300, 150, 100, 50, 20 requested genes; splits 42..46 (60/20/20, frozen
  indices); fixed model seed 2025; the reported variance is across data partitions.
- Panel per level and split: unified variance-based feature selection on the training fold only
  (top 200 TFs and 100 miRNAs requested), then only the miRNAs and TFs that survive in the
  multi-scale graph; MOGNN-TF is forced onto those genes, TFs and miRNAs, by name and in the same
  order.
- Hyperparameters: those of `config_final.yml`, no re-tuning. Reconstruction decoder, L2
  penalty, weighted sampler and normalisation are unchanged.

## Sanity check

- **Static**: splits with the same index sequence as a deterministic regeneration (bytes may
  differ only by the line endings of the operating system); panels identical to those recorded
  in the runs with the shallow branch (`used_config.yaml`), to the counts of the summary and to
  the nodes of the multi-scale graph; rebuilt config identical to that of the original runs;
  existing series complete and unambiguous. Their agreement with the published Table S2 is
  reported (`matches_published_S2`) but not required, since runs on other hardware differ in the
  fourth decimal.
- **Reproduction**: the model with the shallow branch, re-run through this pipeline on one level
  and one split, must reproduce the existing value within **0.02** macro-F1. The tolerance is
  fixed a priori, about twice the run-to-run standard deviation (~0.01) observed on replicates of
  the same setup, due to non-deterministic GPU scatter operations.
- What cannot be verified on the current machine is reported as such, never as passed.

## Reading

With 5 splits the paired Wilcoxon test cannot go below p = 0.0625, so the differences are
reported as effect sizes (mean paired difference, standard deviation, dz, sign agreement).
The reading criteria are fixed in `compare.py` before the runs.

A **post hoc** sensitivity analysis, declared as such, was added after the runs
(`tables/sensitivity_*`, `sensitivity.json`, a dedicated section of the report): same
thresholds, applied to the series without the shallow branch after removing the degenerate runs
(constant predictors: 2 runs at 20 genes) and to the per-level medians. It does not replace the
primary analysis.

## Note on git

The outputs are in `results/no_shallow/`, excluded from git like the rest of `results/`. Runs
written before the move to `scripts/` + `results/` record their raw folder with the prefix
`experiments/no_shallow_matched/results`: `common.resolve_run_dir` translates it, without
rewriting the recorded data.
