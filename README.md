# MOKG-HGNN

**Multi-scale heterogeneous GNN for pan-cancer molecular subtyping, built on a biomedical knowledge graph.**

MOKG-HGNN classifies tumours into the 27 integrated iCluster subtypes by representing
each patient as a *heterogeneous graph* that links the molecular layer
(gene / miRNA / TF) upward through **pathway → Gene Ontology → disease** nodes taken from
the PheKnowLator knowledge graph (OWL-NETS). The task is graph classification, one graph
per patient: message passing reasons across several levels of biological organisation
rather than over molecular features alone.

![MOKG-HGNN architecture](figures/framework.png)

---

## What is in here

- **Heterogeneous graph builder** producing a `HeteroData` template with six node types
  (`gene`, `miRNA`, `TF`, `pathway`, `GO_term`, `disease`) and typed relations
  (gene↔gene, miRNA→gene, TF→gene, gene→pathway, gene→GO, GO→GO, gene→disease, plus
  optional metapaths). Reverse relations are added for bidirectional message passing.
- **Three interchangeable heterogeneous backbones**: `rgcn` (one weight per relation),
  `hetero_sage` (SAGEConv per relation), `hgt` (attention per meta-relation). All share
  the same type-specific encoder and multi-scale readout.
- **Unified variance-based feature selection** over gene/TF/miRNA, computed on the
  training fold only.
- **Optuna tuning** (one study per backbone) and **multi-seed evaluation**.
- **Experiment drivers**: ablation, feature-collapse, per-class aggregation,
  GNNExplainer-based attribution and the paired factorial study (graph x shallow branch).
- **Vendored baselines** under `benchmark/`, so comparisons run from a single checkout.

## Requirements

Conda and a CUDA GPU (tested on CUDA 12.8 / torch 2.7 / PyG 2.7). Everything runs through
`conda run`, so neither `make` nor `sudo` is required.

Raw and preprocessed data live in `data/` (gitignored). If absent, `prepare_data.sh`
regenerates everything end to end: it downloads the **PheKnowLator** tables
(`scripts/download_pkt.py`, ~290 MB) and the **TCGA Pan-Cancer omics**
(`scripts/download_pancan.py`, which checks each file against the SHA-256 of the data
used for the published results), preprocesses them and builds the splits. To check that
the prepared data are identical to the original ones:

```bash
SEEDS="42 43 44 45 46" bash prepare_data.sh
python scripts/verify_data.py
```

The RefSeq to gene mapping of the miRNA targets is read from a frozen snapshot
(`resources/refseq2gene_mappings.tsv`), because mygene.info revises its annotations and
a fresh query no longer returns the same mapping.

## Quick start

```bash
bash setup_env.sh        # 1. create the `gnn` env + pip install -e .
bash prepare_data.sh     # 2. data preprocessing (only if data/training/ is absent)
bash make_graph.sh       # 3. feature selection + graph template
bash train_and_eval.sh   # 4. training + evaluation
```

Each run writes `results/<experiment>/<timestamp>/` with `model_best.pt`, `run.log`,
`history.csv`, `metrics.json`, `per_class_metrics.csv`, `confusion_matrix.csv` and
`graph_info.json` (the node and edge types actually used, plus `has_metapath`).

### Multi-seed evaluation

```bash
CONFIG=configs/config_kg_hgnn_sage.yml bash train_and_eval.sh --runs 5
```

Runs N independent splits (seeds 42, 43, …), rebuilding feature selection and template
from each split's training fold so that no test sample influences the graph, with the
model-initialisation seed held fixed. Prints mean ± s.d. of every metric.

### Choosing the backbone

```bash
CONFIG=configs/config_kg_hgnn_sage.yml bash train_and_eval.sh   # hetero_sage: SAGEConv per relation
CONFIG=configs/config_kg_hgnn_rgcn.yml bash train_and_eval.sh   # rgcn: one weight per relation
CONFIG=configs/config_kg_hgnn_hgt.yml  bash train_and_eval.sh   # hgt: attention per meta-relation
```

Each backbone has its own tuned configuration, since their optima differ; results go to
`results/kg_hgnn_hetero_sage/`, `results/kg_hgnn_rgcn/` and `results/kg_hgnn_hgt/`.
`BACKBONE=...` overrides only the backbone of a config and keeps its other hyperparameters
(the default `configs/config_kg_hgnn.yml` is tuned for hgt).

### Metapaths

Co-target metapaths (two miRNAs or two TFs sharing a target gene) are **off by default**
and are decided at graph-construction time, not at runtime:

```bash
METAPATH=--metapath CONFIG=configs/config_kg_hgnn_sage.yml bash train_and_eval.sh
```

> **One folder per graph.** `train_and_eval.sh` builds each graph (template plus its
> `node_*.csv`) in its own folder, named after everything that defines it, e.g.
> `data/prior_knowledge/hetero/g700_tf200_mi100_go3_seed42/`, and each run's
> `config.json` points to it. Different gene levels, panels or builder flags never
> overwrite each other, and jobs can run in parallel. A graph already built is reused
> (`REBUILD=1` forces a rebuild). After an interruption, `--resume` skips the seeds that
> already finished with the same configuration. `make_graph.sh` and `tune.sh` still use the
> single template in `data/prior_knowledge/hetero/`. To inspect which graph a run was
> trained on: `python scripts/kg_hgnn/which_graph.py`.

Other knobs (environment variables): `TOP_GENES` (default 700), `TOP_TF` (200),
`TOP_MIRNA` (100), `START_SEED` (first split seed, 42), `MODEL_SEED` (2025),
`GO_MIN_SUPPORT` (3), `CONFIG`.

> **Note.** The number of molecular nodes is fixed when the **template is built**
> (`--top-genes` in `make_graph.sh`), not at runtime. Requested is not the same as
> present: a miRNA or TF enters the graph only if it links to a selected gene, so those
> panels shrink to the connected survivors.

## Tuning

One Optuna study per backbone; the objective is **validation** macro-F1, never test.
Tuning reuses the already-built template, so it inherits the metapath choice made in
`make_graph.sh`.

```bash
BACKBONE=hetero_sage bash tune.sh    # one backbone (default 35 trials)
bash tune_all.sh                     # all three in sequence
```

Output goes to `results/optuna/kg_hgnn_optuna_<backbone>/best.json` plus a CSV report.
Copy the winning parameters into `configs/config_kg_hgnn_<backbone>.yml` and re-run with
`--runs`.

`readout_types` is deliberately **excluded from the search** and held complete: which
scales enter the readout is an experimental factor, studied by the ablation, so it is
fixed by design rather than optimised.

## Experiments

### Final models

The two published variants of the tuned hetero_sage model, over 5 split seeds (42-46):
`full` (gene + pathway + GO + disease, `configs/best_model_config.yml`) and `optimized`
(without GO, `configs/best_model_config_optimized.yml`). The per-class analysis and the
explainability below read these checkpoints from `results/best_model_<variant>_hetero_sage/`.

```bash
bash train_best_models.sh                    # both variants
VARIANTS="full" bash train_best_models.sh    # only the one used by per_class / explain
RESUME=1 bash train_best_models.sh           # after an interruption: skip finished seeds
```

`--resume` / `RESUME=1` recognise a finished run by its configuration, template included.
Runs made with the launchers of v1.1.0 or earlier used a shared template path, so they are
not recognised (the feature-collapse runs are): on a machine that already holds such runs,
re-launching adds new runs next to them, without deleting any.

### Ablation

Removes one factor at a time from the full configuration, rebuilding the template only
for the axes that change the graph and reusing it for config-only axes.

```bash
bash ablation.sh                                   # all 9 variants, 5 seeds
VARIANTS="full no_pathway no_go" bash ablation.sh  # subset
```

Variants: `full` · `no_metapath` · `no_disease` · `no_pathway` · `no_go` · `readout_mol` ·
`readout_pathway` · `no_cnv` · `no_mirna`. Aggregation and paired statistics
(Friedman omnibus, Holm-corrected Wilcoxon):

```bash
python scripts/kg_hgnn/ablation_aggregate.py --results results/ablation_hetero_sage
python scripts/kg_hgnn/ablation_stats.py     --results results/ablation_hetero_sage
```

### Feature collapse

Runs both models over a decreasing gene grid, to compare how fast each degrades as the
molecular panel shrinks.

```bash
MODELS="mokghgnn mognntf" bash run_feature_collapse.sh
```

Re-launching after an interruption skips the (genes, seed) pairs already finished on both
sides, so each pair keeps exactly one run (the factorial scripts below require it).

The comparison is only meaningful if both models see the *same* features:
`scripts/collapse_mognntf.py` forces the molecular baseline onto the identical surviving
panel at each level (same genes, same miRNA and TF, by name), derived with
`scripts/kg_hgnn/survived_features.py`. Re-aggregate without retraining:

```bash
python scripts/kg_hgnn/collapse_aggregate.py --results results/feature_collapse
```

### Per-class performance

Every run already saves `per_class_metrics.csv` and `confusion_matrix.csv`; the experiment
is the multi-seed aggregation and side-by-side comparison against the molecular baseline.

```bash
bash experiments.sh per_class
```

Recompute per-class files for **old** runs from the checkpoint, without retraining:

```bash
python scripts/kg_hgnn/eval_per_class.py --all
```

### Explainability

Mechanism-level attribution: which `pathway` and `GO_term` nodes drive the prediction for
each subtype. Because those nodes carry no features, attribution uses GNNExplainer **edge
masks**, averaged per node and normalised by degree so that high-degree hubs cannot
dominate, then reported as a *distinctive score* (a subtype's importance minus the
across-class mean).

```bash
python scripts/kg_hgnn/explain.py --run results/<experiment>/<timestamp> --per-class 15 --epochs 50
```

Writes `top_pathway_by_subtype.csv` and `top_GO_term_by_subtype.csv` with real Reactome
and GO identifiers, plus subtype × mechanism heatmaps. Human-readable names are resolved
from the source knowledge graph; regenerate the lookup tables with
`python scripts/kg_hgnn/extract_pkt_names.py`.

### Paired factorial study (graph x shallow branch)

Added in v1.1.0. Six arms on the same feature-scarcity panels (7 gene levels x 5 frozen
splits): the molecular model with and without its shallow feature branch (MOL+S, MOL), the
multi-scale model with and without it (KG, KG+S), and the shallow branch alone under each
training recipe (SH-tf, SH-kg), the feature-only references. The model package is not
modified: the new arms reuse it by import.

**Order matters.** The KG and MOL+S arms are the two curves of the feature-collapse study,
which these scripts read from `results/feature_collapse/` and do not retrain: run
`run_feature_collapse.sh` first (default seeds 42-46).

```bash
bash factorial_study.sh                  # sanity gates -> runs -> tables, figures, report
SKIP_SANITY=1 bash factorial_study.sh    # sanity checks already passed on this machine
```

The launcher runs, in order, the arm without the shallow branch (`scripts/no_shallow/`:
sanity gate, 35 runs, comparison, graph topology, figures, report) and then the KG+S,
SH-kg and SH-tf arms with the six-arm analysis (`scripts/four_arms/`: sanity gate with one
reproduction of the KG arm, runs, contrasts, per-class F1, figures). Each sanity check
stops the chain if it fails; runs are resumable, so after an interruption launch the same
command again. Tables and figures go to `results/no_shallow/` and `results/four_arms/`.

On the machine that already holds the published runs, use `SKIP_SANITY=1`: the sanity
checks rewrite the gate records (`results/no_shallow/sanity_check.json`,
`results/four_arms/sanity_check.json`) and the cached panels in `results/no_shallow/panels/`,
and add reproduction runs under `sanity_runs/`; finished runs are skipped in any case.

`scripts/slurm/` holds optional launchers for the authors' Slurm cluster; no step needs
them.

## Versions

- **v1.0.0** ([10.5281/zenodo.22047821](https://doi.org/10.5281/zenodo.22047821)): code and
  supplementary material (`supplementary/`) of the submitted manuscript.
- **v1.1.0** ([10.5281/zenodo.24839360](https://doi.org/10.5281/zenodo.24839360)): adds the
  paired factorial study. Model code unchanged.
- **v1.1.1** ([10.5281/zenodo.24947470](https://doi.org/10.5281/zenodo.24947470)): maintenance
  release. TCGA downloads from stable UCSC Xena URLs with SHA-256
  checks, a frozen RefSeq-to-gene snapshot and reference tables in `resources/`,
  `scripts/verify_data.py`, one folder per graph and `--resume` in the launchers, launcher
  defaults set to the published configurations, and a bash launcher for the factorial study
  (`factorial_study.sh`). Model code and published results unchanged.

## Repository layout

```
src/multiomics_kg_hgnn/      # model package: encoder, backbones, readout, training loop
scripts/kg_hgnn/             # entrypoints: train, evaluate, run_optuna, explain, aggregators
scripts/preprocessing/       # omics and prior-knowledge preprocessing, build_hetero_graph.py
configs/                     # config_kg_hgnn*.yml, best_model_config*.yml
benchmark/                   # vendored baselines
figures/                     # figures used in this README
*.sh                         # launchers
```

## Configuration

`configs/config_kg_hgnn.yml` drives a run: `data.split_dir`, `data.template_path`,
ablation switches (`use_cnv`, `use_mirna`), `model.backbone` / `hidden` / `num_layers` /
`heads` / `dropout` / `readout_types` (multi-scale pooling), `scheduler`, early stopping
and class-imbalance handling (`class_weighted_loss`, `sampler_strategy`).

## Baselines

[`benchmark/`](benchmark/) vendors the baseline implementations **unmodified** and under
their original licenses, so comparisons can be reproduced from this repository; copyright
remains with the original authors. See [`benchmark/README.md`](benchmark/README.md).

**MOGNN-TF**, our previous single-scale molecular model, is used as the reference
baseline and is archived on Zenodo:

> De Filippis, G. M., Rinaldi, A. M., Tommasino, C. *MOGNN-TF: code and supplementary
> material*. Zenodo. https://doi.org/10.5281/zenodo.21475911

The MOKG-HGNN framework does not depend on it.

## Data

All input data are public. Gene expression, gene-level copy number and miRNA expression
for the TCGA Pan-Cancer cohort come from the UCSC Xena hub; labels are the integrated
iCluster taxonomy of Hoadley et al. Note that the label space runs C1–C28 with **C24
(LAML) absent**, giving 27 classes with a gap at C24.

The knowledge graph is obtained from an archived property-graph release:
https://doi.org/10.5281/zenodo.21629419

## Citation

A manuscript describing this model is under review; citation details will be added here
once available. In the meantime, please cite this software release.

## License

See [LICENSE](LICENSE). Vendored baselines under `benchmark/` keep the licenses of their
original authors.
