"""Check that the prepared data match the data the published results were computed on.

prepare_data.sh is deterministic given the same raw files and code, so the files it
writes can be compared with a reference manifest (resources/data_manifest.json) taken
from the original data/. Text files are hashed with line endings normalised (CRLF and LF
give the same hash); .npz matrices are hashed array by array, so the zip container
(timestamps) does not matter, only the stored matrix.

Usage (from the repo root, after prepare_data.sh with SEEDS="42 43 44 45 46"):
    python scripts/verify_data.py              # OK / DIFF / MISSING per file, exit 1 on DIFF
    python scripts/verify_data.py --strict     # also exit 1 if a file is missing
    python scripts/verify_data.py --write      # maintainers: rebuild the manifest from data/

The raw TCGA files are verified separately, by scripts/download_pancan.py.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "resources" / "data_manifest.json"

# Outputs of prepare_data.sh (and of make_splits / feature selection) that feed the
# models, grouped by the step that writes them. Paths are relative to the repo root.
FILES = {
    "priors (step 3)": [
        "data/prior_knowledge/refseq2gene_mappings.tsv",
        "data/prior_knowledge/GGI/GGI_interactions_processed.csv",
        "data/prior_knowledge/GGI/GGI_edges_undirected.csv",
        "data/prior_knowledge/GGI/GGI_nodes_list.csv",
        "data/prior_knowledge/GGI/GGI_adjacency_sparse.npz",
        "data/prior_knowledge/miRNA/miRDB.gz",
        "data/prior_knowledge/miRNA/miRNA_gene_interactions.csv",
        "data/prior_knowledge/miRNA/miRNA_nodes_list.csv",
        "data/prior_knowledge/miRNA/metapath_mirna_mirna.csv",
        "data/prior_knowledge/miRNA/miRNA_adjacency_sparse.npz",
        "data/prior_knowledge/miRNA/gene_miRNA_adjacency_sparse.npz",
        "data/prior_knowledge/TF/TFLink_simple.tsv",
        "data/prior_knowledge/TF/TF_interactions.tsv",
        "data/prior_knowledge/PKT/nodes.zip",
        "data/prior_knowledge/PKT/edges.zip",
    ],
    "data_wrapper (step 4)": [
        "data/training/expression_data_pancan.tsv",
        "data/training/cnv_data_pancan.tsv",
        "data/training/molecular_subtype.csv",
        "data/training/expression_variance.tsv",
        "data/training/expression_fvalues.tsv",
        "data/training/gene_nodes_filtered_for_tf.csv",
        "data/training/tf_nodes_all_in_vocab.csv",
        "data/training/top_100_mirna.txt",
        "data/training/mirna_data_top_100.tsv",
        "data/training/mirna_data_brca.tsv",
        "data/training/adj_matrix_biogrid.npz",
        "data/training/tf_gene_adj_global.npz",
        "data/training/standardized_mirna_mrna_edge_filtered_at_eight_with_top_100_mirna.npz",
        "data/training/mirna_data_full.tsv",
    ],
    "splits (make_splits, seeds 42-46)": [
        f"data/training/splits/splits_seed_{s}/common_trimmed_shuffle_index_{part}.tsv"
        for s in range(42, 47) for part in ("train", "val", "test")
    ],
}

BINARY = {".gz", ".zip"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            for key in sorted(z.files):
                arr = np.ascontiguousarray(z[key])
                if arr.dtype.kind in "iu":
                    # integer width is platform-dependent (scipy writes `shape` as
                    # int32 on Windows, int64 on Linux): compare the values only
                    arr = arr.astype("<i8")
                h.update(f"{key}|{arr.dtype.str}|{arr.shape}|".encode())
                h.update(arr.tobytes())
        return "npz:" + h.hexdigest()
    if path.suffix in BINARY:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return "bytes:" + h.hexdigest()
    h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return "text:" + h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="rebuild the manifest from data/")
    ap.add_argument("--strict", action="store_true", help="exit 1 also on missing files")
    args = ap.parse_args()

    if args.write:
        manifest = {}
        for group, files in FILES.items():
            for rel in files:
                p = REPO / rel
                if not p.exists():
                    sys.exit(f"cannot write the manifest, missing: {rel}")
                manifest[rel] = digest(p)
                print("hashed", rel)
        MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {MANIFEST.relative_to(REPO)} ({len(manifest)} files)")
        return

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    n_diff = n_missing = 0
    for group, files in FILES.items():
        print(f"== {group}")
        for rel in files:
            p = REPO / rel
            if not p.exists():
                n_missing += 1
                print(f"  MISSING {rel}")
            elif digest(p) == manifest[rel]:
                print(f"  OK      {rel}")
            else:
                n_diff += 1
                print(f"  DIFF    {rel}")
    print(f"\n{len(manifest) - n_diff - n_missing} OK, {n_diff} DIFF, {n_missing} MISSING")
    if n_diff or (args.strict and n_missing):
        sys.exit(1)


if __name__ == "__main__":
    main()
