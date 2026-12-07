"""Download the four TCGA Pan-Cancer matrices used by the pipeline into the raw folder.

    python scripts/download_pancan.py                         # all four -> data/raw/tcga_pancan
    python scripts/download_pancan.py --out data/raw/tcga_pancan --keys expression,mirna

The files come from the UCSC Xena hubs. The hub hostnames (pancanatlas.xenahubs.net,
tcga.xenahubs.net) are the stable entry points: they redirect to the storage currently
behind them. The direct S3 bucket URLs used before (tcga-pancan-atlas-hub.s3...,
tcga-xena-hub.s3...) stopped being public in late 2026 and answer 403.

Every file is checked against the SHA-256 of the exact file used in the published work,
so a silently changed upstream dataset is caught here instead of shifting the results.
A download is written to a temporary name and renamed only when complete and verified,
so an interrupted run never leaves a partial file that a later run would skip.
The script exits with status 1 if any file is missing or does not match.
"""
import argparse
import hashlib
import os
import sys

import requests

PANCAN_HUB = "https://pancanatlas.xenahubs.net/download/"
TCGA_HUB = "https://tcga.xenahubs.net/download/"

# key -> (url, expected sha256, size in bytes). Hashes are those of the files the
# published results were computed on (verified identical to the hub on 2026-12-07).
FILES = {
    "clinical": (
        PANCAN_HUB + "TCGA_PanCan33_iCluster_k28_tumor.gz",
        "b7cf2f31f23ca786623f58ab4bbacdd2c490f6de65e1dea07f209519a22553a8",
        31993,
    ),
    "expression": (
        PANCAN_HUB + "EB%2B%2BAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz",
        "a00532ec86af8c07630c618f10f6277f09c484d0a9c17db5901edf95c7714b38",
        331000731,
    ),
    "mirna": (
        PANCAN_HUB + "pancanMiRs_EBadjOnProtocolPlatformWithoutRepsWithUnCorrectMiRs_08_04_16.xena.gz",
        "9708a1d64be61267373077df5bfcb350757e4cd4291fafe04b97a2b4e8fc45c6",
        10944889,
    ),
    "cnv": (
        TCGA_HUB + "TCGA.PANCAN.sampleMap%2FGistic2_CopyNumber_Gistic2_all_data_by_genes.gz",
        "9f98810361c9d0e262c79da256ab5b663b0530f890348200b9ce0ed40dd9b1b6",
        468113188,
    ),
}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dst, size):
    """Stream url to dst via a temporary file; the rename happens only on success."""
    tmp = dst + ".part"
    with requests.get(url, stream=True, timeout=120, allow_redirects=True) as r:
        r.raise_for_status()
        done = 0
        with open(tmp, "wb") as fh:
            for block in r.iter_content(chunk_size=1 << 20):
                fh.write(block)
                done += len(block)
                print(f"\r  {done / 1e6:7.0f} / {size / 1e6:.0f} MB", end="", flush=True)
    print()
    return tmp


def download(out_dir, keys=None, verify=True):
    os.makedirs(out_dir, exist_ok=True)
    failed = []
    for key, (url, expected, size) in FILES.items():
        if keys and key not in keys:
            continue
        dst = os.path.join(out_dir, f"{key}.tsv.gz")
        try:
            if os.path.exists(dst):
                print(f"[exists] {dst}")
                path = dst
            else:
                print(f"[download] {key} <- {url}")
                path = fetch(url, dst, size)
            if verify:
                got = sha256(path)
                if got != expected:
                    raise ValueError(f"SHA-256 mismatch for {key}: expected {expected}, got {got}")
                print(f"[ok] {key}: SHA-256 verified")
            if path != dst:
                os.replace(path, dst)
        except Exception as e:  # report every file, then fail at the end
            print(f"[error] {key}: {e}", file=sys.stderr)
            failed.append(key)
    return failed


def main():
    ap = argparse.ArgumentParser(description="Download the TCGA Pan-Cancer matrices from UCSC Xena.")
    ap.add_argument("--out", default="data/raw/tcga_pancan", help="Output directory for the raw files")
    ap.add_argument("--keys", default=None,
                    help="Comma-separated subset of: " + ",".join(FILES))
    ap.add_argument("--no-verify", action="store_true",
                    help="Skip the SHA-256 check (only to test a newer upstream release).")
    args = ap.parse_args()
    keys = args.keys.split(",") if args.keys else None
    if keys and set(keys) - set(FILES):
        ap.error(f"unknown keys: {sorted(set(keys) - set(FILES))}")
    failed = download(args.out, keys, verify=not args.no_verify)
    if failed:
        print(f"\n==> FAILED: {', '.join(failed)}. The pipeline cannot continue without them.",
              file=sys.stderr)
        sys.exit(1)
    print("\n==> TCGA raw files ready.")


if __name__ == "__main__":
    main()
