"""Rebuild wsi_embedding_manifest.csv from the .pt files already on disk.

Use this if an extraction job crashed before writing its manifest (this is what
L0/testManifest.py did for the L0 runs, producing *_REBUILT.csv).

    python -m embeddings.rebuild_manifest --emb-dir /data/L0WSIEmb/embeddings_UNI/LGG
"""
import argparse
from pathlib import Path

import pandas as pd

from embeddings.extract_embeddings import row_from_saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", required=True, help="<out-dir>/<COHORT> folder that contains embeddings/")
    ap.add_argument("--out", default=None, help="default: <emb-dir>/wsi_embedding_manifest.csv")
    args = ap.parse_args()

    root = Path(args.emb_dir)
    rows, failed = [], []
    for pt in sorted((root / "embeddings").glob("*/wsi_embeddings.pt")):
        try:
            rows.append(row_from_saved(pt, root.name, pt.parent.name))
        except Exception as e:
            failed.append({"path": str(pt), "error": str(e)})

    out = Path(args.out) if args.out else root / "wsi_embedding_manifest.csv"
    pd.DataFrame(rows).drop_duplicates("group_id").to_csv(out, index=False)
    print(f"{len(rows)} slides -> {out}")
    if failed:
        pd.DataFrame(failed).to_csv(out.with_name("failed_pt_reads.csv"), index=False)
        print(f"{len(failed)} unreadable files listed in failed_pt_reads.csv")


if __name__ == "__main__":
    main()
