"""Step 1: copy the slides listed in a clinical table into a cohort folder.

Merges ExtractLuad.py (matched on slide file name) and ExtractLusc.py (matched on
TCGA submitter id, first slide folder per patient). LGG was used directly from
/deep_learning/input/data/mmm/tcga_lgg and did not need this step.

    python preprocessing/01_select_slides.py --table tcga_luad_all_clean.csv --match slide_id \
        --src /deep_learning/input/data/mmm/lung_tcga --dst /data/tcga_luad
    python preprocessing/01_select_slides.py --table tcga_lusc_all_clean.csv --match submitter_id \
        --src /deep_learning/input/data/mmm/lung_tcga --dst /data/tcga_lusc
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--match", choices=["slide_id", "submitter_id"], required=True,
                    help="slide_id: column 'slide_id' = .svs file name (LUAD). "
                         "submitter_id: column 'cases.submitter_id' = TCGA-XX-XXXX (LUSC)")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.table)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    index = {}
    for svs in Path(args.src).rglob("*.svs"):
        key = svs.name if args.match == "slide_id" else "-".join(svs.name.split("-")[:3])
        index.setdefault(key, svs.parent)   # first occurrence only (as in ExtractLusc.py)

    wanted = set(df["slide_id" if args.match == "slide_id" else "cases.submitter_id"].astype(str))
    copied, missing = 0, []
    for key in wanted:
        folder = index.get(key)
        if folder is None:
            missing.append(key)
            continue
        if not (dst / folder.name).exists():
            shutil.copytree(folder, dst / folder.name)
            copied += 1

    print(f"Copied {copied} slide folders to {dst}")
    if missing:
        (dst / "missing.txt").write_text("\n".join(sorted(missing)))
        print(f"{len(missing)} not found, listed in {dst / 'missing.txt'}")


if __name__ == "__main__":
    main()
