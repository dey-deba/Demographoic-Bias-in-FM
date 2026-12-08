"""Step 1: collect the slides of one cohort into its own folder, with the SAME rule for LGG, LUAD and LUSC.

Rule (default): every diagnostic (DX) slide of every patient listed in the cohort's clinical table.
Patients are matched on the TCGA patient ID (TCGA-XX-XXXX, first three parts of the slide name).

    python preprocessing/01_select_slides.py --table <data>/metaData/tcga_lgg_metaData.csv \
        --src /deep_learning/input/data/mmm/tcga_lgg --dst <data>/slides/LGG --link
    python preprocessing/01_select_slides.py --table <data>/metaData/tcga_luad_metaData.csv \
        --src /deep_learning/input/data/mmm/lung_tcga --dst <data>/slides/LUAD
    python preprocessing/01_select_slides.py --table <data>/metaData/tcga_lusc_metaData.csv \
        --src /deep_learning/input/data/mmm/lung_tcga --dst <data>/slides/LUSC

The table needs a 'cases.submitter_id' (or 'case_code') column with patient IDs.

How the thesis data was made (only needed to reproduce it exactly; not consistent across cohorts):
  LGG   no selection, the whole tcga_lgg folder was used          -> all DX slides (628 / 361 in Exp3 data)
  LUAD  ExtractLuad.py, matched on slide file names in the table  -> all listed slides (515 / 452 at L0)
        reproduce with: --legacy-match slide_id --table tcga_luad_all_clean.csv
  LUSC  ExtractLusc.py, matched on patient ID, FIRST folder found -> 1 slide per patient (478 / 478 at L0),
        for 8 patients a DX2+ slide instead of DX1
        reproduce with: --first-slide-only --table tcga_lusc_all_clean.csv
"""
import argparse
import os
import re
import shutil
from pathlib import Path

import pandas as pd

DX = re.compile(r"^TCGA-\w\w-\w{4}-\d\d\w-\d\d-DX", re.I)


def patient_id(name: str) -> str:
    return "-".join(name.split("-")[:3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="clinical table of the cohort")
    ap.add_argument("--src", required=True, help="folder searched recursively for *.svs")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--link", action="store_true", help="symlink slide folders instead of copying (saves space)")
    ap.add_argument("--include-non-dx", action="store_true", help="also take non-diagnostic (TS/BS frozen) slides")
    ap.add_argument("--first-slide-only", action="store_true", help="LEGACY (thesis LUSC): one slide per patient")
    ap.add_argument("--legacy-match", choices=["slide_id"], help="LEGACY (thesis LUAD): match on 'slide_id' column")
    args = ap.parse_args()

    df = pd.read_csv(args.table)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    if args.legacy_match == "slide_id":
        wanted = set(df["slide_id"].astype(str))
        key_of = lambda svs: svs.name
    else:
        col = "cases.submitter_id" if "cases.submitter_id" in df else "case_code"
        wanted = set(df[col].astype(str).str.strip())
        key_of = lambda svs: patient_id(svs.name)

    found = {}
    for svs in sorted(Path(args.src).rglob("*.svs")):
        if not args.include_non_dx and not args.legacy_match and not DX.match(svs.name):
            continue
        k = key_of(svs)
        if k not in wanted:
            continue
        found.setdefault(k, [])
        if args.first_slide_only and found[k]:
            continue
        if svs.parent not in found[k]:
            found[k].append(svs.parent)

    done = 0
    for folders in found.values():
        for f in folders:
            target = dst / f.name
            if target.exists():
                continue
            if args.link:
                os.symlink(f.resolve(), target, target_is_directory=True)
            else:
                shutil.copytree(f, target)
            done += 1

    missing = sorted(wanted - set(found))
    n_slides = sum(len(v) for v in found.values())
    print(f"{len(found)} patients, {n_slides} slides selected; {done} new folders in {dst}")
    if missing:
        (dst / "missing.txt").write_text("\n".join(missing))
        print(f"{len(missing)} not found, listed in {dst / 'missing.txt'}")


if __name__ == "__main__":
    main()
