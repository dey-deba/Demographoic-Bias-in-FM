"""Step 3: one CSV row per patch with the patient's demographics and binary labels.

Merges L0/getManifestL0.py (patch listing + clinical join) and fix.py (label
binarisation). Label definitions (thesis Table 3.4):
    gender_bin    male 0, female 1
    race_bin      white 0, black or african american 1, others -> missing
    ethnicity_bin not hispanic or latino 0, hispanic or latino 1, others -> missing
    age_bin       age_at_index <= median 0, > median 1

The script that originally made age_bin is not in the old repo. Thesis Section 3.3
gives the medians used: LGG 40, LUAD 67, LUSC 68. Pass them with --age-median to
reproduce; without it the median of the cohort's clinical table is used.

Clinical CSV = GDC clinical export with columns cases.submitter_id,
demographic.gender, demographic.race, demographic.ethnicity, demographic.age_at_index.

    python preprocessing/03_build_patch_manifest.py --patch-root /data/patches/L0/LGG \
        --clinical /data/metaData/tcga_lgg_metaData.csv --age-median 40 \
        --out /data/manifests/L0/ManifestLGG.csv
"""
import argparse
import os
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

NA = {"not reported", "not specified", "unknown", "--", "'--", "na", "n/a", ""}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def clean(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().str.lower()
    return s.where(~s.isin(NA), np.nan)


def add_labels(clin: pd.DataFrame, age_median: float | None) -> pd.DataFrame:
    clin = clin.rename(columns={
        "cases.submitter_id": "case_code",
        "demographic.gender": "gender",
        "demographic.race": "race",
        "demographic.ethnicity": "ethnicity",
        "demographic.age_at_index": "age_at_index",
    }).drop_duplicates("case_code")

    g, r, e = clean(clin["gender"]), clean(clin["race"]), clean(clin["ethnicity"])
    clin["gender_bin"] = g.map({"male": 0, "female": 1})
    clin["race_bin"] = r.map({"white": 0, "black or african american": 1})
    clin["ethnicity_bin"] = e.map({"not hispanic or latino": 0, "hispanic or latino": 1})

    age = pd.to_numeric(clin["age_at_index"], errors="coerce")
    med = float(age.median()) if age_median is None else age_median
    clin["age_bin"] = np.where(age.isna(), np.nan, (age > med).astype(float))
    print(f"age_bin threshold (median) = {med}")
    return clin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch-root", required=True, help="output folder of step 2 (or step 2b for stain-normalised)")
    ap.add_argument("--clinical", required=True)
    ap.add_argument("--age-median", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    clin = add_labels(pd.read_csv(args.clinical), args.age_median).set_index("case_code")
    keep = ["gender", "race", "ethnicity", "age_at_index", "gender_bin", "race_bin", "ethnicity_bin", "age_bin"]

    rows, no_meta, no_patch = [], 0, 0
    for folder in sorted(os.listdir(args.patch_root)):
        fp = os.path.join(args.patch_root, folder)
        if not os.path.isdir(fp):
            continue
        slide_id = folder.split(".")[0]
        case = "-".join(slide_id.split("-")[:3])
        if case not in clin.index:
            no_meta += 1
            continue
        patches = [p for p in glob(os.path.join(fp, "*")) if Path(p).suffix.lower() in IMG_EXT]
        if not patches:
            no_patch += 1
            continue
        meta = clin.loc[case, keep].to_dict()
        rows += [{"patch_path": p, "slide_id": slide_id, "case_code": case, "group_id": slide_id, **meta}
                 for p in patches]

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, na_rep="")
    print(f"{len(out)} patches, {out['slide_id'].nunique()} slides, {out['case_code'].nunique()} cases -> {args.out}")
    print(f"skipped: {no_meta} slides without clinical data, {no_patch} empty folders")


if __name__ == "__main__":
    main()
