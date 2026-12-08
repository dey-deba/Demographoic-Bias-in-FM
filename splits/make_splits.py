"""Create 25 stratified patient-level 90:10 splits for one cohort.

The .pkl files in splits/L0 and splits/L1 are the ones used in the thesis
(see splits/README.md). You only need this script for a new cohort/level or to
check that the files can be regenerated.

    python splits/make_splits.py --manifest /data/.../LGG/wsi_embedding_manifest.csv \
        --cohort LGG --tasks gender_bin race_bin ethnicity_bin age_bin --out-dir splits/L0

Split membership depends on the order of cases in the manifest (first appearance),
so use the same manifest you train on. Any model's manifest gives the same cases.
"""
import argparse
import os
import pickle
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.splits import TASK_TOKENS, make_case_splits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--tasks", nargs="+", default=["gender_bin", "race_bin", "ethnicity_bin", "age_bin"])
    ap.add_argument("--n-reps", type=int, default=25)
    ap.add_argument("--train-ratio", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest, low_memory=False)
    os.makedirs(args.out_dir, exist_ok=True)
    for task in args.tasks:
        s = make_case_splits(df, task, args.cohort, args.n_reps, args.train_ratio, args.seed)
        out = os.path.join(args.out_dir, f"{args.cohort}_{TASK_TOKENS.get(task, task)}.pkl")
        with open(out, "wb") as f:
            pickle.dump(s, f)
        dist = s["case_level_table"][task].value_counts().sort_index().to_dict()
        print(f"{out}: {s['total_cases']} cases {dist}")


if __name__ == "__main__":
    main()
