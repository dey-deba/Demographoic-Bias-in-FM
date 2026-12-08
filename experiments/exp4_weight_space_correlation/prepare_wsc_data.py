"""Experiment 4, step 1: combined LUAD + LUSC cohort and 25 shared splits (thesis 4.4).

From Exp/prepare_wsc_data.py, logic unchanged:
  * per model: concat the LUAD and LUSC level-1 manifests, keep slides with all four
    demographics present
  * keep only cases present for ALL models (-> 523 cases / 567 slides in the thesis)
  * 25 case-level 90:10 splits stratified on disease + race (seed = rep - 1, i.e. 0..24),
    computed once on the MMM table and reused for every model
  * each split is flagged distribution_ok if every task has both classes in train and test

LABEL CODING: disease_bin = 1 for LUAD, 0 for LUSC. This is what produced Figure 4.6,
but thesis Table 3.4 says the opposite (LUAD 0, LUSC 1). Flipping it flips the sign of
every cosine similarity. Use --luad-label 0 to follow Table 3.4.

    python experiments/exp4_weight_space_correlation/prepare_wsc_data.py \
        --manifest-template "$L1_MANIFEST" --model-dir $L1_MODEL_DIR --out-dir results/exp4_wsc
"""
import argparse
import os
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split

MODELS = ["MMM", "UNI", "ResNet", "Virchow", "HOptimus"]
METADATA_COLS = ["gender_bin", "race_bin", "ethnicity_bin", "age_bin"]
NUM_REPETITIONS, BASE_SEED, TEST_SIZE = 25, 0, 0.1


def load_model_manifest(template, alias, model, luad_label):
    parts = []
    for cohort, label in (("LUAD", luad_label), ("LUSC", 1 - luad_label)):
        d = pd.read_csv(template.format(MODEL=alias.get(model, model), COHORT=cohort))
        d["case_code"] = d["case_code"].astype(str).str.strip()
        d["disease"], d["disease_bin"] = cohort, label
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    return df[df[METADATA_COLS].notna().all(axis=1)].reset_index(drop=True)


def both_classes_everywhere(train_df, test_df):
    return all(train_df[c].dropna().nunique() >= 2 and test_df[c].dropna().nunique() >= 2
               for c in ["disease_bin"] + METADATA_COLS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-template", required=True)
    ap.add_argument("--model-dir", nargs="*", default=[])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--luad-label", type=int, choices=[0, 1], default=1)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    alias = dict(x.split("=", 1) for x in args.model_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    dfs = {m: load_model_manifest(args.manifest_template, alias, m, args.luad_label) for m in args.models}
    common = set.intersection(*(set(d["case_code"]) for d in dfs.values()))
    dfs = {m: d[d["case_code"].isin(common)].reset_index(drop=True) for m, d in dfs.items()}
    ref = dfs[args.models[0]]
    print(f"Common complete cases: {len(common)} | slides (ref {args.models[0]}): {len(ref)}")

    if (ref.groupby("case_code")["disease_bin"].nunique() > 1).any():
        raise ValueError("A case has both disease labels")

    cases = (ref.groupby("case_code")
             .agg(disease_bin=("disease_bin", "first"), race_bin=("race_bin", "first"))
             .reset_index())
    strata = cases["disease_bin"].astype(int).astype(str) + "_race_" + cases["race_bin"].astype(int).astype(str)
    if (strata.value_counts() < 2).any():
        print("WARNING: a disease+race stratum has <2 cases; stratifying by disease only")
        strata, strat_name = cases["disease_bin"].values, "disease_bin"
    else:
        strat_name = "disease_bin+race_bin"
    print(strata.value_counts().sort_index().to_string() if hasattr(strata, "value_counts") else "")

    split_list = []
    for rep in range(NUM_REPETITIONS):
        tr, te = train_test_split(cases["case_code"].values, test_size=TEST_SIZE,
                                  stratify=strata, random_state=BASE_SEED + rep)
        tr, te = [str(c).strip() for c in tr], [str(c).strip() for c in te]
        ok = both_classes_everywhere(ref[ref["case_code"].isin(tr)], ref[ref["case_code"].isin(te)])
        split_list.append({"rep": rep + 1, "seed": BASE_SEED + rep, "train_cases": tr, "test_cases": te,
                           "distribution_ok": ok})
    print(f"Splits with both classes for every task: {sum(s['distribution_ok'] for s in split_list)}/{NUM_REPETITIONS}")

    for m, d in dfs.items():
        mp = os.path.join(args.out_dir, f"combined_manifest_{m}.csv")
        d.to_csv(mp, index=False)
        ms = [{**s, "n_train_slides": int(d["case_code"].isin(s["train_cases"]).sum()),
               "n_test_slides": int(d["case_code"].isin(s["test_cases"]).sum()),
               "distribution_ok": both_classes_everywhere(d[d["case_code"].isin(s["train_cases"])],
                                                          d[d["case_code"].isin(s["test_cases"])])}
              for s in split_list]
        with open(os.path.join(args.out_dir, f"splits_{m}.pkl"), "wb") as f:
            pickle.dump({"model": m, "splits": ms, "num_repetitions": NUM_REPETITIONS, "base_seed": BASE_SEED,
                         "test_size": TEST_SIZE, "split_level": "case_code", "stratify": strat_name,
                         "luad_label": args.luad_label, "manifest_path": mp}, f)
        print(f"{m}: {len(d)} slides, {d['case_code'].nunique()} cases -> {mp}")


if __name__ == "__main__":
    main()
