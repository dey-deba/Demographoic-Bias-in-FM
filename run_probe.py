"""Probe frozen slide embeddings for one label (demographic or disease).

Replaces L0/trainBinary.py, L0/TRAIN_PRE.py, L0/trainfinalnew.py, L0/TRAIN_ALL.py
and L0/PRISM_TRAIN.py, which all ran the same loop with different hard-coded paths.

Example (Experiment 1, L0, sex):
    python run_probe.py --task gender_bin \
        --cohorts LGG LUAD LUSC --models MMM UNI ResNet Virchow HOptimus \
        --manifest-template "/data/L0WSIEmb/embeddings_{MODEL}/{COHORT}/wsi_embedding_manifest.csv" \
        --splits-template "splits/L0/{COHORT}_{TASK}.pkl" \
        --pooling mean adaptmax --classifiers lr histgboost \
        --out-dir results/exp1/L0

Template placeholders: {MODEL} (after --model-dir aliasing), {COHORT}, {TASK} (sex/race/ethnicity/age/disease).
"""
import argparse
import os
from datetime import datetime

import numpy as np
import pandas as pd

from common.dataset import load_manifest, pooled_matrix
from common.probe import evaluate_over_splits, seed_everything
from common.splits import TASK_TOKENS, load_splits


def parse_alias(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="label column, e.g. gender_bin race_bin ethnicity_bin age_bin")
    ap.add_argument("--cohorts", nargs="+", default=["LGG", "LUAD", "LUSC"])
    ap.add_argument("--models", nargs="+", default=["MMM", "ResNet", "UNI", "Virchow", "HOptimus"])
    ap.add_argument("--model-dir", nargs="*", default=[],
                    help="map model name to folder name used in the template, e.g. ResNet=RESNET18 HOptimus=HOPTIMUS")
    ap.add_argument("--manifest-template", required=True)
    ap.add_argument("--splits-template", required=True)
    ap.add_argument("--pooling", nargs="+", default=["mean", "adaptmax"], choices=["mean", "adaptmax", "none"])
    ap.add_argument("--classifiers", nargs="+", default=["lr", "histgboost"], choices=["lr", "histgboost"])
    ap.add_argument("--embed-key", default="embeddings", help="'embeddings' for patch tensors, 'slide_embedding' for PRISM")
    ap.add_argument("--tag", default="", help="free text stored in the results (e.g. L0, L1, stainnorm)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    alias = parse_alias(args.model_dir)
    token = TASK_TOKENS.get(args.task, args.task)
    os.makedirs(args.out_dir, exist_ok=True)

    results = []
    for cohort in args.cohorts:
        splits_path = args.splits_template.format(COHORT=cohort, TASK=token)
        if not os.path.exists(splits_path):
            print(f"[SKIP] missing splits {splits_path}")
            continue
        splits = load_splits(splits_path)["splits"]

        for model in args.models:
            manifest = args.manifest_template.format(MODEL=alias.get(model, model), COHORT=cohort, TASK=token)
            if not os.path.exists(manifest):
                print(f"[SKIP] missing manifest {manifest}")
                continue
            df = load_manifest(manifest, label_col=args.task)
            y_all = df["label"].to_numpy(dtype=int)
            case_all = df["case_code"].to_numpy()
            print(f"\n=== {args.task} | {cohort} | {model} | slides={len(df)} cases={df['case_code'].nunique()} "
                  f"labels={df['label'].value_counts().sort_index().to_dict()}")

            for pooling in args.pooling:
                seed_everything()
                X_all = pooled_matrix(df, pooling, embed_key=args.embed_key)
                for clf in args.classifiers:
                    print(f"--- pooling={pooling} clf={clf}")
                    aucs = evaluate_over_splits(X_all, y_all, case_all, splits, clf)
                    mean, std = float(np.nanmean(aucs)), float(np.nanstd(aucs))
                    print(f"FINAL {mean:.4f} +/- {std:.4f} (valid {np.isfinite(aucs).sum()}/{len(aucs)})")
                    results.append({
                        "tag": args.tag, "task": args.task, "dataset": cohort, "model": model,
                        "pooling": pooling, "classifier": clf,
                        "mean_auc": mean, "std_auc": std,
                        "valid_reps": int(np.isfinite(aucs).sum()),
                        "test_aucs": aucs.tolist(),
                        "manifest": manifest, "splits": splits_path,
                    })

    if not results:
        print("No results.")
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out_dir, f"results_{token}_{stamp}.csv")
    pd.DataFrame(results).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
