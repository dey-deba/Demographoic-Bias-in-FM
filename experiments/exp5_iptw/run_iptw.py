"""Experiment 5, step 2: LUAD vs LUSC with and without IPTW sample weights (thesis 4.5).

From L0/prop.py: mean pooling + Logistic Regression, same 25 splits for both
settings; the weighted fit passes stabilized_weight as sample_weight. Slides with a
missing weight are dropped (prop.py did the same).
Added: Nadeau-Bengio test weighted vs unweighted with Holm correction (thesis 4.5), and a
fix for prop.py's delta table, which looked for a weighting mode called "none" and was
always empty.

    python experiments/exp5_iptw/run_iptw.py \
        --manifest UNI=results/exp5_iptw/UNI_with_iptw.csv ... \
        --splits results/exp5_iptw/splits/LUAD_LUSC_disease.pkl --out-dir results/exp5_iptw
"""
import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from common.dataset import load_manifest, pooled_matrix  # noqa: E402
from common.probe import evaluate_over_splits, seed_everything  # noqa: E402
from common.splits import load_splits  # noqa: E402
from common.stats import corrected_resampled_ttest, holm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", action="append", required=True, metavar="MODEL=PATH")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    splits = load_splits(args.splits)["splits"]

    rows = []
    for item in args.manifest:
        model, path = item.split("=", 1)
        seed_everything()
        df = load_manifest(path, label_col="disease_bin")
        df = df.dropna(subset=["stabilized_weight"]).reset_index(drop=True)
        X = pooled_matrix(df, "mean")
        y, cases, w = df["label"].to_numpy(int), df["case_code"].to_numpy(), df["stabilized_weight"].to_numpy(float)
        print(f"\n=== {model}: {len(df)} slides | weights min {w.min():.3f} mean {w.mean():.3f} max {w.max():.3f}")
        for mode, weights in (("unweighted", None), ("disease_iptw", w)):
            aucs = evaluate_over_splits(X, y, cases, splits, "lr", weights=weights, verbose=False)
            print(f"  {mode:12s} AUROC {np.nanmean(aucs):.3f} +/- {np.nanstd(aucs):.3f}")
            rows.append(dict(model=model, weighting=mode, mean_auc=np.nanmean(aucs), std_auc=np.nanstd(aucs),
                             test_aucs=aucs.tolist()))

    res = pd.DataFrame(rows)
    tests = []
    for model, g in res.groupby("model"):
        a = g.set_index("weighting")
        d, t, p, n = corrected_resampled_ttest(a.loc["disease_iptw", "test_aucs"], a.loc["unweighted", "test_aucs"])
        tests.append(dict(model=model, auc_weighted=a.loc["disease_iptw", "mean_auc"],
                          auc_unweighted=a.loc["unweighted", "mean_auc"], delta=d, t=t, p=p, n_pairs=n))
    tests = pd.DataFrame(tests)
    tests["p_holm"], tests["significant"] = holm(tests["p"])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res.to_csv(os.path.join(args.out_dir, f"detailed_results_{stamp}.csv"), index=False)
    tests.to_csv(os.path.join(args.out_dir, f"weighted_vs_unweighted_{stamp}.csv"), index=False)
    print("\n(Table 4.6)\n", tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
