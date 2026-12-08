"""Experiment 2: did stain normalisation lower AUROC? (thesis 4.2)

For every task x cohort x model (LR + mean pooling), a one-sided Nadeau-Bengio test
of H1: AUROC(normal L1) > AUROC(stain-normalised L1) over the same 25 splits,
then Holm (and FDR-BH) across all comparisons, as in the original
STAT/STAIN_NORMALIZATION/stain_normalization_one_sided_paired_test.csv (its script was not
uploaded). Unlike that file, ResNet is included (it was missing there, 48 instead of 60 tests).
Both runs must use the same split files, otherwise the pairing is meaningless.
"""
import argparse
import ast
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from common.stats import corrected_resampled_ttest, holm  # noqa: E402

KEY = ["task", "dataset", "model", "pooling", "classifier"]


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df["test_aucs"] = df["test_aucs"].apply(lambda s: np.array(ast.literal_eval(s.replace("nan", "None")), dtype=float))
    return df[(df["classifier"] == "lr") & (df["pooling"] == "mean")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", nargs="+", required=True)
    ap.add_argument("--stainnorm", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    a, b = load(args.normal), load(args.stainnorm)
    m = a.merge(b, on=KEY, suffixes=("_normal", "_stain"))
    rows = []
    for r in m.itertuples():
        if os.path.basename(r.splits_normal) != os.path.basename(r.splits_stain):
            print(f"WARNING: different split files for {r.task}/{r.dataset}/{r.model}")
        d, t, p, n = corrected_resampled_ttest(r.test_aucs_normal, r.test_aucs_stain, alternative="greater")
        rows.append(dict(task=r.task, dataset=r.dataset, model=r.model,
                         auc_normal=r.mean_auc_normal, auc_stainnorm=r.mean_auc_stain,
                         mean_diff=d, t=t, p_one_sided=p, n_pairs=n))
    res = pd.DataFrame(rows)
    res["p_holm"], res["significant"] = holm(res["p_one_sided"])
    from statsmodels.stats.multitest import multipletests
    ok = res["p_one_sided"].notna()
    res["p_fdr_bh"] = np.nan
    if ok.any():
        res.loc[ok, "p_fdr_bh"] = multipletests(res.loc[ok, "p_one_sided"], method="fdr_bh")[1]
    res = res.sort_values("p_holm")
    res.to_csv(args.out, index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
