"""Pairwise model comparisons with Holm and FDR-BH correction (thesis 2.5, 3.8, 4.1).

Port of the original STAT/holmfdr.py, same logic:
  * one classifier + pooling (default LR + mean)
  * per task and cohort, every model pair that involves a reference model (--focus)
  * Nadeau-Bengio corrected resampled t-test, two-sided, test ratio 0.1
  * Holm and FDR-BH applied ONCE across all tests in the run (all tasks x cohorts x pairs)
The output pairwise_ALL_corrected_Holm_FDR.csv is what plots/auroc_panels.py reads for the
significance brackets.

Original bug fixed: holmfdr.py had FOCUS_MODELS = {"ResNet18", "MMM"} for L0, but the model is
called "ResNet" in the results, so at L0 no ResNet comparisons were made (48 tests instead of 84).

    python experiments/exp1_magnification/pairwise_stats.py \
        --results Sex=results/exp1/L0/results_sex_*.csv Race=... Ethnicity=... Age=... \
        --out-dir results/exp1/L0/stats
"""
import argparse
import ast
import glob
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from common.stats import corrected_resampled_ttest  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

DATASET_ORDER = ["LUSC", "LUAD", "LGG"]


def parse_list(x):
    if isinstance(x, (list, np.ndarray)):
        return list(x)
    try:
        return list(ast.literal_eval(str(x).strip().replace("nan", "None")))
    except Exception:
        return []


def resolve(path_or_glob):
    hits = sorted(glob.glob(path_or_glob), key=os.path.getmtime)
    if not hits:
        raise FileNotFoundError(path_or_glob)
    if len(hits) > 1:
        print(f"  {len(hits)} files match {path_or_glob}; using the newest: {hits[-1]}")
    return hits[-1]


def pairwise_for_cohort(g, focus):
    rows = []
    models = sorted(g["model"].unique())
    for a, b in itertools.combinations(models, 2):
        if a not in focus and b not in focus:
            continue
        sa = np.array(g.loc[g.model == a, "aucs"].iloc[0], dtype=float)
        sb = np.array(g.loc[g.model == b, "aucs"].iloc[0], dtype=float)
        d, t, p, _ = corrected_resampled_ttest(sa, sb)
        rows.append(dict(metric="AUC", model_a=a, model_b=b, mean_score_a=float(np.mean(sa)),
                         mean_score_b=float(np.mean(sb)), mean_difference_a_minus_b=d, t_stat=t, p_value_raw=p,
                         better_model=np.nan if np.isnan(d) else (a if d > 0 else b if d < 0 else "tie")))
    return rows


def sort_rows(df):
    df["dataset"] = pd.Categorical(df["dataset"], categories=DATASET_ORDER, ordered=True)
    return df.sort_values(["task", "metric", "dataset", "p_value_raw"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, metavar="TASK=CSV",
                    help="one results CSV per task (run_probe.py output or the old detailed_results.csv)")
    ap.add_argument("--focus", nargs="+", default=["ResNet", "MMM"])
    ap.add_argument("--classifier", default="lr")
    ap.add_argument("--pooling", default="mean")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    parts = []
    for item in args.results:
        task, path = item.split("=", 1)
        df = pd.read_csv(resolve(path))
        df = df[(df.classifier.str.lower() == args.classifier) & (df.pooling.str.lower() == args.pooling)].copy()
        df["aucs"] = df["test_aucs"].map(parse_list)
        rows = []
        for cohort, g in df.groupby("dataset", sort=True):
            for r in pairwise_for_cohort(g, set(args.focus)):
                rows.append({**r, "task": task, "dataset": cohort})
        if rows:
            t = sort_rows(pd.DataFrame(rows))
            t.to_csv(os.path.join(args.out_dir, f"pairwise_{task}_raw.csv"), index=False)
            parts.append(t)

    allr = sort_rows(pd.concat(parts, ignore_index=True))
    allr.to_csv(os.path.join(args.out_dir, "pairwise_ALL_raw.csv"), index=False)

    ok = np.isfinite(allr["p_value_raw"].to_numpy())
    allr["significant_raw_0.05"] = allr["p_value_raw"] < args.alpha
    for name, method in (("holm", "holm"), ("fdr_bh", "fdr_bh")):
        allr[f"p_value_{name}"], allr[f"significant_{name}"] = np.nan, False
        rej, padj, _, _ = multipletests(allr.loc[ok, "p_value_raw"], alpha=args.alpha, method=method)
        allr.loc[ok, f"p_value_{name}"], allr.loc[ok, f"significant_{name}"] = padj, rej
    allr = sort_rows(allr)
    out = os.path.join(args.out_dir, "pairwise_ALL_corrected_Holm_FDR.csv")
    allr.to_csv(out, index=False)
    for (task, metric), sub in allr.groupby(["task", "metric"], observed=True):
        sub.to_csv(os.path.join(args.out_dir, f"pairwise_{task}_{metric}_corrected.csv"), index=False)

    sig = allr[allr["significant_holm"]]
    print(f"{len(allr)} tests, {len(sig)} significant after Holm -> {out}")
    if len(sig):
        print(sig[["task", "dataset", "model_a", "model_b", "mean_difference_a_minus_b", "p_value_holm"]].to_string(index=False))


if __name__ == "__main__":
    main()
