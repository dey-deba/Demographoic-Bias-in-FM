"""Figures 4.5 and 4.6 from the WSC results (experiments/exp4_weight_space_correlation/run_wsc.py).

  fig_4_5_disease_auroc.png   LUAD vs LUSC AUROC per model (mean over splits)
  fig_4_6_cosine_heatmap.png  mean cosine similarity between disease and demographic weight vectors

The original plotting code for these two figures was not in the repo; layout follows the thesis.

    python plots/wsc_figures.py --detailed results/exp4_wsc/wsc_results_detailed_*.csv --out-dir results/exp4_wsc
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

MODEL_ORDER = ["MMM", "UNI", "ResNet", "Virchow", "HOptimus"]
TASKS = {"gender_bin": "Sex", "race_bin": "Race", "ethnicity_bin": "Ethnicity", "age_bin": "Age"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detailed", required=True, help="wsc_results_detailed_*.csv (newest match is used)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    path = sorted(glob.glob(args.detailed), key=os.path.getmtime)[-1]
    df = pd.read_csv(path)
    order = [m for m in MODEL_ORDER if m in set(df.model)]
    os.makedirs(args.out_dir, exist_ok=True)

    plt.figure(figsize=(5, 3.5))
    sns.barplot(data=df, x="model", y="auc_disease", order=order, errorbar=None, palette="colorblind", hue="model",
                legend=False)
    plt.ylim(0, 1)
    plt.xlabel("Model")
    plt.ylabel("Disease AUROC")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "fig_4_5_disease_auroc.png"), dpi=300)
    plt.close()

    cos = df.groupby("model")[[f"cosine_{t}" for t in TASKS]].mean().reindex(order)
    cos.columns = list(TASKS.values())
    plt.figure(figsize=(6, 3.5))
    lim = max(0.4, cos.abs().max().max())
    sns.heatmap(cos, annot=True, fmt=".2f", cmap="coolwarm", vmin=-lim, vmax=lim,
                cbar_kws={"label": "Cosine similarity"})
    plt.xlabel("Demographic attribute")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "fig_4_6_cosine_heatmap.png"), dpi=300)
    plt.close()
    print(cos.round(2).to_string())
    print(f"Saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
