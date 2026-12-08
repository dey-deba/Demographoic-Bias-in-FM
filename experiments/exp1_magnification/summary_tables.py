"""Experiment 1: summary tables 4.1-4.4 and Figure 4.2 from the run_probe.py results.

  table_4_1_task_classifier_pooling.csv   mean AUROC per task x classifier+pooling, L0 vs L1
  table_4_2_task.csv                      mean AUROC per task, L0 vs L1
  table_4_3_model.csv                     mean AUROC per model, L0 vs L1
  table_4_4_classifier_pooling.csv        mean AUROC per classifier+pooling
  fig_4_2_classifier_pooling.png          mean AUROC per task for each classifier+pooling

Averages are plain means of the per-configuration mean AUROCs. The original table script was not
in the repo, so check these against the thesis tables. Significance tests: pairwise_stats.py.
"""
import argparse
import ast
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df["test_aucs"] = df["test_aucs"].apply(lambda s: np.array(ast.literal_eval(s.replace("nan", "None")), dtype=float)
                                            if isinstance(s, str) else s)
    df["combo"] = df["classifier"] + "+" + df["pooling"]
    return df


def by_level(df, keys):
    t = df.groupby(keys + ["tag"])["mean_auc"].mean().unstack("tag").round(3)
    if {"L0", "L1"} <= set(t.columns):
        t["mean"] = t[["L0", "L1"]].mean(axis=1).round(3)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    df = load(args.results)
    os.makedirs(args.out_dir, exist_ok=True)
    tables = {
        "table_4_1_task_classifier_pooling.csv": by_level(df, ["task", "combo"]),
        "table_4_2_task.csv": by_level(df, ["task"]),
        "table_4_3_model.csv": by_level(df, ["model"]),
        "table_4_4_classifier_pooling.csv": df.groupby("combo")["mean_auc"].mean().round(3).to_frame(),
    }
    for name, t in tables.items():
        t.to_csv(os.path.join(args.out_dir, name))
        print(f"\n{name}\n{t}")

    # Figure 4.2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pretty = {"lr+mean": "LR + Mean", "lr+adaptmax": "LR + AdaptiveMax",
              "histgboost+mean": "HistGB + Mean", "histgboost+adaptmax": "HistGB + AdaptiveMax"}
    names = {"gender_bin": "Sex", "race_bin": "Race", "ethnicity_bin": "Ethnicity", "age_bin": "Age"}
    t = df.groupby(["task", "combo"])["mean_auc"].mean().unstack("combo")
    t.index = [names.get(i, i) for i in t.index]
    t = t.reindex([n for n in ["Sex", "Race", "Ethnicity", "Age"] if n in t.index])
    t.loc["Average"] = t.mean()
    ax = t[[c for c in pretty if c in t.columns]].rename(columns=pretty).plot.bar(figsize=(8, 4), rot=0)
    ax.axhline(0.5, ls="--", color="grey", lw=1)
    ax.set_ylim(0.4, 0.8)
    ax.set_xlabel("Classification task")
    ax.set_ylabel("Mean AUROC across models")
    ax.set_title("Comparison of classifier and pooling combinations")
    ax.legend(title="Combination", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "fig_4_2_classifier_pooling.png"), dpi=300)
    print("Saved fig_4_2_classifier_pooling.png")

if __name__ == "__main__":
    main()
