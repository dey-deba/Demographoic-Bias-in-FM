"""AUROC strip plots per task x cohort, with corrected 95% CIs and Holm brackets.

Port of the original visualization/exp1vis.py (Figure 4.1), generalised so the same code
also draws Figure 4.3 (stain-normalised L1) and Figure 4.4 (Virchow: mean vs adaptive max vs PRISM).

  * one dot per split AUROC, one colour per model (or per pooling with --hue pooling)
  * black marker + error bar: mean with Nadeau-Bengio corrected 95% CI
    (variance factor 1/r + n_test/n_train, as in the thesis)
  * brackets: pairs with significant_holm == True in the pairwise CSV (no stars, no text)
  * panel title: average AUROC over all points of that panel's configuration

Each --col is one figure column:  --col "LABEL" PAIRWISE_CSV|none TASK=CSV[,CSV...] ...

Figure 4.1:
    python plots/auroc_panels.py --classifier lr --pooling mean --out fig_4_1.pdf \
      --col "L0: Magnification 20x and 40x" results/exp1/L0/stats/pairwise_ALL_corrected_Holm_FDR.csv \
            Sex=results/exp1/L0/results_sex_*.csv Race=... Ethnicity=... Age=... \
      --col "L1: Magnification 5x and 10x" results/exp1/L1/stats/pairwise_ALL_corrected_Holm_FDR.csv \
            Sex=results/exp1/L1/results_sex_*.csv ...
Figure 4.4:
    python plots/auroc_panels.py --classifier lr --pooling any --hue pooling --out fig_4_4.pdf \
      --col "Virchow" none Sex=results/exp3/results_sex_*.csv ...
Works with the old detailed_results.csv files too.
"""
import argparse
import ast
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 10,
                     "ytick.labelsize": 10, "legend.fontsize": 8, "legend.title_fontsize": 8})

DATASET_ORDER = ["LUSC", "LUAD", "LGG"]
TASK_ORDER = ["Sex", "Race", "Ethnicity", "Age"]
TRAIN_RATIO, TEST_RATIO = 0.9, 0.1
CLASSIFIER_LABELS = {"lr": "Logistic Regression", "histgboost": "Histogram Gradient Boosting"}
POOLING_LABELS = {"mean": "Mean Pooling", "adaptmax": "Adaptive Max Pooling", "none": "PRISM", "prism": "PRISM"}


def parse_list(x):
    try:
        return list(ast.literal_eval(str(x).strip().replace("nan", "None")))
    except Exception:
        return []


def norm_pool(x):
    x = str(x).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    return "adaptmax" if x in ("adaptmax", "adaptivemax", "adaptivemaxpooling") else \
        "mean" if x in ("mean", "meanpooling") else x


def corrected_ci(scores):
    s = np.asarray(scores, dtype=float)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return np.nan, np.nan, np.nan
    if len(s) == 1:
        return s[0], s[0], s[0]
    m = s.mean()
    se = np.sqrt((1 / len(s) + TEST_RATIO / TRAIN_RATIO) * s.var(ddof=1))
    t = stats.t.ppf(0.975, df=len(s) - 1)
    return m, m - t * se, m + t * se


def load_points(spec, clf, pool):
    paths = []
    for p in spec.split(","):
        hits = sorted(glob.glob(p), key=os.path.getmtime)
        if not hits:
            raise FileNotFoundError(p)
        paths.append(hits[-1])
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df["mean_auc"] = pd.to_numeric(df["mean_auc"], errors="coerce")
    df["pooling"] = df["pooling"].map(norm_pool)
    df = df[df["classifier"].str.lower() == clf]
    if pool != "any":
        df = df[df["pooling"] == norm_pool(pool)]
    if df.empty:
        raise ValueError(f"No rows for classifier={clf} pooling={pool} in {paths}")
    avg = df["mean_auc"].mean()
    df = df.assign(auc=df["test_aucs"].map(parse_list)).explode("auc")
    df["auc"] = pd.to_numeric(df["auc"], errors="coerce")
    df = df.dropna(subset=["auc"])
    order = [d for d in DATASET_ORDER if d in set(df["dataset"].astype(str))] or sorted(df["dataset"].unique())
    df["dataset"] = pd.Categorical(df["dataset"], categories=order, ordered=True)
    df["pooling_label"] = df["pooling"].map(lambda p: POOLING_LABELS.get(p, p))
    return df, avg, order


def load_sig_pairs(pairwise_csv, task):
    if pairwise_csv in (None, "none") or not os.path.exists(pairwise_csv):
        return []
    pw = pd.read_csv(pairwise_csv)
    pw = pw[pw["task"].astype(str) == task]
    if "metric" in pw:
        pw = pw[pw["metric"].astype(str).str.upper() == "AUC"]
    pw = pw[pw["significant_holm"].astype(str).str.upper().str.strip().isin(["TRUE", "1", "YES"])]
    return [(str(r.model_a), str(r.model_b), str(r.dataset)) for r in pw.itertuples()]


def plot_panel(ax, spec, pairwise_csv, task, clf, pool, hue, show_ylabel):
    df, avg, order = load_points(spec, clf, pool)
    hue_col = "model" if hue == "model" else "pooling_label"
    hue_order = sorted(df[hue_col].astype(str).unique())
    palette = dict(zip(hue_order, sns.color_palette("colorblind", len(hue_order))))

    sns.stripplot(data=df, x="dataset", y="auc", hue=hue_col, order=order, hue_order=hue_order, palette=palette,
                  dodge=True, jitter=0.15, alpha=0.65, size=2.5, ax=ax)
    handles, labels = ax.get_legend_handles_labels()
    cols = [c for c in ax.collections if hasattr(c, "get_offsets")]

    k, xpos, top = 0, {}, {}
    for d in order:
        for h in hue_order:
            sub = df[(df["dataset"].astype(str) == str(d)) & (df[hue_col].astype(str) == h)]
            if sub.empty or k >= len(cols):
                k += 1
                continue
            off = cols[k].get_offsets()
            k += 1
            if len(off) == 0:
                continue
            x = np.asarray(off)[:, 0].mean()
            m, lo, hi = corrected_ci(sub["auc"].values)
            xpos[(str(d), h)] = x
            top[(str(d), h)] = hi if not np.isnan(hi) else m
            ax.errorbar(x=x, y=m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="black", elinewidth=0.9,
                        capsize=2, zorder=6)
            ax.scatter(x, m, s=12, color=tuple(np.clip(np.array(palette[h]) * 0.6, 0, 1)), edgecolor="black",
                       linewidth=0.25, zorder=7)

    stack, ymax, drawn = {}, 1.0, False
    for a, b, d in (load_sig_pairs(pairwise_csv, task) if hue == "model" else []):
        x1, x2 = xpos.get((d, a)), xpos.get((d, b))
        if x1 is None or x2 is None:
            continue
        base = max(top.get((d, a), 0.5), top.get((d, b), 0.5)) + 0.035
        y = max(stack.get(d, base), base)
        stack[d] = y + 0.070
        x1, x2 = sorted((x1, x2))
        ax.plot([x1, x1, x2, x2], [y, y + 0.014, y + 0.014, y], lw=0.8, color="black", clip_on=False, zorder=20)
        drawn, ymax = True, max(ymax, y + 0.12)

    ax.set_title(f"{task}: Avg AUROC = {avg:.2f}", fontsize=8, pad=2)
    ax.set_ylim(0, max(1.18, ymax) if drawn else 1)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    if show_ylabel:
        ax.set_ylabel("AUROC", fontsize=8)
    else:
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelleft=False, left=False)
    ax.set_xlabel("")
    ax.tick_params(labelsize=8)
    if ax.get_legend():
        ax.get_legend().remove()
    return handles[:len(hue_order)], labels[:len(hue_order)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--col", nargs="+", action="append", required=True, metavar="ARG")
    ap.add_argument("--classifier", default="lr")
    ap.add_argument("--pooling", default="mean", help="mean | adaptmax | none | any")
    ap.add_argument("--hue", choices=["model", "pooling"], default="model")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True, help=".pdf or .png")
    args = ap.parse_args()

    cols = []
    for c in args.col:
        label, pw, *task_specs = c
        cols.append((label, pw, dict(t.split("=", 1) for t in task_specs)))
    tasks = [t for t in TASK_ORDER if any(t in spec for _, _, spec in cols)]

    sns.set_theme(style="whitegrid", palette="colorblind")
    fig, axes = plt.subplots(len(tasks), len(cols), figsize=(3.07 * len(cols), 1.8 * len(tasks)),
                             sharex=True, squeeze=False)
    title = args.title or (f"{CLASSIFIER_LABELS.get(args.classifier, args.classifier)} + "
                           f"{POOLING_LABELS.get(norm_pool(args.pooling), 'all poolings')}")
    fig.suptitle(title, fontsize=11, y=0.995, fontweight="bold")

    handles = labels = None
    for j, (label, pw, spec) in enumerate(cols):
        for i, task in enumerate(tasks):
            if task in spec:
                h, l = plot_panel(axes[i, j], spec[task], pw, task, args.classifier, args.pooling, args.hue, j == 0)
                handles, labels = handles or h, labels or l
            else:
                axes[i, j].axis("off")
        if len(cols) > 1:
            axes[0, j].text(0.5, 1.32, label, transform=axes[0, j].transAxes, ha="center", va="bottom",
                            fontsize=10, fontweight="bold")
        axes[-1, j].set_xlabel("Dataset", fontsize=8, labelpad=4)

    dummy = Line2D([], [], linestyle="none", marker=None)
    fig.legend([dummy] + handles, [("Model:" if args.hue == "model" else "Pooling:")] + labels, loc="lower center",
               bbox_to_anchor=(0.5, -0.005), ncol=len(labels) + 1, frameon=True, handlelength=0.7,
               columnspacing=0.8, borderpad=0.3, labelspacing=0.3, markerscale=2)
    plt.tight_layout(rect=[0.04, 0.08, 0.99, 0.965])
    plt.subplots_adjust(hspace=0.45, wspace=0.12, bottom=0.12, top=0.91)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02, dpi=300)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
