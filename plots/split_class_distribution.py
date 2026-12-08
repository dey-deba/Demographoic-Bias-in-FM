#!/usr/bin/env python3
"""Figure 3.2: class balance in train/test across the 25 splits (original visualization/correction.py).

    python plots/split_class_distribution.py --input "splits/L0/*.pkl" --out-prefix results/fig_3_2_L0
"""
import matplotlib
matplotlib.use("Agg")
import argparse
import pickle
from pathlib import Path
from typing import Dict, Any, List, Tuple
import glob
import numpy as np
import matplotlib.pyplot as plt

import pandas as pd


def load_pkl(path: Path) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)


def infer_dataset_task_from_filename(path: Path) -> Tuple[str, str]:
    name = path.stem.lower()

    dataset = "UNKNOWN"
    for tok in name.split("_"):
        tok_up = tok.upper()
        if tok_up in {"LGG", "LUAD", "LUSC"}:
            dataset = tok_up
            break

    if "ethnicity" in name:
        task = "Ethnicity"
    elif "race" in name:
        task = "Race"
    elif "sex" in name or "gender" in name:
        task = "Sex"
    elif "age" in name:
        task = "Age"
    else:
        task = "Unknown"

    return dataset, task


def normalize_binary_value(x):
    if pd.isna(x):
        return None

    s = str(x).strip().lower()

    if s in {"0", "0.0", "false"}:
        return 0
    if s in {"1", "1.0", "true"}:
        return 1

    try:
        fx = float(x)
        if fx == 0:
            return 0
        if fx == 1:
            return 1
    except Exception:
        pass

    return x


def get_case_table_and_target(split_obj: Dict[str, Any]):
    # Format 1: case_level_table already present
    if "case_level_table" in split_obj:
        case_df = split_obj["case_level_table"]

        if not isinstance(case_df, pd.DataFrame):
            raise TypeError("'case_level_table' is not a pandas DataFrame.")

        if "case_code" not in case_df.columns:
            raise KeyError(
                f"'case_level_table' must contain 'case_code'. Columns: {list(case_df.columns)}"
            )

        target_col = split_obj.get("target_column", split_obj.get("label_col", None))
        if target_col is None:
            non_case_cols = [c for c in case_df.columns if c != "case_code"]
            if len(non_case_cols) == 1:
                target_col = non_case_cols[0]
            else:
                raise KeyError(
                    "Could not determine target column. "
                    f"Available columns: {list(case_df.columns)}"
                )

        if target_col not in case_df.columns:
            raise KeyError(
                f"Target column '{target_col}' not found in case_level_table. "
                f"Columns: {list(case_df.columns)}"
            )

        return case_df.copy(), target_col

    # Format 2: groups + labels
    if "groups" in split_obj and "labels" in split_obj:
        groups = split_obj["groups"]
        labels = split_obj["labels"]
        target_col = split_obj.get("target_column", split_obj.get("label_col", "label"))

        if len(groups) != len(labels):
            raise ValueError(
                f"Length mismatch: len(groups)={len(groups)} vs len(labels)={len(labels)}"
            )

        case_df = pd.DataFrame({
            "case_code": pd.Series(groups).astype(str),
            target_col: labels
        })

        nunique_per_case = case_df.groupby("case_code")[target_col].nunique(dropna=False)
        bad_cases = nunique_per_case[nunique_per_case > 1]

        if len(bad_cases) > 0:
            raise ValueError(
                "Some case_codes have multiple different labels. "
                f"Examples: {bad_cases.head(10).to_dict()}"
            )

        case_df = case_df.drop_duplicates(subset=["case_code"]).reset_index(drop=True)
        return case_df, target_col

    raise KeyError(
        "Could not find either 'case_level_table' or ('groups' and 'labels'). "
        f"Available keys: {list(split_obj.keys())}"
    )


def get_split_cases(rep: Dict[str, Any], split_kind: str, case_df: pd.DataFrame = None):
    if split_kind == "train":
        for key in ["train_cases", "train_groups", "train_case_codes"]:
            if key in rep:
                return list(map(str, rep[key]))
    elif split_kind == "test":
        for key in ["test_cases", "test_groups", "test_case_codes"]:
            if key in rep:
                return list(map(str, rep[key]))

    if split_kind == "train":
        idx_keys = ["train_idx", "train_indices"]
    elif split_kind == "test":
        idx_keys = ["test_idx", "test_indices"]
    else:
        raise ValueError(f"Unknown split_kind: {split_kind}")

    for key in idx_keys:
        if key in rep:
            if case_df is None:
                raise ValueError(
                    f"Split repetition contains '{key}' but case_df was not provided."
                )
            idx = rep[key]
            return case_df.iloc[idx]["case_code"].astype(str).tolist()

    raise KeyError(
        f"Could not find case list for split_kind='{split_kind}'. "
        f"Available repetition keys: {list(rep.keys())}"
    )


def counts_for_split(case_df: pd.DataFrame, target_col: str, split_cases: List[str]) -> Dict[Any, int]:
    sub = case_df[case_df["case_code"].astype(str).isin(set(map(str, split_cases)))].copy()
    vals = sub[target_col].map(normalize_binary_value)

    vc = vals.value_counts(dropna=False).to_dict()

    out = {0: 0, 1: 0}
    for k, v in vc.items():
        if k in {0, 1}:
            out[k] = int(v)

    return out


def per_repetition_counts(split_obj: Dict[str, Any], dataset: str, task: str, split_kind: str) -> pd.DataFrame:
    if "splits" not in split_obj:
        raise KeyError(f"Missing 'splits' key. Available keys: {list(split_obj.keys())}")

    case_df, target_col = get_case_table_and_target(split_obj)

    normalized_targets = case_df[target_col].map(normalize_binary_value)
    unique_vals = set(v for v in normalized_targets.unique() if v is not None)

    if not unique_vals.issubset({0, 1}):
        raise ValueError(
            f"Task '{task}' is not binary. Unique normalized labels found: {sorted(unique_vals, key=str)}"
        )

    rows = []
    for i, rep in enumerate(split_obj["splits"], start=1):
        rep_id = rep.get("repetition", i)
        split_cases = get_split_cases(rep, split_kind, case_df)
        vc = counts_for_split(case_df, target_col, split_cases)

        row = {
            "Dataset": dataset,
            "Task": task,
            "Split": split_kind,
            "Repetition": rep_id,
            "label_0": vc.get(0, 0),
            "label_1": vc.get(1, 0),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_like_image(df_rep: pd.DataFrame) -> pd.DataFrame:
    label_cols = ["label_0", "label_1"]

    rows = []
    for (dataset, task, split), g in df_rep.groupby(["Dataset", "Task", "Split"]):
        g2 = g.copy()
        g2[label_cols] = g2[label_cols].fillna(0)

        totals = g2[label_cols].sum(axis=1)

        row = {
            "Dataset": dataset,
            "Task": task,
            "Split": split,
            "Counts_same_all_reps": bool((g2[label_cols].nunique(axis=0) == 1).all()),
            "Total": int(totals.iloc[0]) if len(totals) else 0,
            "label_0": int(g2["label_0"].iloc[0]) if len(g2) else 0,
            "label_1": int(g2["label_1"].iloc[0]) if len(g2) else 0,
        }
        rows.append(row)

    return pd.DataFrame(rows)


def sort_task_order(df: pd.DataFrame) -> pd.DataFrame:
    dataset_order = {"LGG": 0, "LUAD": 1, "LUSC": 2}
    task_order = {"Ethnicity": 0, "Race": 1, "Sex": 2, "Age": 3}

    df = df.copy()
    df["_dataset_order"] = df["Dataset"].map(dataset_order).fillna(999)
    df["_task_order"] = df["Task"].map(task_order).fillna(999)
    df = df.sort_values(["_dataset_order", "_task_order", "Dataset", "Task"]).drop(
        columns=["_dataset_order", "_task_order"]
    )
    return df

def prepare_plot_df(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, r in df.iterrows():
        for split in ["test", "train"]:
            total = r[f"Total_{split}"]
            c0 = r[f"label_0_{split}"]
            c1 = r[f"label_1_{split}"]

            rows.append({
                "Dataset": r["Dataset"],
                "Task": r["Task"],
                "Split": split,
                "Total": total,
                "Class0": c0,
                "Class1": c1,
                "Frac0": (c0 / total) if total > 0 else 0,
                "Frac1": (c1 / total) if total > 0 else 0,
            })

    out = pd.DataFrame(rows)

    task_order = ["Sex", "Race", "Ethnicity", "Age"]
    dataset_order = ["LUSC", "LUAD", "LGG"]

    out["Task"] = pd.Categorical(out["Task"], categories=task_order, ordered=True)
    out["Dataset"] = pd.Categorical(out["Dataset"], categories=dataset_order, ordered=True)

    return out.sort_values(["Split", "Task", "Dataset"]).reset_index(drop=True)


def add_bar_labels(ax, x, bottoms, heights, counts):
    for xi, b, h, c in zip(x, bottoms, heights, counts):
        if h > 0:
            ax.text(
                xi,
                b + h / 2,
                str(int(c)),
                ha="center",
                va="center",
                fontsize=8
            )


def plot_class_distribution(pivot_df: pd.DataFrame, out_path: str):
    df_long = prepare_plot_df(pivot_df)

    tasks_present = [t for t in ["Sex", "Race", "Ethnicity", "Age"] if t in df_long["Task"].astype(str).unique()]
    ncols = len(tasks_present)

    fig, axes = plt.subplots(2, ncols, figsize=(4 * ncols, 6), sharey=True)

    if ncols == 1:
        axes = np.array(axes).reshape(2, 1)

    fig.subplots_adjust(wspace=0.06, hspace=0.22)

    split_to_row = {"test": 0, "train": 1}

    color0 = "#98A4B8"
    color1 = "#A9C6DF"

    for split in ["test", "train"]:
        for col, task in enumerate(tasks_present):
            ax = axes[split_to_row[split], col]

            sub = df_long[(df_long["Split"] == split) & (df_long["Task"] == task)].copy()
            sub = sub.sort_values("Dataset")

            x = np.arange(len(sub))
            frac0 = sub["Frac0"].values
            frac1 = sub["Frac1"].values
            cnt0 = sub["Class0"].values
            cnt1 = sub["Class1"].values

            ax.bar(x, frac0, width=0.5, color=color0, label="Class 0")
            ax.bar(x, frac1, bottom=frac0, width=0.5, color=color1, label="Class 1")

            add_bar_labels(ax, x, np.zeros_like(frac0), frac0, cnt0)
            add_bar_labels(ax, x, frac0, frac1, cnt1)

            ax.set_xticks(x)
            ax.set_xticklabels(sub["Dataset"].tolist(), fontsize=9)
            ax.set_ylim(0, 1.0)

            if split == "test":
                ax.set_title(task, fontsize=11)

            if col == 0:
                if split == "test":
                    ax.set_ylabel("Test Fraction", fontsize=10)
                else:
                    ax.set_ylabel("Train Fraction", fontsize=10)

            ax.tick_params(axis="y", labelsize=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Class",
        loc="upper right",
        bbox_to_anchor=(0.98, 0.93),
        fontsize=8,
        title_fontsize=9
    )

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Wrote: {out_path}")
    plt.close()

def main():
    ap = argparse.ArgumentParser(description="Summarize binary class counts from case-based split PKL files.")
    ap.add_argument("--input", required=True, nargs="+", help="One or more .pkl paths or globs")
    ap.add_argument("--out-prefix", default="split_counts", help="Output prefix")
    ap.add_argument("--write-per-rep", action="store_true", help="Also write per-repetition CSV")
    ap.add_argument("--debug", action="store_true", help="Print debug info")
    args = ap.parse_args()

    files: List[Path] = []
    for pat in args.input:
        if any(ch in pat for ch in ["*", "?", "["]):
            matches = [Path(p) for p in glob.glob(pat)]
        else:
            matches = [Path(pat)]
        files.extend(matches)

    files = sorted([p for p in files if p.suffix.lower() == ".pkl"])

    if not files:
        raise SystemExit("No .pkl files found. Check --input paths/globs.")

    all_rep_tables = []

    for p in files:
        dataset, task = infer_dataset_task_from_filename(p)
        obj = load_pkl(p)

        if args.debug:
            print(f"\n[DEBUG] File: {p.name}")
            print("[DEBUG] task from filename:", task)
            print("[DEBUG] TOP-LEVEL KEYS:", list(obj.keys()))
            print("[DEBUG] target_column:", obj.get("target_column", obj.get("label_col", "N/A")))
            if "case_level_table" in obj and isinstance(obj["case_level_table"], pd.DataFrame):
                print("[DEBUG] case_level_table columns:", list(obj["case_level_table"].columns))
            if "splits" in obj and len(obj["splits"]) > 0:
                print("[DEBUG] FIRST SPLIT KEYS:", list(obj["splits"][0].keys()))

        try:
            df_train = per_repetition_counts(obj, dataset, task, "train")
            df_test = per_repetition_counts(obj, dataset, task, "test")
        except ValueError as e:
            print(f"[SKIPPED] {p.name}: {e}")
            continue

        all_rep_tables.append(df_train)
        all_rep_tables.append(df_test)

    if not all_rep_tables:
        raise SystemExit("No valid binary split tables were created.")

    df_rep_all = pd.concat(all_rep_tables, ignore_index=True)

    if args.write_per_rep:
        out_rep = f"{args.out_prefix}_per_repetition.csv"
        df_rep_all = sort_task_order(df_rep_all)
        df_rep_all.sort_values(["Dataset", "Task", "Split", "Repetition"]).to_csv(out_rep, index=False)
        print(f"Wrote: {out_rep}")

    summary = summarize_like_image(df_rep_all)

    pivot = summary.pivot(
        index=["Dataset", "Task"],
        columns="Split",
        values=["Counts_same_all_reps", "Total", "label_0", "label_1"]
    )

    pivot.columns = [f"{a}_{b}" for a, b in pivot.columns]
    pivot = pivot.reset_index()

    desired_order = [
        "Dataset",
        "Task",
        "Counts_same_all_reps_test",
        "Counts_same_all_reps_train",
        "Total_test",
        "Total_train",
        "label_0_test",
        "label_0_train",
        "label_1_test",
        "label_1_train",
    ]

    existing_cols = [c for c in desired_order if c in pivot.columns]
    remaining_cols = [c for c in pivot.columns if c not in existing_cols]
    pivot = pivot[existing_cols + remaining_cols]

    pivot = sort_task_order(pivot)

    out_clean = f"{args.out_prefix}_combined_train_test.csv"
    pivot.to_csv(out_clean, index=False)
    print(f"Wrote: {out_clean}")
    
    out_plot = f"{args.out_prefix}_class_distribution.png"
    plot_class_distribution(pivot, out_plot)

    print("\n=== Combined train/test counts ===")
    with pd.option_context("display.max_columns", 50, "display.width", 220):
        print(pivot.to_string(index=False))


if __name__ == "__main__":
    main()