"""Patient-level (case-level) repeated train/test splits (thesis Section 3.2).

Split file format (pickle), same as the original repo:
    {
      "dataset", "task", "target_column", "stratified", "num_repetitions",
      "train_ratio", "base_seed", "total_cases", ...,
      "splits": [ {"repetition": 1, "seed": 1, "train_cases": [...], "test_cases": [...]}, ... ]
    }
The WSC split files use the key "rep" instead of "repetition"; split_rep() handles both.
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Label column -> short name used in split file names
TASK_TOKENS = {
    "gender_bin": "sex",
    "race_bin": "race",
    "ethnicity_bin": "ethnicity",
    "age_bin": "age",
    "disease_bin": "disease",
}

NA_STRINGS = {"", " ", "na", "n/a", "nan", "none", "null", "unknown",
              "not reported", "not specified", "--", "'--"}


def load_splits(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def split_rep(split: dict, fallback: int) -> int:
    return split.get("repetition", split.get("rep", fallback))


def case_masks(case_all: np.ndarray, split: dict):
    train = set(str(x).strip() for x in split["train_cases"])
    test = set(str(x).strip() for x in split["test_cases"])
    overlap = train & test
    if overlap:
        raise ValueError(f"Case leakage: {len(overlap)} cases in both train and test")
    return np.isin(case_all, list(train)), np.isin(case_all, list(test))


def _clean_label(x):
    if pd.isna(x) or str(x).strip().lower() in NA_STRINGS:
        return np.nan
    try:
        return int(float(x))
    except Exception:
        return np.nan


def case_level_table(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """One row per case with its label (first non-null value if slides disagree)."""
    work = df[["case_code", target_col]].copy()
    work["case_code"] = work["case_code"].astype(str).str.strip()
    work = work[work["case_code"] != ""]
    work[target_col] = work[target_col].map(_clean_label)
    work = work.dropna(subset=[target_col])

    n_bad = (work.groupby("case_code")[target_col].nunique() > 1).sum()
    if n_bad:
        print(f"WARNING: {n_bad} case(s) have inconsistent '{target_col}' across slides; using first value.")

    return (work.groupby("case_code", sort=False)[target_col]
            .first().reset_index())


def make_case_splits(df: pd.DataFrame, target_col: str, dataset: str,
                     n_reps: int = 25, train_ratio: float = 0.9, base_seed: int = 0,
                     stratify: bool = True) -> dict:
    """Repeated stratified case-level splits. Rep r uses random_state = base_seed + r
    (r = 1..n_reps), exactly as split/generatesplitsl0.py did."""
    case_df = case_level_table(df, target_col)
    case_ids = case_df["case_code"].to_numpy()
    y = case_df[target_col].to_numpy()

    if stratify:
        _, counts = np.unique(y, return_counts=True)
        if counts.min() < 2:
            raise ValueError(f"Too few samples in a class to stratify {dataset}/{target_col}: {counts}")

    out = {
        "dataset": dataset,
        "task": TASK_TOKENS.get(target_col, target_col),
        "target_column": target_col,
        "stratified": stratify,
        "num_repetitions": n_reps,
        "train_ratio": train_ratio,
        "base_seed": base_seed,
        "total_rows_original": int(len(df)),
        "total_cases": int(len(case_df)),
        "case_level_table": case_df.copy(),
        "splits": [],
    }
    for rep in range(1, n_reps + 1):
        seed = base_seed + rep
        tr, te = train_test_split(case_ids, test_size=1 - train_ratio, random_state=seed,
                                  stratify=y if stratify else None, shuffle=True)
        out["splits"].append({
            "repetition": rep,
            "seed": seed,
            "train_cases": sorted(tr.tolist()),
            "test_cases": sorted(te.tolist()),
        })
    return out
