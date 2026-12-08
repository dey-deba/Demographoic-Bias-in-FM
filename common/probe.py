"""Linear / non-linear probes on frozen slide embeddings (thesis Section 3.6).

This is the logic that L0/trainBinary.py (L0), L0/TRAIN_PRE.py (L1),
L0/trainfinalnew.py (stain-normalised) and L0/PRISM_TRAIN.py (PRISM) all
implemented separately. They were behaviourally identical:

  * one row per slide; all slides of a case go to the same side of the split
  * pool each slide once, then for each of the 25 splits fit a fresh classifier
  * LogisticRegression(max_iter=5000) after StandardScaler, or
    HistGradientBoostingClassifier with defaults, both random_state=0
  * AUROC on the test slides; NaN if the test set has only one class
"""
import random

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common.splits import case_masks, split_rep

SEED = 0


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_auc(y_true, y_score) -> float:
    y_true = np.asarray(y_true)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def make_classifier(kind: str):
    if kind == "lr":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=5000, random_state=SEED)),
        ])
    if kind == "histgboost":
        return HistGradientBoostingClassifier(random_state=SEED)
    raise ValueError(f"Unknown classifier '{kind}'. Choose from: lr, histgboost")


def fit(clf, kind: str, X, y, sample_weight=None):
    if sample_weight is None:
        clf.fit(X, y)
    elif kind == "lr":
        clf.fit(X, y, lr__sample_weight=sample_weight)
    else:
        clf.fit(X, y, sample_weight=sample_weight)
    return clf


def evaluate_over_splits(X_all, y_all, case_all, splits, classifier: str,
                         weights=None, verbose: bool = True) -> np.ndarray:
    """Fit/evaluate one classifier per split. Returns array of test AUROCs (len = n splits)."""
    aucs = []
    for i, s in enumerate(splits, start=1):
        rep = split_rep(s, i)
        tr, te = case_masks(case_all, s)
        if tr.sum() == 0 or te.sum() == 0:
            print(f"[WARNING] rep {rep}: empty split -> NaN")
            aucs.append(float("nan"))
            continue
        if len(np.unique(y_all[tr])) < 2:
            print(f"[WARNING] rep {rep}: one class in train -> NaN")
            aucs.append(float("nan"))
            continue

        clf = fit(make_classifier(classifier), classifier, X_all[tr], y_all[tr],
                  None if weights is None else weights[tr])
        auc = safe_auc(y_all[te], clf.predict_proba(X_all[te])[:, 1])
        if np.isnan(auc) and verbose:
            v, c = np.unique(y_all[te], return_counts=True)
            print(f"[NaN AUC] rep {rep}: test label dist = {dict(zip(v.tolist(), c.tolist()))}")
        if verbose and (rep == 1 or rep % 5 == 0):
            print(f"  rep {rep:2d}: train={tr.sum()} test={te.sum()} auc={auc:.4f}")
        aucs.append(auc)
    return np.array(aucs, dtype=float)
