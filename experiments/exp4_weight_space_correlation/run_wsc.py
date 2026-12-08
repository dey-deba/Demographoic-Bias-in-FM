"""Experiment 4, step 2: weight-space correlation (thesis 4.4, after Wong et al.).

From L0/run_wsc_analysis_CORRECTED.py (the 25-split version), logic unchanged.
Per model and split:
  mean-pool slides -> PCA fitted on train (99% variance, at least 50 components)
  -> StandardScaler -> LogisticRegression(max_iter=5000) for disease and for each
  demographic -> cosine similarity between the disease weight vector and each
  demographic weight vector.

Note: all 25 splits are evaluated. Splits where the test set lacks a class give a
NaN AUROC for that task but still give a cosine (the classifier is fit on train).
The thesis says only the 13 valid ethnicity splits were kept; use
--only-valid-splits to drop the others for all tasks.

    python experiments/exp4_weight_space_correlation/run_wsc.py --in-dir results/exp4_wsc
"""
import argparse
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from common.dataset import load_manifest, pooled_matrix  # noqa: E402
from common.probe import SEED, safe_auc, seed_everything  # noqa: E402
from common.splits import case_masks  # noqa: E402

MODELS = ["MMM", "UNI", "ResNet", "Virchow", "HOptimus"]
TASKS = ["gender_bin", "race_bin", "ethnicity_bin", "age_bin"]
PCA_VARIANCE, PCA_MIN = 0.99, 50


def fit_pca(X):
    pca = PCA(n_components=PCA_VARIANCE).fit(X)
    n = min(max(pca.n_components_, PCA_MIN), min(X.shape))
    if n != pca.n_components_:
        pca = PCA(n_components=n).fit(X)
    return pca


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float("nan") if na < 1e-10 or nb < 1e-10 else float(a @ b / (na * nb))


def lr():
    return LogisticRegression(max_iter=5000, random_state=SEED, fit_intercept=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="output folder of prepare_wsc_data.py")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--only-valid-splits", action="store_true")
    args = ap.parse_args()
    out_dir = args.out_dir or args.in_dir
    seed_everything()

    rows = []
    for model in args.models:
        mp = os.path.join(args.in_dir, f"combined_manifest_{model}.csv")
        with open(os.path.join(args.in_dir, f"splits_{model}.pkl"), "rb") as f:
            splits = pickle.load(f)["splits"]
        df = load_manifest(mp, label_col="disease_bin")
        print(f"\n=== {model}: {len(df)} slides, {df['case_code'].nunique()} cases")
        X_all = pooled_matrix(df, "mean")
        case_all = df["case_code"].to_numpy()
        Y = {c: df[c].astype(float).to_numpy() for c in ["disease_bin"] + TASKS if c in df}

        for s in splits:
            if args.only_valid_splits and not s.get("distribution_ok", True):
                continue
            tr, te = case_masks(case_all, s)
            if tr.sum() == 0 or te.sum() == 0 or len(np.unique(Y["disease_bin"][tr])) < 2:
                continue
            pca = fit_pca(X_all[tr])
            sc = StandardScaler()
            Xtr, Xte = sc.fit_transform(pca.transform(X_all[tr])), sc.transform(pca.transform(X_all[te]))

            clf_d = lr().fit(Xtr, Y["disease_bin"][tr].astype(int))
            w_d = clf_d.coef_[0]
            res = {"model": model, "rep": s["rep"], "seed": s.get("seed"),
                   "auc_disease": safe_auc(Y["disease_bin"][te], clf_d.predict_proba(Xte)[:, 1]),
                   "n_train_slides": int(tr.sum()), "n_test_slides": int(te.sum()),
                   "pca_components": pca.n_components_, "pca_variance": float(pca.explained_variance_ratio_.sum()),
                   "split_distribution_ok": s.get("distribution_ok")}
            for t in TASKS:
                ytr, yte = Y[t][tr], Y[t][te]
                vtr, vte = ~np.isnan(ytr), ~np.isnan(yte)
                if vtr.sum() < 2 or len(np.unique(ytr[vtr])) < 2:
                    res[f"auc_{t}"] = res[f"cosine_{t}"] = float("nan")
                    continue
                clf = lr().fit(Xtr[vtr], ytr[vtr].astype(int))
                res[f"auc_{t}"] = safe_auc(yte[vte], clf.predict_proba(Xte[vte])[:, 1]) if vte.sum() else float("nan")
                res[f"cosine_{t}"] = cosine(w_d, clf.coef_[0])
            rows.append(res)
            print(f"  rep {s['rep']:2d}: disease AUC {res['auc_disease']:.3f} | "
                  + " ".join(f"{t.split('_')[0]} cos {res[f'cosine_{t}']:+.2f}" for t in TASKS))

    df_res = pd.DataFrame(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df_res.to_csv(os.path.join(out_dir, f"wsc_results_detailed_{stamp}.csv"), index=False)
    metrics = [c for c in df_res.columns if c.startswith(("auc_", "cosine_"))]
    summ = df_res.groupby("model")[metrics].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(os.path.join(out_dir, f"wsc_results_summary_{stamp}.csv"))
    print("\n", summ[[c for c in summ.columns if c.startswith("cosine") and c.endswith("mean")]].round(2))


if __name__ == "__main__":
    main()
