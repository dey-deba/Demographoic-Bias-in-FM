"""Experiment 5, step 1: stabilised IPTW weights for LUAD vs LUSC (thesis 2.7 / 3.7).

Port of the original propensity/WeightDisease.py, logic unchanged:
  * one row per case; covariates gender_bin, race_bin, ethnicity_bin, age_bin (one-hot encoded)
  * leave-one-out LogisticRegression(max_iter=5000) -> P(LUAD | demographics)
  * propensity clipped to [0.05, 0.95]
  * stabilised weight  P(LUAD)/e  for LUAD,  P(LUSC)/(1-e)  for LUSC   (disease_bin: LUAD 1, LUSC 0)
  * case weights merged back onto every slide
Also writes the overlap plot, weight histogram and a summary with effective sample sizes.

    python experiments/exp5_iptw/compute_iptw_weights.py --model UNI \
        --combined results/exp4_wsc/combined_manifest_UNI.csv --out-dir results/exp5_iptw
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import LeaveOneOut  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402

CASE, DISEASE = "case_code", "disease_bin"
COVARIATES = ["gender_bin", "race_bin", "ethnicity_bin", "age_bin"]
CLIP = 0.05


def ess(w):
    w = np.asarray(w, float)
    return w.sum() ** 2 / (w ** 2).sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--combined", required=True, help="combined_manifest_<MODEL>.csv from exp4 prepare_wsc_data.py")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir) / args.model
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(args.combined, low_memory=False)
    m[CASE] = m[CASE].astype(str).str.strip()
    m[DISEASE] = m[DISEASE].astype(int)

    agg = {c: "first" for c in [DISEASE] + COVARIATES + (["dataset"] if "dataset" in m else [])}
    cases = m.groupby(CASE, as_index=False).agg(agg)
    cases.to_csv(out / f"{args.model}_case_level_table.csv", index=False)

    ps = cases.dropna(subset=[DISEASE] + COVARIATES).copy()
    for c in [DISEASE] + COVARIATES:
        ps[c] = ps[c].astype(int)
    X, y = ps[COVARIATES], ps[DISEASE].to_numpy()

    model = Pipeline([("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), COVARIATES)])),
                      ("clf", LogisticRegression(max_iter=5000))])
    e = np.zeros(len(ps))
    for tr, te in LeaveOneOut().split(X):
        if len(np.unique(y[tr])) < 2:
            e[te] = y[tr].mean()
        else:
            e[te] = model.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    ps["propensity_score"] = e
    auc = roc_auc_score(y, e)

    p = np.clip(e, CLIP, 1 - CLIP)
    p_luad = y.mean()
    w = np.where(y == 1, p_luad / p, (1 - p_luad) / (1 - p))
    ps["propensity_score_clipped"], ps["stabilized_weight"] = p, w
    ps.to_csv(out / f"{args.model}_disease_propensity_scores_weights_case_level.csv", index=False)

    weighted = m.merge(ps[[CASE, "propensity_score", "propensity_score_clipped", "stabilized_weight"]], on=CASE, how="left")
    wpath = out / f"{args.model}_combined_manifest_with_disease_iptw.csv"
    weighted.to_csv(wpath, index=False)

    for col, fname, xlabel, kw in (("propensity_score", "disease_propensity_overlap.png",
                                    "Estimated propensity score: P(LUAD | demographics)", {"density": True}),
                                   ("stabilized_weight", "disease_iptw_weight_histogram.png",
                                    "Stabilized IPTW weight", {})):
        plt.figure(figsize=(7, 5))
        for v, lab in ((0, "LUSC"), (1, "LUAD")):
            plt.hist(ps.loc[ps[DISEASE] == v, col], bins=25, alpha=0.6, label=lab, **kw)
        plt.xlabel(xlabel)
        plt.ylabel("Density" if kw else "Case count")
        plt.title(f"{args.model}: " + (f"propensity overlap, LOO AUROC = {auc:.3f}" if kw else "IPTW weights"))
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / f"{args.model}_{fname}", dpi=200, bbox_inches="tight")
        plt.close()

    lines = [f"DISEASE IPTW SUMMARY - {args.model}", "Disease coding: LUSC = 0, LUAD = 1",
             f"Slides: {len(m)} | cases: {len(cases)} | cases used: {len(ps)}", f"Covariates: {COVARIATES}",
             f"LOO propensity AUROC: {auc:.3f} | P(LUAD) = {p_luad:.3f}",
             f"Weights: {pd.Series(w).describe().round(3).to_dict()}",
             f"ESS LUAD {ess(w[y == 1]):.1f}/{(y == 1).sum()} | LUSC {ess(w[y == 0]):.1f}/{(y == 0).sum()} | "
             f"total {ess(w):.1f}/{len(y)}"]
    (out / f"{args.model}_disease_iptw_summary.txt").write_text("\n".join(lines))
    print("\n".join(lines) + f"\n-> {wpath}")


if __name__ == "__main__":
    main()
