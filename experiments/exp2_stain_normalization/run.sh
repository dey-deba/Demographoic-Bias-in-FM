#!/usr/bin/env bash
# Experiment 2 (thesis 4.2): demographic prediction on Macenko stain-normalised L1 patches,
# compared with the normal L1 run from Experiment 1 on the same splits.
#
# Prerequisites (once):
#   preprocessing/02b_stain_normalize.py on each L1 patch folder
#   preprocessing/03_build_patch_manifest.py on the normalised folders
#   embeddings/extract_embeddings.py for each model on those manifests
# Run from the repo root (after Experiment 1):  bash experiments/exp2_stain_normalization/run.sh
set -euo pipefail
source config.sh
OUT="$RESULTS/exp2"

for TASK in gender_bin race_bin ethnicity_bin age_bin; do
  python run_probe.py --task "$TASK" --tag stainnorm \
    --cohorts $COHORTS --models $MODELS --model-dir $STAIN_MODEL_DIR \
    --manifest-template "$STAIN_MANIFEST" --splits-template "splits/L1/{COHORT}_{TASK}.pkl" \
    --pooling mean adaptmax --classifiers lr histgboost --out-dir "$OUT"
done

# One-sided paired test: normal L1 > stain-normalised L1 (LR + mean), Holm + FDR over all tests
python experiments/exp2_stain_normalization/compare.py \
  --normal "$RESULTS"/exp1/L1/results_*.csv --stainnorm "$OUT"/results_*.csv \
  --out "$OUT/stain_normalization_one_sided_paired_test.csv"

# Figure 4.3
python plots/auroc_panels.py --classifier lr --pooling mean --out "$OUT/fig_4_3.pdf" \
  --col "Stain-normalised L1" none Sex="$OUT/results_sex_*.csv" Race="$OUT/results_race_*.csv" \
        Ethnicity="$OUT/results_ethnicity_*.csv" Age="$OUT/results_age_*.csv"
