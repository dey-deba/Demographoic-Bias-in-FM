#!/usr/bin/env bash
# Experiment 3 (thesis 4.3): aggregation strategies for Virchow (v1) at L1:
# mean pooling vs adaptive max pooling vs PRISM, Logistic Regression, 25 splits.
#
# Prerequisites: Virchow v1 L1 embeddings (embeddings/extract_embeddings.py --model virchow)
# Run from the repo root:  bash experiments/exp3_aggregation_prism/run.sh
set -euo pipefail
source config.sh
OUT="$RESULTS/exp3"

# 1) PRISM slide embeddings (skip if $PRISM_DIR already exists)
if [ ! -d "$PRISM_DIR" ]; then
  python experiments/exp3_aggregation_prism/prism_encode.py --out-dir "$PRISM_DIR" \
    $(for C in $COHORTS; do echo --manifest "$C=${VIRCHOW1_MANIFEST//\{COHORT\}/$C}"; done)
fi

for TASK in gender_bin race_bin ethnicity_bin age_bin; do
  # 2) Virchow v1 tile embeddings with mean / adaptive max pooling
  python run_probe.py --task "$TASK" --tag virchow1 --cohorts $COHORTS --models Virchow \
    --manifest-template "$VIRCHOW1_MANIFEST" --splits-template "splits/L1/{COHORT}_{TASK}.pkl" \
    --pooling mean adaptmax --classifiers lr --out-dir "$OUT/virchow1"

  # 3) PRISM slide embeddings (already slide-level, no pooling)
  python run_probe.py --task "$TASK" --tag prism --cohorts $COHORTS --models PRISM \
    --manifest-template "$PRISM_MANIFEST" --splits-template "splits/L1/{COHORT}_{TASK}.pkl" \
    --pooling none --embed-key slide_embedding --classifiers lr --out-dir "$OUT/prism"
done

# Figure 4.4 (one colour per aggregation)
both() { echo "$OUT/virchow1/results_$1_*.csv,$OUT/prism/results_$1_*.csv"; }
python plots/auroc_panels.py --classifier lr --pooling any --hue pooling \
  --title "Virchow: Mean vs Adaptive Max vs PRISM" --out "$OUT/fig_4_4.pdf" --col "Virchow (L1)" none \
  Sex="$(both sex)" Race="$(both race)" Ethnicity="$(both ethnicity)" Age="$(both age)"
