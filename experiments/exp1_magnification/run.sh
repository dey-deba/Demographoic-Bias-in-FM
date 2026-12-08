#!/usr/bin/env bash
# Experiment 1 (thesis 4.1): demographic prediction at L0 (20x/40x) and L1 (5x/10x).
# All 5 encoders x 3 cohorts x 4 tasks x {mean, adaptmax} x {LR, HistGB}, 25 splits each.
# Outputs: results, Tables 4.1-4.4, Figure 4.2, Holm tests and Figure 4.1.
# Run from the repo root:  bash experiments/exp1_magnification/run.sh
set -euo pipefail
source config.sh
OUT="$RESULTS/exp1"

for TASK in gender_bin race_bin ethnicity_bin age_bin; do
  python run_probe.py --task "$TASK" --tag L0 \
    --cohorts $COHORTS --models $MODELS --model-dir $L0_MODEL_DIR \
    --manifest-template "$L0_MANIFEST" --splits-template "splits/L0/{COHORT}_{TASK}.pkl" \
    --pooling mean adaptmax --classifiers lr histgboost --out-dir "$OUT/L0"

  python run_probe.py --task "$TASK" --tag L1 \
    --cohorts $COHORTS --models $MODELS --model-dir $L1_MODEL_DIR \
    --manifest-template "$L1_MANIFEST" --splits-template "splits/L1/{COHORT}_{TASK}.pkl" \
    --pooling mean adaptmax --classifiers lr histgboost --out-dir "$OUT/L1"
done

python experiments/exp1_magnification/summary_tables.py --results "$OUT"/L0/*.csv "$OUT"/L1/*.csv --out-dir "$OUT"

# Holm tests per level (LR + mean; pairs involving ResNet or MMM; one Holm family per level)
for L in L0 L1; do
  python experiments/exp1_magnification/pairwise_stats.py --out-dir "$OUT/$L/stats" \
    --results Sex="$OUT/$L/results_sex_*.csv" Race="$OUT/$L/results_race_*.csv" \
              Ethnicity="$OUT/$L/results_ethnicity_*.csv" Age="$OUT/$L/results_age_*.csv"
done

# Figure 4.1 (globbing off: the * patterns are resolved by the plot script, newest file wins)
set -f
r() { echo "Sex=$OUT/$1/results_sex_*.csv Race=$OUT/$1/results_race_*.csv Ethnicity=$OUT/$1/results_ethnicity_*.csv Age=$OUT/$1/results_age_*.csv"; }
python plots/auroc_panels.py --classifier lr --pooling mean --out "$OUT/fig_4_1.pdf" \
  --col "L0: Magnification 20x and 40x" "$OUT/L0/stats/pairwise_ALL_corrected_Holm_FDR.csv" $(r L0) \
  --col "L1: Magnification 5x and 10x"  "$OUT/L1/stats/pairwise_ALL_corrected_Holm_FDR.csv" $(r L1)
