#!/usr/bin/env bash
# Experiment 4 (thesis 4.4): weight-space correlation between the LUAD-vs-LUSC classifier
# and each demographic classifier, combined lung cohort, level 1, mean pooling.
# Run from the repo root:  bash experiments/exp4_weight_space_correlation/run.sh
set -euo pipefail
source config.sh

python experiments/exp4_weight_space_correlation/prepare_wsc_data.py \
  --manifest-template "$L1_MANIFEST" --model-dir $L1_MODEL_DIR --out-dir "$WSC_DIR"

python experiments/exp4_weight_space_correlation/run_wsc.py --in-dir "$WSC_DIR"

# Figures 4.5 and 4.6
python plots/wsc_figures.py --detailed "$WSC_DIR/wsc_results_detailed_*.csv" --out-dir "$WSC_DIR"
