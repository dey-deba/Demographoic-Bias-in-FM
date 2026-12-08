#!/usr/bin/env bash
# Experiment 5 (thesis 4.5): LUAD vs LUSC with and without stabilised IPTW weights.
# Needs the combined manifests from Experiment 4 (run exp4 first).
# Run from the repo root:  bash experiments/exp5_iptw/run.sh
#
# Splits: by default the ORIGINAL split file found in the old repo (splits/iptw/, see
# splits/README.md for why it may not fit this cohort). Set IPTW_SPLITS=new to make fresh
# disease-stratified splits on the 523-case cohort instead.
set -euo pipefail
source config.sh
IPTW_SPLITS=${IPTW_SPLITS:-splits/iptw/LUAD_LUSC_disease_ORIGINAL.pkl}

# 1) weights per model (all models share the same cases, so the weights are identical)
for M in $MODELS; do
  python experiments/exp5_iptw/compute_iptw_weights.py --model "$M" \
    --combined "$WSC_DIR/combined_manifest_$M.csv" --out-dir "$IPTW_DIR"
done

# 2) optional fresh splits
if [ "$IPTW_SPLITS" = "new" ]; then
  python splits/make_splits.py --manifest "$IPTW_DIR/MMM/MMM_combined_manifest_with_disease_iptw.csv" \
    --cohort LUAD_LUSC --tasks disease_bin --out-dir "$IPTW_DIR/splits"
  IPTW_SPLITS="$IPTW_DIR/splits/LUAD_LUSC_disease.pkl"
fi

# 3) weighted vs unweighted + Nadeau-Bengio / Holm (Table 4.6)
python experiments/exp5_iptw/run_iptw.py --splits "$IPTW_SPLITS" --out-dir "$IPTW_DIR" \
  $(for M in $MODELS; do echo --manifest "$M=$IPTW_DIR/$M/${M}_combined_manifest_with_disease_iptw.csv"; done)
