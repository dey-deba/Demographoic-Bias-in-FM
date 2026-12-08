#!/usr/bin/env bash
# Check that every input file named in config.sh exists. Run on the cluster from the repo root:
#   bash check_paths.sh
source config.sh
missing=0
check() { if [ -e "$1" ]; then echo "  ok       $1"; else echo "  MISSING  $1"; missing=$((missing+1)); fi; }
expand() {  # template, model-dir mapping, models
  local tpl=$1 map=$2; shift 2
  for C in $COHORTS; do for M in "$@"; do
    local D=$M; for kv in $map; do [ "${kv%%=*}" = "$M" ] && D=${kv#*=}; done
    local p=${tpl//\{MODEL\}/$D}; check "${p//\{COHORT\}/$C}"
  done; done
}
echo "Exp 1, L0 embeddings";            expand "$L0_MANIFEST"    "$L0_MODEL_DIR"    $MODELS
echo "Exp 1, L1 embeddings";            expand "$L1_MANIFEST"    "$L1_MODEL_DIR"    $MODELS
echo "Exp 2, stain-normalised L1";      expand "$STAIN_MANIFEST" "$STAIN_MODEL_DIR" $MODELS
echo "Exp 3, Virchow v1 L1";            expand "$VIRCHOW1_MANIFEST" "" Virchow
echo "Exp 3, PRISM (made by exp3 if missing)"; expand "$PRISM_MANIFEST" "" PRISM
echo "Split files"
for L in L0 L1; do for C in $COHORTS; do for T in sex race ethnicity age; do check "splits/$L/${C}_$T.pkl"; done; done; done
check splits/iptw/LUAD_LUSC_disease_ORIGINAL.pkl
echo; echo "$missing missing"
