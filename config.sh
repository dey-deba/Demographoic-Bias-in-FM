# Paths used by the experiment run.sh scripts.
# Defaults point to where the thesis data lives on the Fraunhofer MEVIS cluster.
# For a fresh run with the new pipeline, point these at your own output folders.
#
# Templates: {MODEL} is replaced via the *_MODEL_DIR mapping, {COHORT} by LGG/LUAD/LUSC.

DEBA=${DEBA:-/deep_learning/output/Deba}
RESULTS=${RESULTS:-results}

COHORTS="LGG LUAD LUSC"
MODELS="MMM ResNet UNI Virchow HOptimus"

# --- Exp 1, level 0 (20x/40x) -------------------------------------------------
L0_MANIFEST="$DEBA/L0WSIEmb/embeddings_{MODEL}/{COHORT}/wsi_embedding_manifest_REBUILT.csv"
L0_MODEL_DIR="MMM=MMM UNI=UNI ResNet=RESNET18 Virchow=VIRCHOW HOptimus=HOPTIMUS"

# --- Exp 1, level 1 (5x/10x) --------------------------------------------------
L1_MANIFEST="$DEBA/Demographic_bias_model/metaDataManifestL1/wsi_embedding_manifest_{COHORT}_{MODEL}_metaData.csv"
L1_MODEL_DIR="MMM=MMM UNI=UNI ResNet=RESNET Virchow=VIRCHOW HOptimus=HOPT"

# --- Exp 2, stain-normalised level 1 ------------------------------------------
STAIN_MANIFEST="$DEBA/StainNormPatches/L1/embeddings_{MODEL}/{COHORT}/wsi_embedding_manifest.csv"
STAIN_MODEL_DIR="MMM=MMM UNI=UNI ResNet=RESNET Virchow=VIRCHOW HOptimus=HOPTIMUS"

# --- Exp 3, Virchow v1 tiles and PRISM slide embeddings (level 1) -------------
VIRCHOW1_MANIFEST="$DEBA/L1WSIEmb/embeddings_VIRCHOW_v1/{COHORT}/wsi_embedding_manifest.csv"
PRISM_DIR="$DEBA/L1WSIEmb/Experiments_PRISM_VV1"
PRISM_MANIFEST="$PRISM_DIR/{COHORT}/wsi_embedding_manifest.csv"

# --- Exp 4 and 5, combined LUAD + LUSC (built from the level-1 manifests) -----
WSC_DIR="$RESULTS/exp4_wsc"
IPTW_DIR="$RESULTS/exp5_iptw"
