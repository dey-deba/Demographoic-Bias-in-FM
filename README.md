# Demographic Bias in Histopathology Foundation Models

Code for the master thesis *Demographic Bias in Histopathology Foundation Models*
(Debapriya Dey, Universität Rostock / Fraunhofer MEVIS, 2026).

Frozen encoders (UNI, Virchow/Virchow2, H-Optimus-0, MMM, ImageNet ResNet-18) embed patches from
TCGA LGG, LUAD and LUSC slides. Simple probes on the slide embeddings test whether sex, race,
ethnicity and age can be predicted, and whether that signal lines up with LUAD vs LUSC classification.

## Layout

```
config.sh                       all data paths in one place
run_probe.py                    the probe used by Experiments 1-3 (pool -> LR / HistGB -> AUROC over 25 splits)
common/                         shared code: pooling, manifest loading, splits, probe, statistics
preprocessing/
  01_select_slides.py           copy LUAD / LUSC slides listed in the clinical table
  02_extract_patches.py         448x448 tissue patches at level 0 or 1
  02b_stain_normalize.py        Macenko normalisation (Experiment 2)
  03_build_patch_manifest.py    one row per patch + demographics + binary labels
embeddings/
  extract_embeddings.py         one script for every encoder:  --model uni|hoptimus0|virchow2|virchow|mmm|resnet18
  models.py                     how each encoder is loaded and called
  rebuild_manifest.py           rebuild a manifest from existing .pt files after a crash
plots/
  auroc_panels.py               Figures 4.1, 4.3, 4.4 (port of visualization/exp1vis.py)
  split_class_distribution.py   Figure 3.2 (original visualization/correction.py)
  wsc_figures.py                Figures 4.5, 4.6
splits/
  L0/ L1/ iptw/                 the split files used in the thesis (see splits/README.md)
  make_splits.py                regenerate / create splits
experiments/
  exp1_magnification/           thesis 4.1   L0 vs L1, all models, tables 4.1-4.4, Holm tests (holmfdr.py)
  exp2_stain_normalization/     thesis 4.2   stain-normalised L1 vs normal L1
  exp3_aggregation_prism/       thesis 4.3   Virchow v1: mean vs adaptive max vs PRISM
  exp4_weight_space_correlation thesis 4.4   cosine between disease and demographic LR weights
  exp5_iptw/                    thesis 4.5   LUAD vs LUSC with and without IPTW
```

Each experiment folder has a `run.sh`. Run everything from the repo root.

## Full pipeline

```bash
pip install -r requirements.txt
export HF_TOKEN=...              # UNI, Virchow, H-Optimus, PRISM are gated on Hugging Face

# 1. Slides: same rule for every cohort = all diagnostic (DX) slides of every patient in the clinical table
python preprocessing/01_select_slides.py --table <data>/metaData/tcga_lgg_metaData.csv  --src <tcga_lgg>  --dst <data>/slides/LGG --link
python preprocessing/01_select_slides.py --table <data>/metaData/tcga_luad_metaData.csv --src <lung_tcga> --dst <data>/slides/LUAD
python preprocessing/01_select_slides.py --table <data>/metaData/tcga_lusc_metaData.csv --src <lung_tcga> --dst <data>/slides/LUSC

# 2. Patches, per cohort and level (level 1 is tiled correctly; --legacy-coords reproduces the old buggy tiling)
python preprocessing/02_extract_patches.py --slides <data>/tcga_luad --out <data>/patches/L0/LUAD --level 0

# 2b. Experiment 2 only: Macenko stain normalisation of the L1 patches (then repeat steps 3 and 4 on them)
python preprocessing/02b_stain_normalize.py --in <data>/patches/L1/LUAD --out <data>/patches_stainnorm/L1/LUAD \
    --target <data>/target.png

# 3. Patch manifest with labels (age thresholds from thesis 3.3: LGG 40, LUAD 67, LUSC 68)
python preprocessing/03_build_patch_manifest.py --patch-root <data>/patches/L0/LUAD \
    --clinical <data>/metaData/tcga_luad_metaData.csv --age-median 67 --out <data>/manifests/L0/ManifestLUAD.csv

# 4. Embeddings, one call per encoder
python -m embeddings.extract_embeddings --model uni \
    --manifest LGG=<data>/manifests/L0/ManifestLGG.csv --manifest LUAD=... --manifest LUSC=... \
    --out-dir <data>/L0/embeddings_UNI

# 5. Experiments (edit config.sh first; run 1 before 2, and 4 before 5)
bash experiments/exp1_magnification/run.sh
bash experiments/exp2_stain_normalization/run.sh
bash experiments/exp3_aggregation_prism/run.sh
bash experiments/exp4_weight_space_correlation/run.sh
bash experiments/exp5_iptw/run.sh
```

The embedding manifests carry the labels from the patch manifest, so no separate
"add metadata" step is needed.
