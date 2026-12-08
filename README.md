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

# 1. Slides (LGG is used directly from the MMM data folder)
python preprocessing/01_select_slides.py --table tcga_luad_all_clean.csv --match slide_id     --src <lung_tcga> --dst <data>/tcga_luad
python preprocessing/01_select_slides.py --table tcga_lusc_all_clean.csv --match submitter_id --src <lung_tcga> --dst <data>/tcga_lusc

# 2. Patches, per cohort and level (see the level-1 note below)
python preprocessing/02_extract_patches.py --slides <data>/tcga_luad --out <data>/patches/L0/LUAD --level 0

# 3. Patch manifest with labels (age thresholds from thesis 3.3: LGG 40, LUAD 67, LUSC 68)
python preprocessing/03_build_patch_manifest.py --patch-root <data>/patches/L0/LUAD \
    --clinical <data>/metaData/tcga_luad_metaData.csv --age-median 67 --out <data>/manifests/L0/ManifestLUAD.csv

# 4. Embeddings, one call per encoder
python -m embeddings.extract_embeddings --model uni \
    --manifest LGG=<data>/manifests/L0/ManifestLGG.csv --manifest LUAD=... --manifest LUSC=... \
    --out-dir <data>/L0/embeddings_UNI

# 5. Experiments (edit config.sh first)
bash experiments/exp1_magnification/run.sh
bash experiments/exp2_stain_normalization/run.sh
bash experiments/exp3_aggregation_prism/run.sh
bash experiments/exp4_weight_space_correlation/run.sh
bash experiments/exp5_iptw/run.sh
```

The embedding manifests carry the labels from the patch manifest, so no separate
"add metadata" step is needed.

## Re-running the thesis numbers from the existing embeddings

`config.sh` already points at the embedding manifests on the MEVIS cluster
(`/deep_learning/output/Deba/...`). With those files and the split files in `splits/`,
steps 1-4 can be skipped and the `run.sh` scripts run directly.

## How this was checked

The real data is not available outside the cluster, so the cleaned code was compared with
the original scripts on synthetic embeddings (5 models x 3 cohorts, original file formats),
and on the original files where they were in the repo:

| New | Original | Result |
|---|---|---|
| `run_probe.py` | `L0/TRAIN_PRE.py` | identical AUROC on all 60 configs x 25 splits |
| exp4 `prepare_wsc_data.py` + `run_wsc.py` | `Exp/prepare_wsc_data.py` + `L0/run_wsc_analysis_CORRECTED.py` | identical splits, AUROCs and cosines |
| exp5 `compute_iptw_weights.py` | `propensity/WeightDisease.py` | identical weights |
| exp5 `run_iptw.py` | `L0/prop.py` | identical AUROC, weighted and unweighted |
| exp1 `pairwise_stats.py` | `STAT/holmfdr.py` | identical p-values and Holm decisions (63 tests) |
| `plots/split_class_distribution.py` | thesis Figure 3.2 | same counts in every bar from `splits/L0` |
| `common/splits.py` | `split/agesplits.py` | reproduces the committed L0 age split files exactly |

The other probe scripts (`trainBinary.py`, `trainfinalnew.py`, `PRISM_TRAIN.py`) run the same
loop as `TRAIN_PRE.py`. The embedding extraction, patching and PRISM encoding were not run
here (no GPU, slides or model weights); their settings are copied 1:1 from the originals.

## Things to know before publishing

1. **Level-1 patches: confirmed bug in the original thesis run.** The L1 patches were made with
   `helpers/getPatches.py` by setting `LEVEL = 1`. That loop runs over the level-1 image size, but
   `read_region()` takes level-0 coordinates, so at L1 only the top-left ~1/4 x 1/4 of each slide was
   tiled, with neighbouring tiles overlapping by ~75% in each direction. L0 patches are correct.
   Affected: every L1 result, i.e. the L1 half of Experiment 1 and all of Experiments 2-5. This likely
   explains why fewer cases survive at L1 (LGG 390 vs 490). `preprocessing/02_extract_patches.py`
   fixes it (`--legacy-coords` reproduces the old tiling). To be valid, L1 must be re-patched,
   re-embedded and re-run.
2. **Disease label coding in Experiment 4.** The code used LUAD = 1, LUSC = 0; thesis Table 3.4
   says LUAD = 0, LUSC = 1. This sets the sign of Figure 4.6. The scripts keep LUAD = 1 so the
   figure reproduces (`--luad-label 0` flips it).
3. **Patch resolution.** Patches are 448x448 but resized to 224x224 before UNI, H-Optimus,
   ResNet and Virchow (MMM gets the full 448). The thesis does not mention the resize.
4. **Virchow versions.** Experiments 1, 2, 4 and 5 use Virchow2. Experiment 3 uses Virchow v1,
   which PRISM requires (thesis 2.3.3 says version 2).
5. **Adaptive max pooling** with K=8 bins followed by a max equals a plain global max (thesis eq. 2.2).
6. **Experiment 4 splits.** All 25 splits are evaluated; ethnicity AUROC is NaN where the test
   set has no Hispanic case. `--only-valid-splits` keeps only fully valid splits.
7. **L1 age splits** were rebuilt (see `splits/README.md`).
8. **Experiment 1 statistics vs the thesis text.** The original Holm results
   (`STAT/EXP1/*/pairwise_ALL_corrected_Holm_FDR.csv`, which also drew the Figure 4.1 brackets)
   show 3 significant comparisons at L0 (all LGG age, MMM lower than UNI, Virchow, H-Optimus) and
   4 at L1 (all LUSC race, MMM lower than every other model). None shows a foundation model beating
   ResNet, but Section 4.1 says Virchow, UNI and H-Optimus significantly outperformed ResNet.
   At L0 ResNet was never tested: `holmfdr.py` looked for "ResNet18" while the results say "ResNet"
   (fixed in `pairwise_stats.py`). Holm was applied once over all tests of a level.
9. **Experiment 2 statistics.** The original stain test also has a significant drop for
   Ethnicity / LUSC / Virchow (0.45 to 0.25, Holm p = 0.004), while Section 5.1 says only LGG age
   dropped significantly. ResNet was left out of that test; `compare.py` includes it.
10. **IPTW splits** may not match the IPTW cohort (see `splits/README.md`).
11. **Not original:** summary tables 4.1-4.4 and Figures 4.2, 4.5, 4.6 (no code for them was found).
    Everything else in Experiments 1-5 is ported from your scripts.

## Where the old files went

Only the code behind the thesis results is kept. Everything else (earlier training loops,
age regression, the astrocytoma/oligodendroglioma sex-shift test, KICH/SARC DICOM cohorts,
saliency and PCA plots, debug scripts, duplicate split folders) is still in the git history
of the original repository. `docs/OLD_REPO_MAP.md` maps every old file to its role; `docs/PIPELINE_FLOW.md` is the step-by-step flow chart.
