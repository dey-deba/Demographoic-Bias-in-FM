# Map of the ORIGINAL (pre-cleanup) repository

Reconstructed from the code in this repo and the thesis PDF (submitted 15.06.2026).
All scripts are config-at-the-top style: paths, model list, task and output dir are
hard-coded constants that were edited by hand between runs. Most paths point to the
Fraunhofer MEVIS cluster (`/deep_learning/...`) or to a Windows share
(`\\gaia\imageData\...`, `C:\Users\Dey\Thesis\...`).

---

## 1. The pipeline at a glance

```
TCGA .svs slides (LGG, LUAD, LUSC)  +  GDC clinical tables
        |
[A] Select slides per cohort ............ ExtractLuad.py, ExtractLusc.py
        |
[B] Patch extraction (448x448, L0 or L1,  helpers/getPatches.py
    HSV saturation mask, >=50% tissue)
        |                     \
        |                      [B2] Macenko stain norm (L1 only used) .. helpers/stainNormalization.py
        |                     /
[C] Patch manifest + demographic labels . L0/getManifestL0.py  (+ fix.py for *_bin columns)
        |
[D] Frozen encoder -> per-slide [N, D] .. L0/embUNI.py, embHOP.py, embV.py (Virchow2),
    tensor saved as wsi_embeddings.pt     embV1.py (Virchow v1), embMMM.py, embRESNET.py
        |                                 L0/testManifest.py rebuilds the embedding manifest (L0)
        |
[E] 25 patient-level 90:10 splits ....... split/generatesplits.py (L1), split/generatesplitsl0.py (L0),
                                          split/agesplits.py (age_bin, stratified)
        |
[F] Pool (mean / adaptive max) + probe .. L0/trainBinary.py (L0), L0/TRAIN_PRE.py (L1),
    (LogReg, HistGradientBoosting)        L0/trainfinalnew.py or L0/TRAIN_ALL.py (stain-norm L1)
        |
[G] Experiments 4.3 to 4.5 .............. L0/PRISM.py + L0/PRISM_TRAIN.py (aggregation)
                                          Exp/prepare_wsc_data.py + L0/run_wsc_analysis_CORRECTED.py (WSC)
                                          L0/prop.py (IPTW)
        |
[H] Statistics .......................... stat.py (old version only, see section 4)
```

Shared helpers used by the probe scripts: `L0/architecture.py` (MeanPooling,
AdaptiveMaxPoolingK) and `L0/WSI_Embedding_Dataset.py`. The copies in `Exp/` are
identical to the `L0/` ones. The root-level `architecture.py` and
`WSI_Embedding_Dataset.py` are an older, different API (pooling returns a tuple).

---

## 2. Thesis section -> script

| Thesis | What | Script(s) | Inputs -> outputs (cluster paths) |
|---|---|---|---|
| 3.2 Data | copy LUAD/LUSC slides out of the MMM lung folder | `ExtractLuad.py`, `ExtractLusc.py` | `tcga_luad_all_clean.csv` -> `Demographic_bias_model/tcga_luad/` |
| 3.2 Data | patch extraction | `helpers/getPatches.py` (set `LEVEL=0` or `1`, swap paths) | `.svs` -> `Level0_new_Patches/*_PatchL0`, L1: `NewLGGPatchL1`, `LungPatchL1`, `LUSCPatchL1` |
| 3.2 Data | patch manifest + labels | `L0/getManifestL0.py` | patches + `metaData/tcga_*_metaData.csv` -> `L1_Manifest/Manifest*.csv` (L0: `L0_Manifest/`) |
| 3.3 Tasks | binary labels | `fix.py` (gender/race/ethnicity), `age_bin` comes pre-made in the clinical CSV | in-place on manifests |
| 2.6 / 4.2 | Macenko normalisation (torchstain, target `target.png`) | `helpers/stainNormalization.py` | patches -> `StainNormPatches/L1/<cohort>` |
| 3.4 | feature extraction | `L0/emb*.py` (one per model) | manifest -> `<root>/embeddings_<MODEL>/<cohort>/embeddings/*.pt` + `wsi_embedding_manifest.csv` |
| 3.4 | fix L0 embedding manifests after crashed runs | `L0/testManifest.py` | -> `wsi_embedding_manifest_REBUILT.csv` |
| 3.2 | 25 stratified patient-level splits | `split/generatesplits.py` (L1), `split/generatesplitsl0.py` (L0), `split/agesplits.py` | -> `split/L1/*.pkl`, `split/L0/*.pkl`, `split/age/*.pkl` |
| 4.1 | demographics at L0 | `L0/trainBinary.py` | `L0WSIEmb/embeddings_*/<cohort>/..._REBUILT.csv` + `L0Split/*.pkl` -> `Logs/Experiments/<Task>` |
| 4.1 | demographics at L1 | `L0/TRAIN_PRE.py` (the `metaDataManifestL1` block, currently inside a `"""` comment) | `metaDataManifestL1/wsi_embedding_manifest_<cohort>_<MODEL>_metaData.csv` |
| 4.2 | stain-normalised L1 | `L0/trainfinalnew.py` (all 4 tasks in one run) | `StainNormPatches/L1/embeddings_*` -> `Logs/ExperimentsStainNormL1` |
| 4.3 | PRISM slide embeddings | `L0/PRISM.py` | Virchow **v1** L1 tile embeddings -> `L1WSIEmb/Experiments_PRISM_VV1` |
| 4.3 | PRISM probe | `L0/PRISM_TRAIN.py` (edit `TASK`) | -> `Logs/ExperimentsVirchow/WithPrism/<task>` |
| 4.3 | Virchow v1 mean / adaptmax baseline | `L0/TRAIN_PRE.py` current config (Virchow v1) or `L0/TRAIN_ALL.py` | -> `Logs/ExperimentsVirchowV1/...` |
| 4.4 | combined LUAD+LUSC manifest + disease/race-stratified splits | `Exp/prepare_wsc_data.py` | L1 metaData manifests -> `WSC_Analysis_LUAD_LUSC/combined_manifest_<MODEL>.csv`, `splits_<MODEL>.pkl` |
| 4.4 | WSC, 25 splits (thesis version) | `L0/run_wsc_analysis_CORRECTED.py` | -> `wsc_results_<timestamp>.csv` |
| 4.5 | IPTW vs unweighted disease probe | `L0/prop.py` | `propensity/<MODEL>/<MODEL>_combined_manifest_with_disease_iptw.csv` |
| 2.5 / 3.8 | Nadeau-Bengio t-test | `stat.py` | `detailed_results_LR_final.csv` |

---

## 3. Everything else (not in the thesis)

**Older generation, superseded** (root level, before the move to sklearn probes on `L0/`):
`run_all_experiments.py`, `run_all_experiments_random_splits.py`, `generate_cv_folds.py`,
`pilotTest.py`, `newTrain.py` (trained a torch linear head; 10-fold CV, then random splits),
`trainLR.py`, `trainLRall.py`, `trainAll.py`, `trainAllAge.py`, `getpooling.py`, `pooling.py`,
`architecture.py`, `WSI_Embedding_Dataset.py`, `wsi_emb/*` (first embedding scripts, LGG/Lung
manifests only), `helpers/getManifest.py`, `helpers/getSplit.py`.

**Abandoned experiments:**
- Age as regression: `L0/TRAIN_PRE_AGE.py`, `L0/train_baseline_age.py`, `trainAllAge.py`.
- Sex-shift LGG astrocytoma vs oligodendroglioma (male-train / female-test): `Exp3/*`, `split/generatesplitexp3.py`.
- Extra cohorts KICH / SARC from DICOM: `helpers/dicompatch.py`, `helpers/dicomManifest.py`.
- Earlier LUAD vs LUSC disease runs: `luscluad/*`, `trainLUSCLUADL1.py`, `split/generatesplitluscluad*.py`.
- Single-split WSC: `Exp/run_wsc_analysis_CORRECTED.py` (the `L0/` copy is the 25-split one).

**Exploration / debugging:** `L0/saliency.py`, `L0/saliencytrain.py`, `L0/SALIENCY_VISUALISE.py`,
`L0/pcavis.py`, `Exp/viswsc.py`, `L0/debug.py`, `L0/debugtest.py`, `L0/genPool.py`,
`split/correction.py` (split label counts), `helpers/counts.py` (MPP per slide).

**Empty / junk:** `L0/example.py`, `L0/train_parallel.py`, `New Python Source File.py`.

**Split files:** `split/L0`, `split/L0Split` and `split/L0SplitUNI` are byte-identical copies.
`split/L1` = L1 splits. The `.pkl` files directly in `split/` are an older L1 format.
`split/age` holds the stratified `age_bin` splits for L0 (490 LGG cases). The stratified L1
age splits that `TRAIN_PRE.py` reads (`/deep_learning/output/Deba/age/L1/`) are not in the repo.

---

## 4. Things that are missing from the repo

These produced numbers or figures in the thesis but there is no code for them here:

1. **Clinical label prep**: the script that built `metaData/tcga_*_metaData.csv`, including the median `age_bin`.
2. **The `metaDataManifestL1` join** (embedding manifest + demographics) used by all L1 experiments.
3. **Propensity / IPTW weights**: leave-one-out logistic regression on sex, race, ethnicity, age and the stabilised weights (thesis 3.7). `prop.py` only reads the finished `*_with_disease_iptw.csv`.
4. **Holm-corrected statistics**: `stat.py` compares only UNI / MMM / ResNet and uses Bonferroni (0.05/9) on an old results file. The Holm version (all models, and the one-sided normal vs stain-norm test in 4.2) is not here.
5. **All plots and tables**: Figures 3.2 and 4.1 to 4.6 and Tables 4.1 to 4.6.

If these live on the cluster or your laptop, they're worth adding.

---

## 5. Code vs thesis: things to know

1. **Disease labels are flipped in the WSC experiment.** `Exp/prepare_wsc_data.py` sets LUAD = 1, LUSC = 0. Thesis Table 3.4 says LUAD = 0, LUSC = 1. This sets the sign of every cosine in Figure 4.6. With the code's coding, the positive sex similarity (female = 1) means "the LUAD direction points toward female", which fits LUSC being 75% male. The numbers are internally consistent, but the table in the thesis does not match what was run.
2. **Patches are resized 448 -> 224** before UNI, H-Optimus and ResNet (and Virchow via its timm transform). So the effective resolution is half the nominal one. The thesis only mentions 448 x 448.
3. **Virchow version.** Main experiments use Virchow2 (`embV.py`, `hf-hub:paige-ai/Virchow2`, class token + mean patch tokens = 2560-d). The PRISM experiment uses Virchow **v1** (`embV1.py`), which is correct because PRISM is built on Virchow v1. Thesis 2.3.3 says PRISM is for Virchow version 2.
4. **Adaptive max pooling** is `AdaptiveMaxPool1d(8)` over patches followed by a max over the 8 bins. That is mathematically the same as a plain global max per feature, which matches thesis eq. 2.2, so `K=8` does nothing.
5. **`L0/trainBinary.py` does not run with `L0/architecture.py`**: it does `out, _ = pool_module(X)`, which needs the root-level `architecture.py` (returns a tuple). It must have been run from a folder that had the old file.
6. **Age in the WSC/IPTW cohort** uses `age_bin` from each cohort's own median (67 LUAD, 68 LUSC), so the combined task is "above own-cohort median", not one global threshold. (Also: thesis 3.3 says LUAD median 67, Tables 3.2/3.3 say 66 / 65.)
7. **WSC and PRISM run on L1** embeddings (`metaDataManifestL1`, `L1WSIEmb`). The thesis does not say which level.
8. **WSC PCA** keeps 99% variance with at least 50 components, fitted per split on train only.
9. The combined LUAD+LUSC cohort is restricted to cases with all four demographics present **and** present for all five models, which is how you get 523 cases.

---

## 6. Security

`hcl_files/hclfile.txt` (Nomad job file) contains a Weights & Biases API key in plain text.
Revoke it, then remove the file (it stays in git history unless the history is rewritten).
