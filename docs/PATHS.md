# All data paths

Collected from the original scripts. Not checked on the cluster: run `bash check_paths.sh` there.

`D` = `/deep_learning/output/Deba` (from Windows: `\\gaia\imageData\deep_learning\output\Deba`).
`{C}` = `LGG`, `LUAD`, `LUSC`.

## 1. Raw slides and clinical data

| What | Path |
|---|---|
| LGG slides (.svs) | `/deep_learning/input/data/mmm/tcga_lgg` |
| LUAD + LUSC slides, mixed | `/deep_learning/input/data/mmm/lung_tcga` |
| LUAD slides, copied by step 1 | `D/Demographic_bias_model/tcga_luad` |
| LUSC slides, copied by step 1 | `D/Demographic_bias_model/tcga_lusc` |
| Slide lists for step 1 | `D/Demographic_bias_model/tcga_luad_all_clean.csv`, `.../tcga_lusc_all_clean.csv` |
| Clinical tables (sex, race, ethnicity, age) | `D/metaData/tcga_lgg_metaData.csv`, `tcga_luad_metaData.csv`, `tcga_lusc_metaData.csv` |

## 2. Patches and patch manifests

| Level | Patches | Patch manifest |
|---|---|---|
| L0 (20x/40x) | `D/Level0_new_Patches/LGG_PatchL0`, `LUAD_PatchL0` (LUSC possibly `D/Level0_Patches/LUSC_Patch`) | `D/L0_Manifest/Manifest{C}.csv` |
| L1 (5x/10x), **made with the patching bug** | `D/Demographic_bias_model/NewLGGPatchL1`, `LungPatchL1` (LUAD), `LUSCPatchL1` | `D/L1_Manifest/Manifest{C}.csv` |
| L1 stain-normalised | `D/StainNormPatches/L1/{C}` | `D/StainNormPatches/PatchManifest/L1/Manifest{C}.csv` |

## 3. Embeddings (one `wsi_embeddings.pt` per slide + `wsi_embedding_manifest*.csv` per cohort)

| Set | Path | Model folder names |
|---|---|---|
| L0, Exp 1 | `D/L0WSIEmb/embeddings_{MODEL}/{C}/wsi_embedding_manifest_REBUILT.csv` | MMM, UNI, RESNET18, VIRCHOW (=Virchow2), HOPTIMUS |
| L1, Exp 1 + WSC input | `D/Demographic_bias_model/metaDataManifestL1/wsi_embedding_manifest_{C}_{MODEL}_metaData.csv` | MMM, UNI, RESNET, VIRCHOW, HOPT |
| L1 stain-normalised, Exp 2 | `D/StainNormPatches/L1/embeddings_{MODEL}/{C}/wsi_embedding_manifest.csv` | MMM, UNI, RESNET (old scripts also mention RESNET18), VIRCHOW, HOPTIMUS |
| L1 Virchow v1, Exp 3 | `D/L1WSIEmb/embeddings_VIRCHOW_v1/{C}/wsi_embedding_manifest.csv` | |
| L1 PRISM slide vectors, Exp 3 | `D/L1WSIEmb/Experiments_PRISM_VV1/{C}/wsi_embedding_manifest.csv` | |

The L1 `metaData` CSVs are tables that point to the `.pt` files; the actual location of each `.pt`
is in their `embedding_path` column (no L1 extraction script with those output paths survived).

## 4. Splits per experiment

| Experiment | In the clean repo | Original location on the cluster |
|---|---|---|
| Exp 1, L0 | `splits/L0/{C}_{sex,race,ethnicity,age}.pkl` | `D/L0Split/` (sex/race/ethnicity), `split/age/` in the old repo (age) |
| Exp 1, L1 | `splits/L1/{C}_{sex,race,ethnicity,age}.pkl` | `D/L1/` (sex/race/ethnicity), `D/age/L1/` (age, not committed; rebuilt) |
| Exp 2, stain norm | same as Exp 1 L1 | originally `D/L1/` incl. the unstratified age file |
| Exp 3, PRISM | same as Exp 1 L1 | `D/L1/` |
| Exp 4, WSC | made at run time: `results/exp4_wsc/splits_{MODEL}.pkl` | `D/WSC_Analysis_LUAD_LUSC/splits_{MODEL}.pkl` |
| Exp 5, IPTW | `splits/iptw/LUAD_LUSC_disease_ORIGINAL.pkl` | `D/propensity/random_splits_LUAD_LUSC_disease_case_n25_ratio90_seed0.pkl` |

## 5. Stain normalisation (Exp 2)

| What | Path |
|---|---|
| Reference image | `D/Demographic_bias_model/target.png` |
| Input patches (L1) | the L1 patch folders in section 2 |
| Output patches | `D/StainNormPatches/L1/{C}` |
| Embeddings of normalised patches | `D/StainNormPatches/L1/embeddings_{MODEL}/{C}/` |

## 6. WSC (Exp 4)

| What | Path |
|---|---|
| Input | the L1 `metaDataManifestL1` CSVs for LUAD and LUSC (section 3) |
| Original output | `D/WSC_Analysis_LUAD_LUSC/` (`combined_manifest_{MODEL}.csv`, `splits_{MODEL}.pkl`, `wsc_results_*.csv`) |
| Clean repo output | `results/exp4_wsc/` (`WSC_DIR` in `config.sh`) |

## 7. Propensity / IPTW (Exp 5)

| What | Path |
|---|---|
| Input | WSC combined manifests: `D/WSC_Analysis_LUAD_LUSC/combined_manifest_{MODEL}.csv` (clean repo: `results/exp4_wsc/`) |
| Original weights | `D/propensity/{MODEL}/{MODEL}_combined_manifest_with_disease_iptw.csv` |
| Original splits | `D/propensity/random_splits_LUAD_LUSC_disease_case_n25_ratio90_seed0.pkl` |
| Original results | `D/propensity/detailed_results_20260512_193153.csv` |
| Clean repo output | `results/exp5_iptw/` (`IPTW_DIR` in `config.sh`) |

## 8. Your original results (to compare re-runs against)

| Experiment | Path |
|---|---|
| Exp 1, L0 | `D/Logs/ExperimentsL0/{Sex,Race,Ethnicity,Age_C}/detailed_results.csv` |
| Exp 1, L1 | `D/Logs/ExperimentsL1/{Sex,Race,Ethnicity,Age_C}/detailed_results.csv` |
| Exp 2 | `D/Logs/ExperimentsStainNormL1/{gender_bin,race_bin,ethnicity_bin,age_c}/detailed_results.csv`, combined: `all_tasks_combined_20260507_150956.csv` |
| Exp 3 | `D/Logs/ExperimentsVirchow/WithPrism/<task>/`, `D/Logs/ExperimentsVirchowV1/<Task>/` |
| Exp 4 | `D/WSC_Analysis_LUAD_LUSC/wsc_results_*.csv` |
| Exp 5 | `D/propensity/detailed_results_20260512_193153.csv` |
| Stats (Holm) | old repo `STAT/EXP1/L0`, `STAT/EXP1/L1`, `STAT/STAIN_NORMALIZATION`, `STAT/IPTW` |
