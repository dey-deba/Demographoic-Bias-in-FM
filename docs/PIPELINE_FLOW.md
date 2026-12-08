# Pipeline flow (step by step, with file names)

Paths for Step 6 live in `config.sh`; check them on the cluster with `bash check_paths.sh`.

```
Step 1  Select slides: all diagnostic slides per patient, same rule for LGG, LUAD, LUSC
        preprocessing/01_select_slides.py
        -> one folder of .svs slides per cohort
            |
Step 2  448x448 tissue patches at L0 and L1 (L1 bug fixed)
        preprocessing/02_extract_patches.py --level 0|1
        preprocessing/02b_stain_normalize.py            (Experiment 2 only)
        -> patch .png files per slide
            |
Step 3  Patch manifest with demographics + binary labels
        preprocessing/03_build_patch_manifest.py
        -> Manifest<COHORT>.csv (gender_bin, race_bin, ethnicity_bin, age_bin)
            |
Step 4  Frozen encoder embeddings, one run per model
        embeddings/extract_embeddings.py --model uni|hoptimus0|virchow2|virchow|mmm|resnet18
        (embeddings/models.py, embeddings/rebuild_manifest.py)
        -> wsi_embeddings.pt per slide + wsi_embedding_manifest.csv per cohort
            |
Step 5  25 patient-level 90:10 splits (already in the repo)
        splits/L0, splits/L1, splits/iptw, splits/make_splits.py
        plots/split_class_distribution.py                -> Figure 3.2
            |
Step 6  Experiments: bash experiments/<exp>/run.sh
        Exp 1  L0 vs L1         run_probe.py, summary_tables.py, pairwise_stats.py,
                                plots/auroc_panels.py    -> Tables 4.1-4.4, Fig 4.1, 4.2
        Exp 2  Stain norm       run_probe.py, compare.py, plots/auroc_panels.py -> Fig 4.3
                                (needs Exp 1 L1 results)
        Exp 3  PRISM            prism_encode.py, run_probe.py, plots/auroc_panels.py -> Fig 4.4
                                (needs Virchow v1 embeddings)
        Exp 4  WSC              prepare_wsc_data.py, run_wsc.py, plots/wsc_figures.py -> Fig 4.5, 4.6
        Exp 5  IPTW             compute_iptw_weights.py, run_iptw.py -> Table 4.6
                                (needs Exp 4 combined manifests)

Shared by all: common/pooling.py, dataset.py, splits.py, probe.py, stats.py
```
