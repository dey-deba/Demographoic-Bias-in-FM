# Split files

25 repeated, stratified, patient-level 90:10 splits per cohort and task.
Repetition r uses `random_state = r` (r = 1..25). All slides of a patient are on the same side.

| Folder | Task files | Source in the old repo | Used by |
|---|---|---|---|
| `L0/` | `{COHORT}_sex/race/ethnicity.pkl` | `split/L0/` (identical to `split/L0Split/`, `split/L0SplitUNI/`) | Exp 1 (L0) |
| `L0/` | `{COHORT}_age.pkl` | `split/age/` (stratified on `age_bin`) | Exp 1 (L0) |
| `L1/` | `{COHORT}_sex/race/ethnicity.pkl` | `split/L1/` | Exp 1 (L1), Exp 2, Exp 3 |
| `L1/` | `{COHORT}_age.pkl` | **regenerated** (see below) | Exp 1 (L1), Exp 2, Exp 3 |
| `L1/` | `{COHORT}_age_UNSTRATIFIED.pkl` | `split/L1/` (split on raw age, not stratified) | kept only for reference |

Case counts match thesis Tables 3.2 (L0) and 3.3 (L1) exactly, e.g. L0 LGG: 490 cases for sex
(271 M / 219 F), 472 for race (452 W / 20 B), 456 for ethnicity (424 / 32).

Age thresholds (`age_bin = 1` if age > threshold): LGG 40, LUAD 67, LUSC 68 (thesis Section 3.3).

## About the L1 age splits

The original stratified L1 age splits lived on the cluster at
`/deep_learning/output/Deba/age/L1/` and were not committed. `L1/{COHORT}_age.pkl` were rebuilt
from the per-case ages in the L1 files with the exact `split/agesplits.py` procedure (the same
code reproduces the committed L0 age splits byte for byte). They can still differ from the
cluster files if the case order of the manifest differed. If you still have the cluster
files, copy them over these.

Also note: in the old code the stain-normalised run (`L0/trainfinalnew.py`) read its age splits
from `/deep_learning/output/Deba/L1/`, i.e. the **unstratified** file, while the normal L1 run
(`L0/TRAIN_PRE.py`) read `/deep_learning/output/Deba/age/L1/`. So the paired age comparison in
Exp 2 may have used different splits on the two sides. The new run scripts use the same file for both.

## Not here

* WSC splits (Exp 4) are created by `experiments/exp4_weight_space_correlation/prepare_wsc_data.py`.
## IPTW splits (Exp 5): `iptw/LUAD_LUSC_disease_ORIGINAL.pkl`

Copied from the old repo (`propensity/random_splits_LUAD_LUSC_disease_case_n25_ratio90_seed0.pkl`),
the same file name `L0/prop.py` loaded. Be aware it was made by `propensity/make_luad_lusc_disease_splits.py`
from an earlier **race-IPTW** manifest: 632 cases (L0 manifests, disease coded LUAD 0 / LUSC 1),
`StratifiedShuffleSplit(random_state=0)`. The thesis IPTW cohort is the 523-case WSC cohort, so with this
file each split trains and tests on whichever of its cases are in the 523 (only case IDs are used, so the
coding difference does not matter, but test sets are smaller and not stratified for this cohort).
If the cluster copy differs, use that one. `IPTW_SPLITS=new bash experiments/exp5_iptw/run.sh` makes fresh
disease-stratified splits on the 523 cases instead.
