# Experiments

Each file in `configs/experiment/` defines a grid of runs: the base settings, the factors to cross (backbone, regime, seed, …), and the categories (`tier`). The file names keep the order in which the experiments were run (`e02`–`e07`); this page says what each one is.

**Data regimes**, as in Table 4.1 of the report:

| Code | Regime | Normal images in the bank | Labelled faults |
|---|---|---|---|
| R0 | one-class | all training normals | none |
| R1 | few-normal | k ∈ {1, 2, 4, 8, 16} | none |
| R2 | few-fault | all training normals | k per defect type |
| R3 | long-tail | all training normals | five per defect type on average, spread with ratio ρ ∈ {1, 3, 10} |
| R4 | held-out type | all training normals | five per defect type, except one type, which has none |

**Naming:**
- In the configs, `few_abn_k<k>`, `longtail_r<ρ>` and `lodo_<type>` name the R2, R3 and R4 splits.
- "kNN" is one-class scoring.
- "Raw λ" weighs the raw distances. "Normalised λ" (`scorer.scale=val_median`) divides each distance by its median over the validation normals, as in the report's score.

**Report outputs.** `python -m cmad.report` writes the outputs to `report/generated/`. Sections are those of the report.

## Used in the report

| Config(s) | Regime | What it runs | Report section | Outputs |
|---|---|---|---|---|
| `e02_oneclass`, `e02_oneclass_wrn` | R0 | one-class scoring, all three backbones (DINOv2 also at block 8) | 5.1 reproduction of PatchCore and AnomalyDINO | `normal_only`, `gate1` |
| `e04_knn`, `e04_knn_wrn` | R2 | one-class scoring on the few-fault splits, k = 1, 5, 10; the paired reference for every gain | 5.2–5.4, 5.7 | `few_abnormal`, `h1_gain`, `thresholds` |
| `e04_neg_bank`, `e04_neg_bank_wrn` | R2 | negative bank with pixel-mask negatives, raw λ selected per run, k = 1, 2, 3, 5, 10 | 5.2, 5.3, 5.7 | `few_abnormal`, `h1_gain`, `shots`, `neg_source`, `h2_source`, `thresholds`, `claims` |
| `e04a_lambda_scale`, `e04a_lambda_scale_b`, `e04a_lambda_scale_wrn` | R2 | the same with normalised λ, k = 1, 5 | 5.2, 5.7 (the λ = 1 rows); 6 | `h1_gain`, `lambda_rules`, `thresholds`, `selection_ceiling`, `mechanism_maps` |
| `e04a_lambda_scale_topq`, `e04a_lambda_scale_topq_wrn` | R2 | top-10 % negatives with normalised λ, k = 1, 5 | λ-curve comparison | `lambda_*` |
| `e04c_neg_source_s`, `e04c_neg_source_b`, `e04c_neg_source_wrn` | R2 | negatives from image-level labels: top q or random q of each labelled fault's patches, q = 1, 5, 10, 25 %; only q = 10 % is reported | 5.3, 5.4 | `neg_source`, `h2_source`, `h2_size`, `h3_probe`, `claims` |
| `e07_probe`, `e07_probe_wrn` | R2, R4 | the linear probe; the class-weighted loss is reported, the others go to a side file | 5.4, 5.5 | `probes_few`, `probes_lodo`, `h3_probe`, `h4_unseen`, `thresholds`, `claims` |
| `e06_lodo_neg_bank`, `e06_lodo_neg_bank_wrn` | R4 | negative bank, one defect type held out in turn, normalised λ | 5.5; 6 | `lodo_rule`, `lodo_lambda`, `h4_unseen`, `unseen_mechanism`, `mechanism_maps`, `claims` |
| `e06_lodo_knn`, `e06_lodo_knn_wrn` | R4 | one-class scoring on the same splits (pixel metrics) | 5.5 | `lodo_*` |
| `e05_longtail_neg_bank`, `e05_longtail_neg_bank_wrn` | R3 | negative bank with the same budget spread unevenly over defect types | 5.6 | `longtail_*`, `h5_longtail` |
| `e05_longtail_knn`, `e05_longtail_knn_wrn` | R3 | one-class scoring on the same splits (pixel metrics) | 5.6 | `longtail_*` |

## Not used in the report

| Config(s) | What it was |
|---|---|
| `e03_few_normal`, `e03_few_normal_wrn` | R1, the few-normal regime: memory banks of k training normals. Defined in the report, but no result is reported. |
| `e04_max` | Robustness check: the maximum patch score instead of the top-1 % mean for DINOv2. |
| `e07_probe_c`, `e07_probe_c_wrn` | The probe at C = 0.1 and 10, a sensitivity check. |
| `e07_probe_knn`, `e07_probe_knn_wrn` | Side runs: the probe with the one-class score as an extra input. |
| `layer_sweep`, `layer_sweep_raw` | One-class scoring on every DINOv2 block, three development categories, used to choose the layer. |
| `negbank_dev` | First pass of the negative bank on three development categories. |
| `negbank_roi` | The foreground-mask check, which was not reported. |
