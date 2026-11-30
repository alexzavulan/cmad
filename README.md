# cmad: a negative memory bank for few-shot visual anomaly detection

This repository holds the code for the report *Self-Supervised Visual Anomaly Detection with Few Labelled Faults under Severe Class Imbalance* (Alex Zavulan, Aalborg University, 2026).

**The starting point** is one-class anomaly detection by patch nearest neighbours, as in PatchCore and AnomalyDINO: a memory bank of patch features from normal images, and the distance to it as the anomaly score.

**The study** adds a few labelled faults as a second memory bank, a bank of fault patches called the *negative bank*. It asks when this helps. Features come from frozen DINOv2 (ViT-S/14, ViT-B/14) and WideResNet-50-2 backbones, and the evaluation uses the 15 categories of MVTec AD.

![Anomaly maps without and with the negative bank](docs/img/mechanism_maps.png)

*Anomaly maps without and with the negative bank (ViT-S/14, λ = 1). Harmless oddities in normal images fade, while defects stay hot, including one of a type the bank has no examples of. Images from MVTec AD (CC BY-NC-SA 4.0).*

## Main findings

The findings below are those of chapter 5 of the report.

- **Few labelled faults.** A negative bank built from a few labelled faults improves image AUROC over one-class scoring, for every backbone. The gain grows with the number of labelled faults per defect type.
- **Pixel masks against image-level labels.**
  - The bank can be built from pixel masks or from image-level labels alone, by taking the top 10 % of patches farthest from the normal bank.
  - With image-level labels the gain in image AUROC is smaller than with pixel masks.
  - Only the pixel masks improve localisation, with DINOv2 features. With image-level labels, AUPRO falls below that of one-class scoring.
- **Unseen defect types.** With DINOv2 features, at moderate λ the bank does not harm defect types it has no examples of, and even gains on them; with WRN-50-2, some unseen types lose. At large λ they fall below one-class scoring.
- **Balance is not needed.** Spreading the same number of labelled faults unevenly over the defect types does not change the gain.
- **Against a linear probe.** With the same image-level labels, the negative bank does better than a linear probe on frozen features. The lead is largest at one labelled fault.
- **At a deployed threshold.** The bank flags more faulty images at almost the same false-alarm rate.

## Method

The score of a test patch x is

```
s(x) = d_n(x) / δ_n  −  λ · d_a(x) / δ_a
```

| Symbol | Meaning |
|---|---|
| d_n(x) | distance to the nearest patch in the normal memory bank |
| d_a(x) | distance to the nearest patch in the negative bank |
| δ_n, δ_a | the median of those distances over the patches of held-out validation normals, which puts λ on the same scale in every category |

With λ = 0 the score is one-class scoring. The image score is the maximum patch score (WideResNet-50-2) or the mean of the top 1 % (DINOv2).

The negative bank takes its patches from the labelled faults in one of three ways:

- **pixel masks:** the patches that the ground-truth mask touches;
- **top 10 % of patches:** the patches farthest from the normal bank, which needs only image-level labels;
- **random 10 % of patches:** a control for the top 10 %.

λ is either selected per category by leave-one-fault-out validation on the labelled faults and the validation normals, or fixed at λ = 1. The baseline is a class-weighted, L2-regularised logistic regression on one global feature per image.

## Repository layout

| Path | Contents |
|---|---|
| `src/cmad/acquire/` | image preprocessing and AnomalyDINO's zero-shot foreground mask |
| `src/cmad/data/` | dataset manifests (`ingest`), data regimes and splits |
| `src/cmad/features/` | frozen backbones and the on-disk feature cache |
| `src/cmad/scorers/` | one-class kNN, the negative bank, and the linear probe |
| `src/cmad/eval/` | anomaly maps and metrics (image AUROC, pixel AUROC, AUPRO, threshold metrics) |
| `src/cmad/report/` | builds every table and figure of the report from the run records |
| `src/cmad/run.py` | one run: one category, regime, backbone, scorer and seed |
| `src/cmad/sweep.py` | expands an experiment into runs, locally or as a Slurm job array |
| `configs/` | Hydra configs: backbones, layers, scorers, regimes, category tiers and experiments |
| `slurm/` | job scripts for the AI-LAB cluster (see [docs/cluster.md](docs/cluster.md)) |
| `scripts/` | the dataset integrity check and a reproduction summary |
| `reference/` | published PatchCore and AnomalyDINO numbers, used to check the reproduction |
| `tests/` | unit tests |

[docs/experiments.md](docs/experiments.md) maps each experiment config to its data regime and report section.

## Setup

**Laptop** (Python 3.12, managed by [uv](https://docs.astral.sh/uv/)):

```
uv sync
```

**Cluster.** The runs were made inside an NVIDIA PyTorch container, with a plain virtual environment on top:

```
python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements-cluster.txt
```

`uv` is not used there, because it would replace the container's tuned PyTorch build with a generic one.

## Data

**Download.** Get MVTec AD from the [MVTec website](https://www.mvtec.com/company/research/datasets/mvtec-ad). It is licensed under CC BY-NC-SA 4.0.

**Layout.** Every path is relative to one data root, set by `CMAD_DATA_ROOT`. The raw images go in `$CMAD_DATA_ROOT/raw/mvtec_ad/<category>/…`.

**Manifest.** Build it with:

```
python -m cmad.data.ingest mvtec_ad
```

**Integrity check.** `make data-check` runs it on the complete download.

## Running

**Feature cache.** Features are extracted once per backbone and layer and cached on disk:

```
python -m cmad.features extract --backbone dinov2_vits14 --layers last_raw --tier core
```

**A single run** composes the Hydra configs with overrides. For example, the negative bank with pixel-mask negatives on screw, at five labelled faults per defect type:

```
python -m cmad.run category=screw regime.name=few_abn_k5 scorer=negbank \
    scorer.source=gt_mask scorer.scale=val_median 'layers.names=[last_raw]' \
    scorer.normalize=true seed=0
```

Add `--cfg job` to print the composed config without running.

**An experiment**, a grid of runs from `configs/experiment/<name>.yaml`:

```
python -m cmad.sweep experiment=e04_neg_bank launcher=dry      # list the runs
python -m cmad.sweep experiment=e04_neg_bank launcher=local    # run them here
python -m cmad.sweep experiment=e04_neg_bank launcher=slurm    # write a Slurm job array
```

**Output.** Each run writes one JSON record to `$CMAD_DATA_ROOT/results/runs/`, named by a hash of the settings that determine its numbers. A finished run is found by that hash and not repeated.

## Reproducing the report's tables and figures

```
python -m cmad.report
```

This reads the run records and writes every table (Markdown, LaTeX and CSV) and figure to `report/generated/`. That folder is not tracked; it is regenerated from the records.

The figure at the top of this page is `report/generated/mechanism_maps.png`, copied to `docs/img/`. Building it needs the cached features and images of screw, pill and capsule.

## Tests

```
make test
```

## Acknowledgements and licence

- The one-class scorer follows **PatchCore** (Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022) and **AnomalyDINO** (Damm et al., *AnomalyDINO: Boosting Patch-Based Few-Shot Anomaly Detection with DINOv2*, WACV 2025).
- The DINOv2 weights are loaded through `torch.hub` from the official DINOv2 repository (Oquab et al., 2024).
- MVTec AD is by Bergmann et al. (CVPR 2019) and is licensed under CC BY-NC-SA 4.0. No images are included here, apart from the figure above.
- The code is released under the MIT licence (see `LICENSE`).
