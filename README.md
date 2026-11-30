# cmad: a negative memory bank for few-shot visual anomaly detection

Code for the report *Self-Supervised Visual Anomaly Detection with Few Labelled Faults under Severe Class Imbalance* (Alex Zavulan, Aalborg University, 2026).

One-class patch-nearest-neighbour anomaly detection (PatchCore, AnomalyDINO) is extended with a second memory bank built from a few labelled faults, the *negative bank*. Features come from frozen DINOv2 (ViT-S/14, ViT-B/14) and WideResNet-50-2. The evaluation is on MVTec AD.

![Anomaly maps without and with the negative bank](docs/img/mechanism_maps.png)

*Anomaly maps without and with the negative bank (ViT-S/14, λ = 1): harmless oddities fade, while defects stay hot, including one of an unseen type. Images from MVTec AD (CC BY-NC-SA 4.0).*

## Findings

These are the findings of chapter 5 of the report.

- **Few labelled faults.** A few labelled faults improve image AUROC over one-class scoring for every backbone, and the gain grows with their number.
- **Pixel masks against image-level labels.** Image-level labels (the top 10 % of patches) gain less than pixel masks. Only the pixel masks improve localisation, with DINOv2 features.
- **Unseen defect types.** With DINOv2, unseen defect types are not harmed at moderate λ and even gain. With WRN-50-2 some of them lose, and at large λ they fall below one-class scoring.
- **Spread of the labels.** Spreading the same labels unevenly over the defect types does not change the gain.
- **Against a linear probe.** With the same image-level labels, the bank beats a linear probe on frozen features.
- **At a deployed threshold.** The bank flags more faulty images at almost the same false-alarm rate.

## Method

```
s(x) = d_n(x) / δ_n  −  λ · d_a(x) / δ_a
```

d_n and d_a are a patch's distances to the normal bank and to the negative bank. δ_n and δ_a are their medians over validation normals. λ is selected by leave-one-fault-out validation or fixed at 1; λ = 0 is one-class scoring.

## Usage

```
uv sync
export CMAD_DATA_ROOT=/path/to/data            # MVTec AD in $CMAD_DATA_ROOT/raw/mvtec_ad
python -m cmad.data.ingest mvtec_ad            # image manifest
python -m cmad.features extract --backbone dinov2_vits14 --layers last_raw --tier core
python -m cmad.sweep experiment=e04_neg_bank launcher=local
python -m cmad.report                          # tables and figures -> report/generated/
make test
```

- [docs/experiments.md](docs/experiments.md) maps each experiment config to the report.
- [docs/cluster.md](docs/cluster.md) covers Slurm.

## Acknowledgements and licence

- The method builds on PatchCore (Roth et al., CVPR 2022) and AnomalyDINO (Damm et al., WACV 2025).
- The DINOv2 weights come from Oquab et al. (2024) via `torch.hub`.
- MVTec AD (Bergmann et al., CVPR 2019) is licensed under CC BY-NC-SA 4.0.
- The code is under the MIT licence.
