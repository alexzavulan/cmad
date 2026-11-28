"""The negative bank's gain over one-class scoring at one and five labelled faults per type.

Every category, both k on their own test sets, the negative patches taken from the ground-truth
masks. Three negative-bank rows: lambda selected per run, lambda = 1 in normalised units (from
the normalised-score runs, read off their lambda curve), and the paired gain of the selected
rule. The share of the remaining error removed is pooled per seed (mean gain over categories
divided by 100 minus the mean one-class AUROC), because a per-category ratio swings wildly for
categories already near 100 %.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cmad.report.few_abnormal import paired_runs
from cmad.report.lambda_curves import lambda_runs
from cmad.report.runs import BACKBONE_ORDER
from cmad.report.tables import mean_std, write_table

KS = (1, 5)
NAMES = {"S": "ViT-S/14", "B": "ViT-B/14", "WRN": "WRN-50-2"}
ROWS = {
    "one_class": "One-class scoring",
    "selected": "Negative bank, selected λ",
    "fixed": "Negative bank, λ = 1",
    "gain": "Gain",
    "removed": "Remaining error removed (%)",
}
_KEYS = ["bb", "k", "category", "seed"]
_TOL = 1e-9


def h1_runs(study: pd.DataFrame) -> pd.DataFrame:
    """One row per backbone, k, category and seed: one-class and selected-lambda image AUROC
    and AUPRO, and the image AUROC at lambda = 1 in normalised units."""
    pairs = paired_runs(study)
    pairs = pairs[pairs["k"].isin(KS)]
    curves = lambda_runs(study, "gt_mask", "val_median")
    curves = curves[curves["k"].isin(KS)]
    curves["bb"] = curves["bb"].astype(str)
    pairs = pairs.assign(bb=pairs["bb"].astype(str))
    at = curves.pivot_table(index=_KEYS, columns="lam", values="image_auroc")
    at = at[[0.0, 1.0]].rename(columns={0.0: "zero", 1.0: "fixed_image_auroc"})
    out = pairs.merge(at.reset_index(), on=_KEYS, how="outer", indicator=True)
    if (out["_merge"] != "both").any():
        raise ValueError("the two run sets do not cover the same runs")
    if (out["zero"] - out["knn_image_auroc"]).abs().max() > _TOL:
        raise ValueError("one-class AUROC differs between the two run sets")
    if out["fixed_image_auroc"].isna().any():
        raise ValueError("a run has no lambda = 1 value")
    out = out.drop(columns=["_merge", "zero"])
    return out


def h1_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Long format: per backbone, k and row, the mean and SD over seeds (n - 1) of the mean over
    categories, for image AUROC and AUPRO@0.3 (NaN where the row has none)."""
    per_seed = runs.groupby(["bb", "k", "seed"], observed=True).agg(
        one_class_auroc=("knn_image_auroc", "mean"),
        selected_auroc=("neg_image_auroc", "mean"),
        fixed_auroc=("fixed_image_auroc", "mean"),
        gain_auroc=("gain_image_auroc", "mean"),
        one_class_aupro=("knn_aupro_0.3", "mean"),
        selected_aupro=("neg_aupro_0.3", "mean"),
        gain_aupro=("gain_aupro_0.3", "mean"),
        n_categories=("category", "nunique"),
    )
    per_seed["removed_auroc"] = (
        100.0 * per_seed["gain_auroc"] / (100.0 - per_seed["one_class_auroc"])
    )
    rows = []
    for (bb, k), seeds in per_seed.groupby(["bb", "k"], observed=True):
        for row in ROWS:
            entry = {
                "bb": bb,
                "k": k,
                "row": row,
                "n_seeds": len(seeds),
                "n_categories": int(seeds["n_categories"].max()),
            }
            for metric in ("auroc", "aupro"):
                column = f"{row}_{metric}"
                values = seeds.get(column)
                entry[f"{metric}_mean"] = np.nan if values is None else values.mean()
                entry[f"{metric}_std"] = np.nan if values is None else values.std()
            rows.append(entry)
    return pd.DataFrame(rows)


def write_h1_gain(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    table = h1_table(h1_runs(study))
    at = table.set_index(["bb", "k", "row"])
    header = [
        "Backbone",
        "Scorer",
        "image AUROC, k = 1",
        "image AUROC, k = 5",
        "AUPRO@0.3, k = 1",
        "AUPRO@0.3, k = 5",
    ]
    rows = []
    for bb in BACKBONE_ORDER:
        for i, (row, label) in enumerate(ROWS.items()):
            cells = [NAMES[bb] if i == 0 else "", label]
            for metric in ("auroc", "aupro"):
                for k in KS:
                    r = at.loc[(bb, k, row)]
                    mean, std = r[f"{metric}_mean"], r[f"{metric}_std"]
                    if pd.isna(mean):
                        cells.append("–")
                    elif row == "removed":
                        cells.append(f"{mean:.0f} ± {std:.0f}".replace("-", "−"))
                    else:
                        cells.append(mean_std(mean, std, 2, signed=row == "gain"))
            rows.append(cells)
    note = (
        "Percent. Mean ± standard deviation over 5 seeds of the mean over the 15 categories; "
        "k is the number of labelled faults per defect type, each k on its own test set. "
        "Negative patches from the ground-truth masks. The gain is the paired difference "
        "between the selected-λ negative bank and one-class scoring on the same split. The "
        "remaining error removed is the gain as a share of 100 minus the one-class AUROC, "
        "pooled over categories per seed. AUPRO is given at the selected λ only."
    )
    return write_table(out_dir, "h1_gain", table, header, rows, "llrrrr", note)
