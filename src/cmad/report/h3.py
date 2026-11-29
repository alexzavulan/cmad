"""The negative bank built from the top 10 % of patches against the linear probe.

Both use image-level labels only and the same labelled faults, on the same splits. Every
category, k = 1 and k = 5 each on its own test set, the bank at its selected lambda, the probe
class-weighted at C = 1. The note gives the paired difference bank minus probe.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cmad.report.probes import HEADLINE, PROBE_C, _probe_name, few_methods
from cmad.report.runs import BACKBONE_ORDER, seed_summary
from cmad.report.tables import mean_std, write_table

KS = (1, 5)
NAMES = {"S": "ViT-S/14", "B": "ViT-B/14", "WRN": "WRN-50-2"}
PROBE = _probe_name(HEADLINE, PROBE_C, False)
METHODS = {
    "kNN": "One-class scoring",
    "bank, farthest 10 %": "Negative bank, top 10 % of patches",
    PROBE: "Linear probe",
}


def h3_runs(study: pd.DataFrame) -> pd.DataFrame:
    """One row per backbone, k, category, seed and method: image AUROC."""
    runs = few_methods(study, ks=KS)
    runs = runs[runs["k"].isin(KS) & runs["method"].isin(METHODS)]
    runs = runs[["bb", "k", "category", "seed", "method", "image_auroc"]].copy()
    runs["bb"] = runs["bb"].astype(str)
    return runs


def h3_table(runs: pd.DataFrame) -> pd.DataFrame:
    return seed_summary(runs, ["bb", "k", "method"], ["image_auroc"])


def bank_minus_probe(runs: pd.DataFrame) -> pd.DataFrame:
    """Paired image AUROC difference, top-10 % bank minus linear probe, per backbone and k."""
    wide = runs.pivot_table(
        index=["bb", "k", "category", "seed"], columns="method", values="image_auroc"
    )
    diff = (wide["bank, farthest 10 %"] - wide[PROBE]).rename("diff").reset_index()
    if diff["diff"].isna().any():
        raise ValueError("a bank run has no probe run on the same split")
    return seed_summary(diff, ["bb", "k"], ["diff"])


def write_h3_probe(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    runs = h3_runs(study)
    table = h3_table(runs)
    at = table.set_index(["bb", "k", "method"])
    header = ["Backbone", "Scorer", "image AUROC, k = 1", "image AUROC, k = 5"]
    rows = []
    for bb in BACKBONE_ORDER:
        for i, (method, label) in enumerate(METHODS.items()):
            cells = [NAMES[bb] if i == 0 else "", label]
            for k in KS:
                r = at.loc[(bb, k, method)]
                cells.append(mean_std(r["image_auroc_mean"], r["image_auroc_std"], 2))
            rows.append(cells)
    diff = bank_minus_probe(runs).set_index(["bb", "k"])
    parts = [
        f"k = {k}: "
        + ", ".join(
            f"{NAMES[bb]} "
            + mean_std(
                diff.loc[(bb, k), "diff_mean"], diff.loc[(bb, k), "diff_std"], 2, True
            )
            for bb in BACKBONE_ORDER
        )
        for k in KS
    ]
    note = (
        "Image AUROC in percent. Mean ± standard deviation over 5 seeds of the mean over the "
        "15 categories; k is the number of labelled faults per defect type, each k on its own "
        "test set. The negative bank takes the top 10 % of each labelled fault's patches (those "
        "farthest from the normal bank) at its selected λ. The linear probe is class-weighted, "
        "L2-regularised logistic regression (C = 1) on one global feature per image, trained on "
        "the same labelled faults and split. Paired difference, negative bank minus linear "
        f"probe: {'; '.join(parts)}."
    )
    return write_table(out_dir, "h3_probe", table, header, rows, "llrr", note)
