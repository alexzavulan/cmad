"""The negative bank's gain when the same labelling budget is spread unevenly over defect types.

rho is the ratio of the most to the least labelled type. Every run is scored on its category's
common test set (the images that are support at no ratio), and the gain is paired with one-class
scoring (lambda = 0) in the same run; lambda in normalised units. The note also gives the paired
change of each gain from rho = 1.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cmad.data.regimes import LONGTAIL_RATIOS
from cmad.report.longtail import _mean_sd, _paired, longtail_runs, longtail_scores
from cmad.report.runs import BACKBONE_ORDER
from cmad.report.tables import mean_std, write_table

NAMES = {"S": "ViT-S/14", "B": "ViT-B/14", "WRN": "WRN-50-2"}
ROWS = {"fixed": "Negative bank, λ = 1", "selected": "Negative bank, selected λ"}
_RUN = ["bb", "category", "seed", "rho"]


def h5_runs(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per run: one-class AUROC, realised number of faults, both gains and their
    paired change from rho = 1."""
    every = scores[scores["defect_type"] == "all"]
    knn = every[every["at"] == "knn"].set_index([*_RUN, "defect_type"])
    frame = knn[["image_auroc", "total"]].copy()
    for at in ROWS:
        frame[at] = _paired(every, at)
    frame = frame.reset_index()
    frame["bb"] = frame["bb"].astype(str)
    base = frame[frame["rho"] == 1].set_index(["bb", "category", "seed"])
    index = pd.MultiIndex.from_frame(frame[["bb", "category", "seed"]])
    for at in ROWS:
        frame[f"{at}_vs_rho1"] = frame[at] - base[at].reindex(index).to_numpy()
    return frame


def h5_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (bb, rho), sub in runs.groupby(["bb", "rho"]):
        row = {"bb": bb, "rho": int(rho), "n_categories": sub["category"].nunique()}
        for column in ("image_auroc", "total", *ROWS, *(f"{a}_vs_rho1" for a in ROWS)):
            row[f"{column}_mean"], row[f"{column}_sd"] = _mean_sd(sub, column)
        rows.append(row)
    return pd.DataFrame(rows)


def write_h5_longtail(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    table = h5_table(h5_runs(longtail_scores(longtail_runs(study))))
    at = table.set_index(["bb", "rho"])
    ratios = sorted(LONGTAIL_RATIOS)
    header = ["Backbone", "Scorer", *(f"gain, ρ = {r}" for r in ratios)]
    rows = []
    for bb in BACKBONE_ORDER:
        for i, (column, label) in enumerate(ROWS.items()):
            rows.append(
                [NAMES[bb] if i == 0 else "", label]
                + [
                    mean_std(
                        at.loc[(bb, r), f"{column}_mean"],
                        at.loc[(bb, r), f"{column}_sd"],
                        2,
                        signed=True,
                    )
                    for r in ratios
                ]
            )
    one_class = ", ".join(
        f"{NAMES[bb]} {at.loc[(bb, 1), 'image_auroc_mean']:.2f}"
        for bb in BACKBONE_ORDER
    )
    first = BACKBONE_ORDER[0]
    faults = ", ".join(
        f"{at.loc[(first, r), 'total_mean']:.1f} at ρ = {r}" for r in ratios
    )
    later = [r for r in ratios if r != 1]
    change = "; ".join(
        f"{'λ = 1' if column == 'fixed' else 'selected λ'}: "
        + ", ".join(
            f"{NAMES[bb]} "
            + " and ".join(
                mean_std(
                    at.loc[(bb, r), f"{column}_vs_rho1_mean"],
                    at.loc[(bb, r), f"{column}_vs_rho1_sd"],
                    2,
                    signed=True,
                )
                for r in later
            )
            for bb in BACKBONE_ORDER
        )
        for column in ROWS
    )
    n_categories = int(table["n_categories"].max())
    note = (
        "Image AUROC in points: the paired difference to one-class scoring (λ = 0 in the same "
        f"run), mean ± standard deviation over 5 seeds of the mean over {n_categories} "
        "categories, on each category's common test set (the images that are support at no "
        "ratio). ρ is the ratio of the most to the least labelled defect type; λ in "
        f"normalised units. One-class scoring's image AUROC: {one_class}. Realised labelled "
        f"faults per category: {faults}. Paired change of the gain from ρ = 1, at "
        f"ρ = {' and ρ = '.join(str(r) for r in later)}: {change}."
    )
    return write_table(out_dir, "h5_longtail", table, header, rows, "llrrr", note)
