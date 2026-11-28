"""Where the negative patches come from: pixel masks, the top 10 % of patches, or a random 10 %.

The source table gives each source's paired gain over one-class scoring at its own selected
lambda, with every category and each k on its own test set. The size figure sets the pixel
masks' lead over the top 10 % of patches, per category at five labelled faults, against how
large the category's defects are. Categories whose one-class AUROC is already at least 99.9 %
have no room for either source to gain and are drawn hollow.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from cmad.report.few_abnormal import paired_runs
from cmad.report.figures import (
    BACKBONE_COLOR,
    REFERENCE,
    panel_title,
    panels,
    reference_line,
    save,
)
from cmad.report.runs import BACKBONE_ORDER, seed_summary
from cmad.report.tables import mean_std, write_table

NAMES = {"S": "ViT-S/14", "B": "ViT-B/14", "WRN": "WRN-50-2"}
SOURCES = {
    "masks": ("gt_mask", None, "pixel masks"),
    "top": ("top_q", 0.10, "top 10 % of patches"),
    "random": ("random", 0.10, "random 10 % of patches"),
}
NO_ROOM = 99.9  # one-class AUROC (%) at or above which a category has no room to gain
LABEL_SPOTS = [((3, 2), "left"), ((3, -8), "left"), ((-3, 2), "right")]
LABEL_MIN = 0.05  # points (AUROC) below which a point with room is left unlabelled
TICKS = (0.5, 1, 2, 5, 10)
_KEYS = ["bb", "k", "category", "seed"]


def source_runs(study: pd.DataFrame) -> pd.DataFrame:
    """One row per source, backbone, k, category and seed: the image AUROC and AUPRO gains over
    one-class scoring and the share of the bank on a defect (%)."""
    parts = []
    for name, (source, top_frac, _) in SOURCES.items():
        pairs = paired_runs(study, source=source, top_frac=top_frac)
        part = pairs[_KEYS].copy()
        part["source"] = name
        part["one_class"] = pairs["knn_image_auroc"]
        part["auroc"] = pairs["neg_image_auroc"]
        part["gain"] = pairs["gain_image_auroc"]
        part["aupro_gain"] = pairs["gain_aupro_0.3"]
        part["on_defect"] = 100.0 * pairs["bank_precision"]
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["bb"] = out["bb"].astype(str)
    return out


def h2_source_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per backbone, k and source: mean and SD over seeds of the category mean."""
    return seed_summary(
        runs, ["bb", "k", "source"], ["gain", "aupro_gain", "on_defect"]
    )


def top_minus_random(runs: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """The paired image AUROC difference top 10 % minus random 10 %, per backbone."""
    at = runs[runs["k"] == k].pivot_table(
        index=["bb", "category", "seed"], columns="source", values="auroc"
    )
    diff = (at["top"] - at["random"]).rename("diff").reset_index()
    return seed_summary(diff, ["bb"], ["diff"])


def write_h2_source(runs: pd.DataFrame, out_dir: Path) -> list[Path]:
    table = h2_source_table(runs)
    at = table.set_index(["bb", "k", "source"])
    header = [
        "Backbone",
        "Source",
        "image AUROC gain, k = 1",
        "image AUROC gain, k = 5",
        "AUPRO@0.3 gain, k = 5",
        "on a defect, k = 5 (%)",
    ]
    rows = []
    for bb in BACKBONE_ORDER:
        for i, (source, (_, _, label)) in enumerate(SOURCES.items()):
            one, five = at.loc[(bb, 1, source)], at.loc[(bb, 5, source)]
            rows.append(
                [
                    NAMES[bb] if i == 0 else "",
                    label,
                    mean_std(one["gain_mean"], one["gain_std"], 2, signed=True),
                    mean_std(five["gain_mean"], five["gain_std"], 2, signed=True),
                    mean_std(
                        five["aupro_gain_mean"], five["aupro_gain_std"], 2, signed=True
                    ),
                    f"{five['on_defect_mean']:.0f}",
                ]
            )
    diff = top_minus_random(runs).set_index("bb")
    pairs = ", ".join(
        f"{NAMES[bb]} {mean_std(diff.loc[bb, 'diff_mean'], diff.loc[bb, 'diff_std'], 2, True)}"
        for bb in BACKBONE_ORDER
    )
    note = (
        "Percent. Mean ± standard deviation over 5 seeds of the mean over the 15 categories; "
        "k is the number of labelled faults per defect type, each k on its own test set. Every "
        "source is at its own selected λ, and its gains are paired differences to one-class "
        "scoring on the same split. The last column is the share of the negative bank's patches "
        "that lie on a defect (100 for pixel masks by construction). Paired difference in image "
        f"AUROC, top 10 % minus random 10 % of patches, at k = 5: {pairs}."
    )
    return write_table(out_dir, "h2_source", table, header, rows, "llrrrr", note)


def size_points(runs: pd.DataFrame, sizes: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """One row per backbone and category at k: defect size, one-class AUROC, the mask and
    top-10 % gains (seed-averaged) and the shortfall, mask gain minus top-10 % gain."""
    at = (
        runs[(runs["k"] == k) & runs["source"].isin(["masks", "top"])]
        .groupby(["bb", "category", "source"])[["one_class", "gain"]]
        .mean()
        .unstack("source")
    )
    if (at[("one_class", "masks")] - at[("one_class", "top")]).abs().max() > 1e-9:
        raise ValueError("the one-class runs differ between the two sources")
    out = pd.DataFrame(
        {
            "one_class_auroc": at[("one_class", "masks")],
            "mask_gain": at[("gain", "masks")],
            "top_gain": at[("gain", "top")],
        }
    ).reset_index()
    out["shortfall"] = out["mask_gain"] - out["top_gain"]
    sizes = sizes.assign(bb=sizes["bb"].astype(str))[["bb", "category", "defect_size"]]
    out = out.merge(sizes, on=["bb", "category"], how="left", validate="one_to_one")
    if out["defect_size"].isna().any():
        raise ValueError("a category has no defect size")
    out["no_room"] = out["one_class_auroc"] >= NO_ROOM
    columns = ["category", "bb", "defect_size", "one_class_auroc", "mask_gain"]
    return out[[*columns, "top_gain", "shortfall", "no_room"]]


def size_figure(points: pd.DataFrame):
    """Shortfall against defect size, one panel per backbone, log x-axis. Categories without
    room are hollow and grey; the others are filled, and named when their shortfall is at least
    0.05 points either way."""
    figure, axes = panels(len(BACKBONE_ORDER), sharey=True)
    for letter, axis, bb in zip("abc", axes, BACKBONE_ORDER, strict=True):
        here = points[points["bb"] == bb]
        reference_line(axis, 0.0)
        hollow, filled = here[here["no_room"]], here[~here["no_room"]]
        axis.scatter(
            hollow["defect_size"],
            hollow["shortfall"],
            s=16,
            facecolors="none",
            edgecolors=REFERENCE,
            linewidths=0.7,
        )
        axis.scatter(
            filled["defect_size"], filled["shortfall"], s=16, color=BACKBONE_COLOR[bb]
        )
        placed: list[tuple[float, float]] = []
        labelled = filled[filled["shortfall"].abs() >= LABEL_MIN]
        for row in labelled.sort_values("shortfall", ascending=False).itertuples():
            # from the highest point down: the first of a close group is labelled above right,
            # the next below right (so below the one above it), then above left
            near = sum(
                abs(np.log10(row.defect_size / x)) < 0.15
                and abs(row.shortfall - y) < 0.25
                for x, y in placed
            )
            placed.append((row.defect_size, row.shortfall))
            offset, align = LABEL_SPOTS[near % len(LABEL_SPOTS)]
            axis.annotate(
                row.category.replace("_", " "),
                (row.defect_size, row.shortfall),
                xytext=offset,
                textcoords="offset points",
                ha=align,
                fontsize=6.5,
            )
        axis.set_xscale("log")
        axis.set_xticks(TICKS, [f"{x:g}" for x in TICKS])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel("defect size (% of patches)")
        panel_title(axis, letter, NAMES[bb])
    axes[0].set_ylabel("pixel masks minus top 10 % (points)")
    low, high = points["defect_size"].min(), points["defect_size"].max()
    axes[0].set_xlim(low / 1.5, high * 1.5)
    for axis in axes[1:]:
        axis.set_xlim(axes[0].get_xlim())
    return figure


def write_h2(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    """The source table, and the size figure when `defect_size.csv` is in `out_dir`."""
    runs = source_runs(study)
    written = write_h2_source(runs, out_dir)
    sizes_path = out_dir / "defect_size.csv"
    if not sizes_path.exists():
        print(f"no {sizes_path}: size figure skipped")
        return written
    points = size_points(runs, pd.read_csv(sizes_path))
    points.to_csv(out_dir / "h2_size.csv", index=False)
    return [
        *written,
        out_dir / "h2_size.csv",
        *save(size_figure(points), out_dir, "h2_size"),
    ]
