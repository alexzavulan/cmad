"""Gains over one-class scoring on defect types with and without labelled examples.

Each run holds one defect type out of the support set; its test images are the unseen subset,
the other types' test images the seen subset, both with all normal test images. Every scorer is
compared with one-class scoring (lambda = 0) on the same run and subset; the unit is the held-out
type, seeds averaged first, and the spread is the standard error over types of that paired
difference. Folds whose held-out type is too small to give support anyway are left out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cmad.report.lodo import lodo_curves, lodo_runs, lodo_table
from cmad.report.probes import HEADLINE, PROBE_C, _probe_name, lodo_methods
from cmad.report.runs import BACKBONE_ORDER
from cmad.report.tables import write_table

NAMES = {"S": "ViT-S/14", "B": "ViT-B/14", "WRN": "WRN-50-2"}
PROBE = _probe_name(HEADLINE, PROBE_C, False)
METHODS = {
    "bank, λ = 1": "Negative bank, λ = 1",
    "bank, selected λ": "Negative bank, selected λ",
    PROBE: "Linear probe",
}
SUBSETS = ("seen", "unseen")
_UNIT = ["category", "held_out"]


def _pm(mean: float, se: float) -> str:
    return f"{mean:+.2f} ± {se:.2f}".replace("-", "−")


def h4_table(methods: pd.DataFrame) -> pd.DataFrame:
    """Per backbone, method and subset: mean over held-out types of the paired difference to
    one-class scoring (seeds averaged first), its standard error over types, and one-class
    scoring's own image AUROC."""
    methods = methods[~methods["marked"]]
    wide = methods.pivot_table(
        index=["bb", "subset", *_UNIT, "seed"],
        columns="method",
        values="image_auroc",
        observed=True,
    )
    rows = []
    for (bb, subset), group in wide.groupby(["bb", "subset"], observed=True):
        units = group.groupby(level=_UNIT).mean()
        for method in METHODS:
            diff = units[method] - units["kNN"]
            if diff.isna().any():
                raise ValueError(f"{bb} {subset}: {method} missing on some types")
            rows.append(
                {
                    "bb": bb,
                    "subset": subset,
                    "method": method,
                    "n_types": len(diff),
                    "mean": float(diff.mean()),
                    "se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
                    "one_class_auroc": float(units["kNN"].mean()),
                }
            )
    return pd.DataFrame(rows)


def write_h4_unseen(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    table = h4_table(lodo_methods(study))
    at = table.set_index(["bb", "method", "subset"])
    header = ["Backbone", "Scorer", "gain, seen types", "gain, unseen types"]
    rows = []
    for bb in BACKBONE_ORDER:
        for i, (method, label) in enumerate(METHODS.items()):
            rows.append(
                [NAMES[bb] if i == 0 else "", label]
                + [
                    _pm(at.loc[(bb, method, s), "mean"], at.loc[(bb, method, s), "se"])
                    for s in SUBSETS
                ]
            )
    base = ", ".join(
        f"{NAMES[bb]} {at.loc[(bb, PROBE, 'seen'), 'one_class_auroc']:.2f} / "
        f"{at.loc[(bb, PROBE, 'unseen'), 'one_class_auroc']:.2f}"
        for bb in BACKBONE_ORDER
    )
    harm = lodo_table(lodo_curves(lodo_runs(study)))
    harm = harm[harm["subset"] == "unseen"].set_index(["bb", "compare"])

    def _harm(bb: str, compare: str) -> str:
        r = harm.loc[(bb, compare)]
        text = f"{NAMES[bb]} {r['n_below']} of {r['n_units']}"
        if r["n_below"]:
            worst = f"{r['worst']:+.2f}".replace("-", "−")
            text += f" (worst {worst}, {r['worst_unit']})"
        return text

    below = "; ".join(
        f"at {'λ = 1' if compare == 'fixed' else 'the selected λ'}: "
        + ", ".join(_harm(bb, compare) for bb in BACKBONE_ORDER)
        for compare in ("fixed", "selected")
    )
    n_types = int(table["n_types"].max())
    note = (
        "Image AUROC in points: the paired difference to one-class scoring on the same run and "
        f"subset, seeds averaged per held-out type, mean ± standard error over the {n_types} "
        "held-out types. Unseen types: the held-out type's test images; seen types: the other "
        "types' test images; both with all normal test images. Five labelled faults for every "
        "other type, λ in normalised units. Folds whose held-out type is too small to give "
        "support anyway are left out. One-class scoring's own image AUROC, seen / unseen: "
        f"{base}. Unseen types more than 0.1 points below one-class scoring, {below}."
    )
    return write_table(out_dir, "h4_unseen", table, header, rows, "llrr", note)
