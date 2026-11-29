"""Faults of a defect type the negative bank has never seen (one defect type held out per run).

Each run is the few-abnormal setting at 5 labelled faults per defect type, with one type given
no support. The unit of every readout is the held-out type: its test images are the unseen
subset of its own runs, and the faults whose type has support are the seen subset. The normal
test images belong to both. Types that get no support because they are too small (and so are
flagged unseen in every run of their category) are not part of any unit; they get a separate
descriptive line. Folds whose held-out type is such a type are marked and left out of the rule,
since their support is the same as without a held-out type.

The rule decides whether a fixed lambda = 1 (normalised units) can be recommended without
condition: on the unseen subset, take the paired image AUROC difference lambda = 1 minus
lambda = 0 per run, average it over the seeds of each held-out type, and over types; the
recommendation becomes conditional for a backbone where that mean is negative by more than two
standard errors over types. Lambda = 0 is plain kNN on the same images.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cmad.data.regimes import GUARD_MARGIN, LODO_SHOTS
from cmad.report.figures import (
    BACKBONE_COLOR,
    panel_title,
    panels,
    reference_line,
    save,
)
from cmad.report.runs import BACKBONE_ORDER, SEEDS, order_backbones
from cmad.report.tables import write_table

N_FOLDS = (
    68  # one per defect type of the 14 categories with more than one, mixed types aside
)
FIXED = 1.0
HARM_PT = 0.1
FLOOR_PT = -3.0  # lowest y the figure shows (reached by WRN-50-2 only)
LAM_MAX = 4.0  # largest lambda in the figure
PANEL_NAME = {"S": "ViT-S/14", "B": "ViT-B/14", "WRN": "WRN-50-2"}
RULE_SE = 2.0
SUBSETS = ("unseen", "seen")


def lodo_runs(study: pd.DataFrame, scale: str = "val_median") -> pd.DataFrame:
    """The negative-bank runs with a held-out type, checked: every fold has all seeds once, and
    there are `N_FOLDS` folds per backbone."""
    runs = study[
        (study["family"] == "lodo")
        & (study["scorer"] == "negbank")
        & (study["scale"] == scale)
    ]
    if runs.empty:
        raise ValueError("no leave-one-defect-type-out negative-bank runs")
    problems = []
    for bb, group in runs.groupby("bb", observed=True):
        seeds = group.groupby(["category", "held_out"])["seed"].apply(sorted)
        bad = [fold for fold, found in seeds.items() if found != sorted(SEEDS)]
        if len(seeds) != N_FOLDS or bad:
            problems.append(f"{bb}: {len(seeds)} folds, wrong seeds in {bad}")
    if problems:
        raise ValueError("held-out-type runs incomplete:\n  " + "\n  ".join(problems))
    return runs


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return 100.0 * roc_auc_score(labels, scores)


def subset_members(test: dict, held_out: str) -> dict[str, np.ndarray]:
    """Boolean masks over a run's test images: the held-out type ("unseen"), the types with
    support ("seen"), and the faults flagged unseen that were not held out ("too_small": too
    small to give support in any run). Normal images are in none of them."""
    labels = np.array(test["label"])
    types = np.array(test["defect_type"])
    seen = np.array([s is True for s in test["seen"]])
    return {
        "unseen": types == held_out,
        "seen": seen,
        "too_small": (labels == 1)
        & ~seen
        & (types != held_out)
        & np.array([s is False for s in test["seen"]]),
    }


def score_run(record: dict) -> list[dict]:
    """Image AUROC and recall at that lambda's threshold, per lambda and subset, of one run.
    Subsets: the held-out type ("unseen"), the types with support ("seen") and, if any, the
    types that are too small for support ("too_small"); each with all normal test images. The
    false-positive rate is over the normal images and is the same for every subset."""
    test, val = record["image_scores"]["test"], record["image_scores"]["val"]
    labels = np.array(test["label"])
    normal = labels == 0
    members = subset_members(test, record["split"]["held_out_type"])
    bank = record["neg_bank"]
    selected = float(bank["selected_lambda"] or 0.0)
    rows = []
    for lam in sorted(bank["lambdas"]):
        key = f"{lam:g}"
        scores = np.array(test["curve"][key])
        flagged = scores > np.max(val["curve"][key])
        for subset, faults in members.items():
            if not faults.any():
                continue
            keep = normal | faults
            rows.append(
                {
                    "lam": float(lam),
                    "selected": float(lam) == selected,
                    "subset": subset,
                    "n_faults": int(faults.sum()),
                    "image_auroc": _auroc(labels[keep], scores[keep]),
                    "recall": 100.0 * float(flagged[faults].mean()),
                    "fpr": 100.0 * float(flagged[normal].mean()),
                }
            )
    return rows


def lodo_curves(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per run, lambda and subset. `marked` is a fold whose held-out type is too small
    to give support anyway, so its support is the same as without a held-out type."""
    rows = []
    for run in runs.itertuples():
        record = json.loads(Path(run.path).read_text())
        n_held = sum(
            t == run.held_out for t in record["image_scores"]["test"]["defect_type"]
        )
        base = {
            "bb": str(run.bb),
            "category": run.category,
            "held_out": run.held_out,
            "seed": int(run.seed),
            "marked": n_held < LODO_SHOTS + GUARD_MARGIN,
        }
        rows += [{**base, **row} for row in score_run(record)]
    return order_backbones(pd.DataFrame(rows))


def _paired(curves: pd.DataFrame, subset: str, compare: str) -> pd.DataFrame:
    """Per run: AUROC and recall at the compared lambda (`fixed` = 1, or the run's `selected`)
    minus the same at lambda = 0, on one subset."""
    sub = curves[curves["subset"] == subset]
    keys = ["bb", "category", "held_out", "seed"]
    base = sub[sub["lam"] == 0.0].set_index(keys)
    other = sub[sub["lam"] == FIXED] if compare == "fixed" else sub[sub["selected"]]
    other = other.set_index(keys)
    out = pd.DataFrame(
        {
            "marked": base["marked"],
            "auroc_0": base["image_auroc"],
            "auroc": other["image_auroc"],
            "diff": other["image_auroc"] - base["image_auroc"],
            "recall_0": base["recall"],
            "recall": other["recall"],
            "fpr_0": base["fpr"],
            "fpr": other["fpr"],
        }
    )
    return out.reset_index()


def _summary(paired: pd.DataFrame) -> dict:
    """Mean over units (held-out types; seeds averaged first) with the standard error over
    types, and the standard error over categories (types averaged within a category first)."""
    units = paired.groupby(["category", "held_out"]).mean(numeric_only=True)
    per_category = units.groupby("category")["diff"].mean()
    n = len(units)
    mean = float(units["diff"].mean())
    se_types = float(units["diff"].std(ddof=1) / np.sqrt(n))
    se_categories = float(per_category.std(ddof=1) / np.sqrt(len(per_category)))
    worst = units["diff"].idxmin()
    return {
        "n_units": n,
        "n_categories": len(per_category),
        "mean": mean,
        "se_types": se_types,
        "se_categories": se_categories,
        "n_below": int((units["diff"] < -HARM_PT).sum()),
        "worst": float(units["diff"].min()),
        "worst_unit": f"{worst[0]} / {worst[1]}",
        "auroc_0": float(units["auroc_0"].mean()),
        "auroc": float(units["auroc"].mean()),
        "recall_0": float(units["recall_0"].mean()),
        "recall": float(units["recall"].mean()),
        "fpr_0": float(units["fpr_0"].mean()),
        "fpr": float(units["fpr"].mean()),
    }


def lodo_table(curves: pd.DataFrame) -> pd.DataFrame:
    """Per backbone, subset and comparison (fixed lambda = 1 or the selected lambda, each
    against lambda = 0): the summary over held-out types, marked folds left out. The rule
    verdict is set on the unseen subset at the fixed lambda."""
    rows = []
    for bb in curves["bb"].cat.categories:
        if bb not in set(curves["bb"]):
            continue
        for subset in SUBSETS:
            for compare in ("fixed", "selected"):
                paired = _paired(curves[curves["bb"] == bb], subset, compare)
                summary = _summary(paired[~paired["marked"]])
                verdict = ""
                if subset == "unseen" and compare == "fixed":
                    below = summary["mean"] < -RULE_SE * summary["se_types"]
                    verdict = "below kNN: conditional" if below else "not below kNN"
                rows.append(
                    {
                        "bb": bb,
                        "subset": subset,
                        "compare": compare,
                        **summary,
                        "verdict": verdict,
                    }
                )
    return order_backbones(pd.DataFrame(rows))


def too_small_table(curves: pd.DataFrame) -> pd.DataFrame:
    """Descriptive only: the types too small for support (pill_type, wood color on MVTec AD),
    over the unmarked folds of their categories, as the paired difference at lambda = 1."""
    paired = _paired(curves, "too_small", "fixed")
    paired = paired[~paired["marked"]]
    out = paired.groupby(["bb", "category"], observed=True).agg(
        n_runs=("diff", "size"), mean=("diff", "mean"), worst=("diff", "min")
    )
    return out.reset_index()


def lambda_gains(curves: pd.DataFrame) -> pd.DataFrame:
    """Per backbone, subset and lambda: the mean over held-out types of the paired image AUROC
    difference to lambda = 0 (seeds averaged per type), its standard error over types and the
    number of types. Marked folds left out."""
    curves = curves[~curves["marked"] & curves["subset"].isin(SUBSETS)]
    keys = ["bb", "category", "held_out", "seed", "subset"]
    base = curves[curves["lam"] == 0.0].set_index(keys)["image_auroc"]
    curves = curves.join(base.rename("auroc_0"), on=keys)
    curves["diff"] = curves["image_auroc"] - curves["auroc_0"]
    units = curves.groupby(
        ["bb", "subset", "lam", "category", "held_out"], observed=True
    )["diff"].mean()
    grouped = units.groupby(["bb", "subset", "lam"], observed=True)
    out = pd.DataFrame(
        {"mean": grouped.mean(), "se": grouped.sem(ddof=1), "n_types": grouped.size()}
    ).reset_index()
    out["bb"] = out["bb"].astype(str)
    return out


def lodo_figure(gains: pd.DataFrame):
    """Gain over one-class scoring against lambda (linear axis, up to `LAM_MAX`), seen types
    solid and unseen dashed, with a band of one standard error over types; one panel per
    backbone. The ViT panels show every point with its band; WRN-50-2 is cut at `FLOOR_PT`,
    as its curves fall by tens of points past lambda = 1.5."""
    gains = gains[gains["lam"] <= LAM_MAX]
    figure, axes = panels(len(BACKBONE_ORDER))
    for letter, axis, bb in zip("abc", axes, BACKBONE_ORDER, strict=True):
        here = gains[gains["bb"] == bb]
        for subset, style in (("seen", "-"), ("unseen", "--")):
            line = here[here["subset"] == subset].sort_values("lam")
            x, mean, se = line["lam"], line["mean"], line["se"]
            axis.fill_between(
                x,
                mean - se,
                mean + se,
                color=BACKBONE_COLOR[bb],
                alpha=0.18,
                linewidth=0,
            )
            axis.plot(
                x,
                mean,
                style,
                color=BACKBONE_COLOR[bb],
                marker="o",
                markersize=2.5,
                label=f"{subset} types",
            )
        reference_line(axis, 0.0)
        reference_line(axis, FIXED, vertical=True)
        low = float((here["mean"] - here["se"]).min()) - 0.1
        high = float((here["mean"] + here["se"]).max()) + 0.1
        axis.set_ylim(max(low, FLOOR_PT), high)
        axis.set_xlim(-0.15, LAM_MAX + 0.15)
        axis.set_xticks(range(int(LAM_MAX) + 1))
        panel_title(axis, letter, PANEL_NAME[bb])
        axis.set_xlabel(r"$\lambda$")
        if bb == "WRN":
            # the curves leave this panel through the bottom by lambda = 2.6; the only space
            # wide enough is the upper right, where the legend covers just the zero line
            axis.legend(
                loc="upper right",
                handlelength=1.8,
                fontsize=7,
                frameon=True,
                facecolor="white",
                edgecolor="none",
                framealpha=1.0,
            )
        else:
            axis.legend(loc="lower left")
    axes[0].set_ylabel("gain over one-class scoring (points)")
    return figure


def _pm(mean: float, se: float) -> str:
    return f"{mean:+.2f} ± {se:.2f}".replace("-", "−")


def write_lodo(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    curves = lodo_curves(lodo_runs(study))
    table = lodo_table(curves)
    header = [
        "backbone",
        "faults",
        "λ",
        "difference to λ = 0",
        "SE over categories",
        "types below kNN",
        "worst type",
        "recall (λ = 0 → λ)",
        "FPR (λ = 0 → λ)",
        "rule",
    ]
    rows = []
    for r in table.to_dict("records"):
        rows.append(
            [
                str(r["bb"])
                if r["subset"] == "unseen" and r["compare"] == "fixed"
                else "",
                r["subset"] if r["compare"] == "fixed" else "",
                "1" if r["compare"] == "fixed" else "selected",
                _pm(r["mean"], r["se_types"]),
                f"{r['se_categories']:.2f}",
                f"{r['n_below']} of {r['n_units']}",
                f"{r['worst']:+.2f} ({r['worst_unit']})".replace("-", "−", 1),
                f"{r['recall_0']:.1f} → {r['recall']:.1f}",
                f"{r['fpr_0']:.1f} → {r['fpr']:.1f}",
                r["verdict"],
            ]
        )
    note = (
        "Image AUROC in points, paired within each run against λ = 0 (plain kNN on the same "
        "images). Unit: the held-out defect type, seeds averaged first; mean ± standard error "
        "over the held-out types, and the standard error over categories beside it. 'Unseen' "
        "is the held-out type's test images, 'seen' the types with support; both with all "
        "normal test images. Folds whose held-out type is too small for support anyway are "
        "left out. Rule: λ = 1 is recommended without condition unless the unseen mean is "
        "negative by more than two standard errors over types."
    )
    paths = write_table(out_dir, "lodo_rule", table, header, rows, "lllrrrlrrl", note)
    small = too_small_table(curves)
    small.to_csv(out_dir / "lodo_too_small.csv", index=False)
    curves.to_csv(out_dir / "lodo_curves.csv", index=False)
    gains = lambda_gains(curves)
    gains.rename(columns={"bb": "backbone", "lam": "lambda"}).assign(
        backbone=lambda d: d["backbone"].map(PANEL_NAME)
    ).to_csv(out_dir / "lodo_lambda.csv", index=False)
    return [
        *paths,
        out_dir / "lodo_too_small.csv",
        out_dir / "lodo_curves.csv",
        out_dir / "lodo_lambda.csv",
        *save(lodo_figure(gains), out_dir, "lodo_lambda"),
    ]
