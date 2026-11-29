"""Data behind two explanations of the negative bank's behaviour.

How the scores move on unseen defect types: at lambda = 1 the negative bank lowers every image's
score, and an unseen type gains in AUROC only if its faults are lowered less than the normal
images they compete with. Per run, each test image's score change from lambda = 0 to lambda = 1
is divided by the standard deviation of the normal test scores at lambda = 0, and averaged per
group: seen faults (labelled types, without `combined`), unseen faults (the held-out type), all
normals, and the competing normals (normals scoring above at least one unseen fault at
lambda = 0).

Why the selection rarely switches the bank on: the share of runs whose selected lambda is 0, and
of those the share whose leave-one-fault-out folds already rank perfectly at lambda = 0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cmad.data.regimes import GUARD_MARGIN, LODO_SHOTS
from cmad.report.few_abnormal import negbank_runs
from cmad.report.lodo import lodo_runs, subset_members
from cmad.report.runs import BACKBONE_ORDER
from cmad.report.tables import markdown, write_table

NAMES = {"S": "ViT-S/14", "B": "ViT-B/14", "WRN": "WRN-50-2"}
GROUPS = {
    "seen": "seen faults",
    "unseen": "unseen faults",
    "normal": "all normals",
    "competing": "competing normals",
}
SELECTION_K = (1, 5)


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else np.nan


def mechanism_run(record: dict) -> dict:
    """Mean standardised score change per group, and the unseen-type AUROC at both lambdas."""
    test = record["image_scores"]["test"]
    labels = np.array(test["label"])
    types = np.array(test["defect_type"])
    members = subset_members(test, record["split"]["held_out_type"])
    zero = np.array(test["curve"]["0"])
    one = np.array(test["curve"]["1"])
    normal = labels == 0
    unseen = members["unseen"]
    seen = members["seen"] & (types != "combined")
    delta = (one - zero) / zero[normal].std(ddof=1)
    competing = normal & (zero > zero[unseen].min())
    keep = normal | unseen
    auroc = {
        lam: 100.0 * roc_auc_score(labels[keep], scores[keep])
        for lam, scores in (("0", zero), ("1", one))
    }
    return {
        "seen": _mean(delta[seen]),
        "unseen": _mean(delta[unseen]),
        "normal": _mean(delta[normal]),
        "competing": _mean(delta[competing]),
        "n_competing": int(competing.sum()),
        "auroc_0": auroc["0"],
        "auroc_1": auroc["1"],
    }


def mechanism_runs(study: pd.DataFrame) -> pd.DataFrame:
    """One row per held-out-type run (mask negatives, normalised lambda), marked folds left
    out; `informative` when the unseen-type AUROC is below 100 at lambda = 0 or 1."""
    rows = []
    for run in lodo_runs(study).itertuples():
        record = json.loads(Path(run.path).read_text())
        types = record["image_scores"]["test"]["defect_type"]
        if sum(t == run.held_out for t in types) < LODO_SHOTS + GUARD_MARGIN:
            continue  # held-out type too small to give support anyway
        rows.append(
            {
                "bb": str(run.bb),
                "category": run.category,
                "held_out": run.held_out,
                "seed": int(run.seed),
                **mechanism_run(record),
            }
        )
    out = pd.DataFrame(rows)
    out["informative"] = (out["auroc_0"] < 100.0) | (out["auroc_1"] < 100.0)
    out["gain"] = out["auroc_1"] - out["auroc_0"]
    out["unseen_above"] = out["unseen"] > out["competing"]
    return out


def mechanism_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per backbone, over the informative runs (unit: run): the mean change of each group, the
    share of runs whose unseen faults fall less than their competing normals, the mean
    unseen-type AUROC gain, and the number of runs. `all_*` are the group means over every
    run."""
    rows = []
    for bb in BACKBONE_ORDER:
        here = runs[runs["bb"] == bb]
        used = here[here["informative"]]
        row = {"bb": bb, "n_runs": len(used), "n_all": len(here)}
        for group in GROUPS:
            row[group] = float(used[group].mean())
            row[f"all_{group}"] = float(here[group].mean())
        row["share_above"] = 100.0 * float(used["unseen_above"].mean())
        row["gain"] = float(used["gain"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _signed(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


def write_unseen_mechanism(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    runs = mechanism_runs(study)
    table = mechanism_table(runs)
    header = [
        "Backbone",
        *(f"Δ {name}" for name in GROUPS.values()),
        "unseen faults fall less (%)",
        "unseen-type AUROC gain",
        "runs",
    ]
    rows = [
        [
            NAMES[r["bb"]],
            *(_signed(r[group]) for group in GROUPS),
            f"{r['share_above']:.0f}",
            _signed(r["gain"]),
            str(r["n_runs"]),
        ]
        for r in table.to_dict("records")
    ]
    overall = "; ".join(
        f"{NAMES[r['bb']]} ({r['n_all']} runs): "
        + ", ".join(f"{name} {_signed(r[f'all_{g}'])}" for g, name in GROUPS.items())
        for r in table.to_dict("records")
    )
    note = (
        "Held-out-type runs with pixel-mask negatives, five labelled faults for every other "
        "type, λ in normalised units; folds whose held-out type is too small to give support "
        "anyway are left out. Δ is an image's score at λ = 1 minus at λ = 0, divided by the "
        "standard deviation of the run's normal test scores at λ = 0, averaged over the group "
        "within a run and then over runs (unit: run). Seen faults: the labelled types without "
        "`combined`; unseen faults: the held-out type; competing normals: normal test images "
        "that score above at least one unseen fault at λ = 0. Only informative runs, where "
        "the unseen-type AUROC is below 100 at λ = 0 or at λ = 1. 'Unseen faults fall less': "
        "the share of those runs in which the unseen faults' mean Δ is above that of the "
        "competing normals. The gain is the unseen-type image AUROC at λ = 1 minus at λ = 0, "
        f"in points. Mean Δ over all runs: {overall}."
    )
    return write_table(
        out_dir, "unseen_mechanism", table, header, rows, "lrrrrrrr", note
    )


def selection_runs(study: pd.DataFrame) -> pd.DataFrame:
    """One row per few-fault run (mask negatives, normalised lambda) at k = 1 and 5: whether
    the selected lambda is 0, and whether the folds already rank perfectly at lambda = 0."""
    runs = negbank_runs(study, "gt_mask", "val_median")
    runs = runs[runs["k"].isin(SELECTION_K)]
    rows = []
    for run in runs.itertuples():
        bank = json.loads(Path(run.path).read_text())["neg_bank"]
        curve = (bank.get("selection_rule") or {}).get("curve") or {}
        fold_0 = curve.get("0")
        rows.append(
            {
                "bb": str(run.bb),
                "k": int(run.k),
                "category": run.category,
                "seed": int(run.seed),
                "selected_zero": float(bank["selected_lambda"] or 0.0) == 0.0,
                "has_folds": fold_0 is not None,
                "perfect_at_zero": fold_0 is not None and fold_0 >= 1.0 - 1e-9,
            }
        )
    return pd.DataFrame(rows)


def write_selection_ceiling(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    every = selection_runs(study)
    without = every[~every["has_folds"]]
    runs = every[every["has_folds"]]  # no folds: lambda = 0 by default, not by evidence
    table = (
        runs.groupby(["bb", "k"])
        .agg(
            n_runs=("seed", "size"),
            n_selected_zero=("selected_zero", "sum"),
        )
        .reset_index()
    )
    zero = runs[runs["selected_zero"]]
    perfect = zero.groupby(["bb", "k"])["perfect_at_zero"].sum().rename("n_perfect")
    table = table.merge(perfect.reset_index(), on=["bb", "k"], how="left").fillna(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv, md = out_dir / "selection_ceiling.csv", out_dir / "selection_ceiling.md"
    table.to_csv(csv, index=False)
    at = table.set_index(["bb", "k"])
    header = ["Backbone", *(f"k = {k}" for k in SELECTION_K)]
    rows = []
    for bb in BACKBONE_ORDER:
        cells = [NAMES[bb]]
        for k in SELECTION_K:
            r = at.loc[(bb, k)]
            cells.append(
                f"{int(r['n_selected_zero'])} of {int(r['n_runs'])} select λ = 0; "
                f"{int(r['n_perfect'])} of them already perfect at λ = 0"
            )
        rows.append(cells)
    left_out = ", ".join(
        f"{c} at k = {k} ({n} runs per backbone)"
        for (k, c), n in without.groupby(["k", "category"])["seed"]
        .size()
        .div(without["bb"].nunique())
        .astype(int)
        .items()
    )
    note = (
        "Few-fault runs with pixel-mask negatives, λ in normalised units, 15 categories × 5 "
        "seeds per backbone and k, less the runs whose labelled faults are too few to make "
        f"folds; they keep λ = 0 by default, without evidence: {left_out or 'none'}. "
        "'Already perfect': the leave-one-fault-out folds of the λ "
        "selection rank every held-out fault above every validation normal at λ = 0 (fold "
        "AUROC 1.0), so no λ can do better on them."
    )
    md.write_text(markdown(header, rows) + f"\n{note}\n")
    return [csv, md]
