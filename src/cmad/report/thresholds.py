"""What a deployed detector does at the threshold tau_val, the largest validation-normal score.

The threshold table gives recall and false-alarm rate at five labelled faults per defect type
for one-class scoring, the negative bank (pixel masks) at its selected lambda and at lambda = 1
in normalised units, and the linear probe; the same runs as the other result tables.

The validation/test check asks whether the validation normals (taken from the training set)
look like the test normals to one-class scoring with the full normal bank: the AUROC between
the two groups (test normals positive), against its standard deviation when both come from the
same distribution. If they do, a test normal exceeds the largest of n validation scores with
probability 1/(n + 1) on average over validation draws; the realised rate is set beside it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cmad.report.few_abnormal import paired_runs
from cmad.report.lambda_curves import lambda_runs, rule_runs
from cmad.report.probes import HEADLINE, PROBE_C, _probe_name, few_methods
from cmad.report.runs import BACKBONE_ORDER, seed_summary
from cmad.report.tables import _latex_cell, markdown, mean_std, write_table

NAMES = {"S": "ViT-S/14", "B": "ViT-B/14", "WRN": "WRN-50-2"}
K = 5
ROWS = {
    "one_class": "One-class scoring",
    "selected": "Negative bank, selected λ",
    "fixed": "Negative bank, λ = 1",
    "probe": "Linear probe",
}
Z_SHIFT = 2.0
INCONCLUSIVE = "toothbrush"  # 6 validation and 9 test normals: too few to decide
_KEYS = ["bb", "category", "seed"]


def threshold_runs(study: pd.DataFrame) -> pd.DataFrame:
    """One row per backbone, category, seed and row of the table: recall and false-alarm rate
    at tau_val, in percent, at k = 5."""
    pairs = paired_runs(study)
    pairs = pairs[pairs["k"] == K].assign(bb=lambda d: d["bb"].astype(str))
    parts = [
        pairs[_KEYS].assign(
            row=name,
            recall=pairs[f"{prefix}_recall_at_tau_val"],
            fpr=pairs[f"{prefix}_fpr_at_tau_val"],
        )
        for name, prefix in (("one_class", "knn"), ("selected", "neg"))
    ]
    curves = lambda_runs(study, "gt_mask", "val_median")
    fixed = rule_runs(curves[curves["k"] == K], fixed=1.0)
    fixed = fixed[fixed["rule"] == "fixed_1"].assign(bb=lambda d: d["bb"].astype(str))
    parts.append(
        fixed[_KEYS].assign(row="fixed", recall=fixed["recall"], fpr=fixed["fpr"])
    )
    probe = few_methods(study, ks=(K,))
    probe = probe[
        (probe["k"] == K) & (probe["method"] == _probe_name(HEADLINE, PROBE_C, False))
    ].assign(bb=lambda d: d["bb"].astype(str))
    parts.append(
        probe[_KEYS].assign(
            row="probe", recall=probe["recall_at_tau_val"], fpr=probe["fpr_at_tau_val"]
        )
    )
    return pd.concat(parts, ignore_index=True)


def threshold_table(runs: pd.DataFrame) -> pd.DataFrame:
    return seed_summary(runs, ["bb", "row"], ["recall", "fpr"])


def missed_removed(runs: pd.DataFrame) -> pd.DataFrame:
    """Per backbone and bank row: the change in missed faults (100 - recall) relative to
    one-class scoring, in percent, from the means over seeds and categories."""
    mean = runs.groupby(["bb", "row"])["recall"].mean()
    rows = []
    for bb in BACKBONE_ORDER:
        missed = 100.0 - mean.loc[(bb, "one_class")]
        for row in ("selected", "fixed"):
            change = (100.0 - mean.loc[(bb, row)]) / missed - 1.0
            rows.append({"bb": bb, "row": row, "change": 100.0 * change})
    return pd.DataFrame(rows)


def write_thresholds(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    runs = threshold_runs(study)
    table = threshold_table(runs)
    checked = valtest_table(valtest_runs(study))
    kept = unshifted(checked)
    stable = runs.merge(kept, on=["bb", "category"])
    calm = seed_summary(stable, ["bb", "row"], ["fpr"]).rename(
        columns={"fpr_mean": "fpr_unshifted_mean", "fpr_std": "fpr_unshifted_std"}
    )
    table = table.merge(
        calm[["bb", "row", "fpr_unshifted_mean", "fpr_unshifted_std"]], on=["bb", "row"]
    )
    at = table.set_index(["bb", "row"])
    header = [
        "Backbone",
        "Scorer",
        "recall at τ_val",
        "false-alarm rate at τ_val",
        "false-alarm rate, categories without a shift",
    ]
    rows = []
    for bb in BACKBONE_ORDER:
        for i, (row, label) in enumerate(ROWS.items()):
            r = at.loc[(bb, row)]
            rows.append(
                [
                    NAMES[bb] if i == 0 else "",
                    label,
                    mean_std(r["recall_mean"], r["recall_std"], 1),
                    mean_std(r["fpr_mean"], r["fpr_std"], 1),
                    mean_std(r["fpr_unshifted_mean"], r["fpr_unshifted_std"], 1),
                ]
            )
    change = missed_removed(runs).set_index(["bb", "row"])["change"]
    removed = "; ".join(
        f"{'selected λ' if row == 'selected' else 'λ = 1'}: "
        + ", ".join(
            f"{NAMES[bb]} " + f"{change.loc[(bb, row)]:+.0f} %".replace("-", "−")
            for bb in BACKBONE_ORDER
        )
        for row in ("selected", "fixed")
    )
    with_expected = checked.merge(kept, on=["bb", "category"])
    expected = ", ".join(
        f"{NAMES[bb]} "
        f"{with_expected.loc[with_expected['bb'] == bb, 'expected_fpr'].mean():.1f} %"
        for bb in BACKBONE_ORDER
    )
    listed = "; ".join(
        f"{NAMES[bb]} ({(kept['bb'] == bb).sum()}): "
        + ", ".join(sorted(kept.loc[kept["bb"] == bb, "category"]))
        for bb in BACKBONE_ORDER
    )
    note = (
        "Percent. Mean ± standard deviation over 5 seeds of the mean over the 15 categories, at "
        "five labelled faults per defect type. τ_val is the largest score among the validation "
        "normals, set separately for every scorer and run. Recall is over the faulty test "
        "images, the false-alarm rate over the normal test images. Negative patches from the "
        "pixel masks; λ = 1 in normalised units. Change in missed faulty images (100 − recall) "
        f"against one-class scoring: {removed}. The last column keeps only the categories "
        "whose validation and test normals do not differ (|z| ≤ 2 in the validation/test "
        "check; toothbrush, which that check cannot decide, left out); with no shift the "
        f"expected false-alarm rate 1/(n_val + 1) averaged over them is {expected}. "
        f"Categories kept: {listed}."
    )
    return write_table(out_dir, "thresholds", table, header, rows, "llrrr", note)


def unshifted(checked: pd.DataFrame) -> pd.DataFrame:
    """The (backbone, category) pairs the validation/test check does not flag: |z| at most
    `Z_SHIFT` (no shift either way), toothbrush left out as undecidable."""
    keep = (checked["z"].abs() <= Z_SHIFT) & (checked["category"] != INCONCLUSIVE)
    return checked.loc[keep, ["bb", "category"]].reset_index(drop=True)


def valtest_runs(study: pd.DataFrame) -> pd.DataFrame:
    """One row per one-class run with the full normal bank: the validation/test-normal AUROC,
    the counts, and the realised and expected false-alarm rate at the largest validation
    score."""
    runs = study[(study["family"] == "oneclass") & (study["scorer"] == "knn")]
    rows = []
    for run in runs.itertuples():
        scores = json.loads(Path(run.path).read_text())["image_scores"]
        val = np.array(scores["val"]["score"])[np.array(scores["val"]["label"]) == 0]
        test = np.array(scores["test"]["score"])[np.array(scores["test"]["label"]) == 0]
        labels = np.r_[np.zeros(len(val)), np.ones(len(test))]
        rows.append(
            {
                "bb": str(run.bb),
                "category": run.category,
                "seed": int(run.seed),
                "n_val": len(val),
                "n_test": len(test),
                "auroc": float(roc_auc_score(labels, np.r_[val, test])),
                "fpr": 100.0 * float((test > val.max()).mean()),
                "expected_fpr": 100.0 / (len(val) + 1),
            }
        )
    return pd.DataFrame(rows)


def valtest_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per backbone and category: seeds averaged, with the no-shift SD of the AUROC and z."""
    out = (
        runs.groupby(["bb", "category"])
        .agg(
            n_val=("n_val", "mean"),
            n_test=("n_test", "mean"),
            auroc=("auroc", "mean"),
            fpr=("fpr", "mean"),
            expected_fpr=("expected_fpr", "mean"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    n_val, n_test = out["n_val"], out["n_test"]
    out["sd_no_shift"] = np.sqrt((n_val + n_test + 1) / (12.0 * n_val * n_test))
    out["z"] = (out["auroc"] - 0.5) / out["sd_no_shift"]
    order = {bb: i for i, bb in enumerate(BACKBONE_ORDER)}
    return out.sort_values(
        ["bb", "category"], key=lambda c: c.map(order) if c.name == "bb" else c
    ).reset_index(drop=True)


def _count(value: float) -> str:
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.1f}"


def valtest_latex(table: pd.DataFrame) -> str:
    """The appendix table: one row per category, n_val and the expected false-alarm rate, then
    per backbone the validation/test AUROC (a dagger when |z| > `Z_SHIFT`) and the realised
    false-alarm rate of one-class scoring, in %."""
    wide = table.set_index(["category", "bb"])
    head = " & ".join(
        rf"\multicolumn{{2}}{{c}}{{{NAMES[bb]}}}" for bb in BACKBONE_ORDER
    )
    rules = " ".join(
        rf"\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(BACKBONE_ORDER))
    )
    sub = " & ".join("AUROC & FAR (\\%)" for _ in BACKBONE_ORDER)
    body = []
    for category in sorted(table["category"].unique()):
        here = wide.loc[category]
        cells = [
            _latex_cell(category),
            _count(here["n_val"].iloc[0]),
            f"{here['expected_fpr'].iloc[0]:.1f}",
        ]
        for bb in BACKBONE_ORDER:
            r = here.loc[bb]
            mark = r"$^\dagger$" if abs(r["z"]) > Z_SHIFT else ""
            cells += [f"{r['auroc']:.2f}{mark}", f"{r['fpr']:.1f}"]
        body.append(" & ".join(cells) + r" \\")
    return (
        "\n".join(
            [
                r"{\footnotesize",
                r"\begin{tabular}{lrr" + "rr" * len(BACKBONE_ORDER) + "}",
                r"\toprule",
                rf"& & & {head} \\",
                rules,
                rf"category & $n_\mathrm{{val}}$ & expected (\%) & {sub} \\",
                r"\midrule",
                *body,
                r"\bottomrule",
                r"\end{tabular}}",
            ]
        )
        + "\n"
    )


def write_valtest(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    table = valtest_table(valtest_runs(study))
    out_dir.mkdir(parents=True, exist_ok=True)
    csv, md = out_dir / "valtest.csv", out_dir / "valtest.md"
    tex = out_dir / "valtest.tex"
    tex.write_text(valtest_latex(table))
    table.to_csv(csv, index=False)
    header = [
        "backbone",
        "category",
        "n_val",
        "n_test",
        "val/test AUROC",
        "no-shift SD",
        "z",
        "false-alarm rate (%)",
        "expected (%)",
    ]
    rows = []
    for bb in BACKBONE_ORDER:
        for i, r in enumerate(table[table["bb"] == bb].itertuples()):
            rows.append(
                [
                    NAMES[bb] if i == 0 else "",
                    r.category,
                    _count(r.n_val),
                    _count(r.n_test),
                    f"{r.auroc:.2f}",
                    f"{r.sd_no_shift:.2f}",
                    f"{r.z:+.1f}".replace("-", "−"),
                    f"{r.fpr:.1f}",
                    f"{r.expected_fpr:.1f}",
                ]
            )
    lines = []
    for bb in BACKBONE_ORDER:
        here = table[table["bb"] == bb]
        up = here[here["z"] > Z_SHIFT]
        down = here[here["z"] < -Z_SHIFT]

        def names(frame: pd.DataFrame) -> str:
            if frame.empty:
                return "none"
            return ", ".join(
                f"{r.category} ({r.auroc:.2f}, z = {r.z:+.1f})".replace("-", "−")
                for r in frame.itertuples()
            )

        lines.append(
            f"- {NAMES[bb]}: mean false-alarm rate {here['fpr'].mean():.1f} % realised against "
            f"{here['expected_fpr'].mean():.1f} % expected. z above {Z_SHIFT:g} (test normals "
            f"score higher): {names(up)}. z below −{Z_SHIFT:g}: {names(down)}."
        )
    tooth = table[table["category"] == "toothbrush"]
    if not tooth.empty:
        t = tooth.iloc[0]
        lines.append(
            f"- Toothbrush: {_count(t['n_val'])} validation and {_count(t['n_test'])} test "
            f"normals give a no-shift SD of {t['sd_no_shift']:.2f}, so a shift of the size "
            "seen elsewhere can be neither detected nor ruled out: inconclusive."
        )
    note = (
        "One-class scoring with the full normal bank, seeds averaged. AUROC between the "
        "validation normals (from the training set) and the test normals, test normals "
        "positive; 0.5 means no difference. No-shift SD = √((n_val + n_test + 1) / (12 · n_val "
        "· n_test)), z = (AUROC − 0.5) / SD. The false-alarm rate is realised on the test "
        "normals at τ_val, the largest validation score; the expected rate with no shift is "
        "1/(n_val + 1), an average over validation draws, so compare means, not single "
        "categories.\n\n"
        + "\n".join(lines)
        + "\n\nIn valtest.tex (the appendix table), FAR is "
        f"the realised false-alarm rate and † marks an AUROC more than {Z_SHIFT:g} no-shift "
        "standard deviations from 0.5; toothbrush is too small to tell."
    )
    md.write_text(markdown(header, rows) + f"\n{note}\n")
    return [csv, md, tex]
