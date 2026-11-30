"""Per-category image AUROC of one-class scoring against the negative bank at a fixed lambda = 1.

Few-fault runs with five labelled faults per defect type, pixel-mask negatives, lambda in
normalised units. Both values come from the stored lambda curve of the same run (lambda = 0 is
one-class scoring), so they are paired; each is the mean over seeds.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cmad.report.lambda_curves import lambda_runs
from cmad.report.runs import BACKBONE_ORDER
from cmad.report.tables import _latex_cell, markdown

NAMES = {"S": "ViT-S/14", "B": "ViT-B/14", "WRN": "WRN-50-2"}
K = 5
LAMBDAS = {"one_class": 0.0, "neg_bank": 1.0}


def percat_table(curves: pd.DataFrame) -> pd.DataFrame:
    """One row per category and backbone: the seed-mean image AUROC at lambda 0 and 1."""
    here = curves[(curves["k"] == K) & curves["lam"].isin(LAMBDAS.values())].copy()
    here["bb"] = here["bb"].astype(str)
    wide = here.pivot_table(
        index=["bb", "category", "seed"], columns="lam", values="image_auroc"
    ).rename(columns={v: k for k, v in LAMBDAS.items()})
    return wide.groupby(["bb", "category"]).mean().reset_index()


def _rows(table: pd.DataFrame) -> list[list[str]]:
    wide = table.set_index(["category", "bb"])
    rows = []
    for category in sorted(table["category"].unique()):
        cells = [category]
        for bb in BACKBONE_ORDER:
            r = wide.loc[(category, bb)]
            cells += [f"{r['one_class']:.2f}", f"{r['neg_bank']:.2f}"]
        rows.append(cells)
    mean = ["mean"]
    for bb in BACKBONE_ORDER:
        m = table[table["bb"] == bb][["one_class", "neg_bank"]].mean()
        mean += [f"{m['one_class']:.2f}", f"{m['neg_bank']:.2f}"]
    return rows + [mean]


def percat_latex(table: pd.DataFrame) -> str:
    rows = _rows(table)
    head = " & ".join(
        rf"\multicolumn{{2}}{{c}}{{{NAMES[bb]}}}" for bb in BACKBONE_ORDER
    )
    rules = " ".join(
        rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(BACKBONE_ORDER))
    )
    sub = " & ".join(r"one-class & neg.\ bank ($\lambda = 1$)" for _ in BACKBONE_ORDER)
    body = [" & ".join(_latex_cell(c) for c in r) + r" \\" for r in rows]
    return (
        "\n".join(
            [
                r"{\footnotesize",
                r"\begin{tabular}{l" + "rr" * len(BACKBONE_ORDER) + "}",
                r"\toprule",
                rf"& {head} \\",
                rules,
                rf"category & {sub} \\",
                r"\midrule",
                *body[:-1],
                r"\midrule",
                body[-1],
                r"\bottomrule",
                r"\end{tabular}}",
            ]
        )
        + "\n"
    )


def write_percat(study: pd.DataFrame, out_dir: Path) -> list[Path]:
    table = percat_table(lambda_runs(study, "gt_mask", "val_median"))
    out_dir.mkdir(parents=True, exist_ok=True)
    csv, md, tex = (out_dir / f"percat_lambda1.{e}" for e in ("csv", "md", "tex"))
    table.to_csv(csv, index=False)
    header = ["category"] + [
        f"{NAMES[bb]} {h}"
        for bb in BACKBONE_ORDER
        for h in ("one-class scoring", "negative bank (λ = 1)")
    ]
    note = (
        "Image AUROC (%) per category, five labelled faults per defect type, pixel-mask "
        "negatives, λ in normalised units. The negative bank at λ = 1 and one-class scoring "
        "(λ = 0) come from the stored λ curve of the same runs, so they are paired. Each value "
        "is the mean over 5 seeds; the last row is the mean over categories."
    )
    md.write_text(markdown(header, _rows(table)) + f"\n{note}\n")
    tex.write_text(percat_latex(table))
    return [csv, md, tex]
