"""Anomaly maps of one faulty screw image: one-class scoring, and the negative bank built from
pixel masks and from the top 10 % of patches, each at its selected lambda.

ViT-S/14, five labelled faults per defect type, lambda in raw units: the runs behind the source
table. The seed is the one whose AUPRO difference between the two sources is closest to screw's
median over seeds. The image is a test fault of a labelled type that follows screw's AUPRO order
(pixel masks > one-class > top 10 %) on a per-image AUPRO, the median of those by the gap between
pixel masks and one-class scoring, so a typical case rather than the clearest. The three maps share one colour scale; the
defect is outlined on the image.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cmad.eval import upsample_and_blur
from cmad.eval.masks import load_masks
from cmad.report.figures import save
from cmad.report.mechanism_maps import BACKBONE, CMAP, SIGMA, _image, rebuild_run
from cmad.sweep import expand, load_experiment

CATEGORY = "screw"
SOURCES = {
    "gt_mask": ("e04_neg_bank", None, "negative bank, pixel masks"),
    "top_q": ("e04c_neg_source_s", 0.10, "negative bank, top 10 % of patches"),
}


def _runs(study: pd.DataFrame, source: str) -> pd.DataFrame:
    _, top_frac, _ = SOURCES[source]
    return study[
        (study["family"] == "few_abn")
        & (study["scorer"] == "negbank")
        & (study["k"] == 5)
        & (study["bb"].astype(str) == "S")
        & (study["category"] == CATEGORY)
        & (study["scale"] == "none")
        & (study["source"] == source)
        & (
            study["top_frac"].isna()
            if top_frac is None
            else study["top_frac"] == top_frac
        )
    ].set_index("seed")


def _overrides(source: str, seed: int) -> list[str]:
    experiment, top_frac, _ = SOURCES[source]
    (task,) = [t for t in expand(load_experiment(experiment)) if t.category == CATEGORY]
    want = {"regime.name=few_abn_k5", f"seed={seed}"}
    if top_frac is not None:
        want |= {"scorer.source=top_q", "scorer.top_frac=0.1"}
    found = [r for r in task.runs if want <= set(r)]
    found = [r for r in found if f"backbone.name={BACKBONE}" in r] or found
    (one,) = found
    return list(one)


def pick_seed(study: pd.DataFrame) -> tuple[int, dict]:
    """The seed whose AUPRO difference (pixel masks minus top 10 %) is closest to the median,
    among seeds where both sources select lambda > 0."""
    masks, top = _runs(study, "gt_mask"), _runs(study, "top_q")
    both = masks.index[
        (masks["selected_lambda"] > 0)
        & (top["selected_lambda"].reindex(masks.index) > 0)
    ]
    if both.empty:
        raise ValueError("no seed in which both sources select lambda > 0")
    diff = (masks["aupro_0.3"] - top["aupro_0.3"]).loc[both]
    seed = int((diff - diff.median()).abs().idxmin())
    return seed, {
        "aupro_diff": float(diff.loc[seed]),
        "aupro_diff_median": float(diff.median()),
        "lambda": {
            s: float(r.loc[seed, "selected_lambda"])
            for s, r in (("gt_mask", masks), ("top_q", top))
        },
        "records": {
            s: r.loc[seed, "path"] for s, r in (("gt_mask", masks), ("top_q", top))
        },
    }


def _maps(source: str, seed: int, lam: float, data_root: Path, record: dict):
    split, _, scorer, test, out = rebuild_run(
        _overrides(source, seed), CATEGORY, seed, data_root
    )
    stored = record["image_scores"]["test"]
    gap = float(
        np.abs(
            np.array(stored["curve"][f"{lam:g}"]) - out.aux["curve"][lam].numpy()
        ).max()
    )
    if gap > 5e-3:
        raise ValueError(
            f"{source} seed {seed}: rebuilt scores differ from the run by {gap}"
        )
    d_n, d_a = out.aux["d_normal"], out.aux["d_abnormal"]
    res = int(test.grid[0] * 14)
    blur = lambda m: upsample_and_blur(m, size=res, sigma=SIGMA).numpy()
    return split, blur(d_n), blur(d_n - scorer._raw(lam) * d_a), res


FPR_LIMIT = 0.3
N_THRESHOLDS = 60
ORDER = ("gt_mask", "one_class", "top_q")  # screw's order in AUPRO for ViT-S/14


def image_pro(maps: np.ndarray, masks: np.ndarray, faults: np.ndarray) -> np.ndarray:
    """A per-image AUPRO: for each defect region of an image, the share of its pixels above a
    threshold set on all normal pixels of the test set, averaged over the regions and over
    thresholds evenly spaced in normal-pixel FPR from 0 to `FPR_LIMIT`. NaN for images without
    a defect."""
    from scipy.ndimage import label

    normal = maps[~masks]
    fprs = np.linspace(0.0, FPR_LIMIT, N_THRESHOLDS + 1)[1:]
    thresholds = np.quantile(normal, 1.0 - fprs)
    out = np.full(len(maps), np.nan)
    for i in np.flatnonzero(faults):
        regions, n = label(masks[i])
        if n == 0:
            continue
        overlaps = [
            (maps[i][regions == r][:, None] > thresholds[None]).mean(axis=0)
            for r in range(1, n + 1)
        ]
        out[i] = 100.0 * float(np.mean(overlaps))
    return out


def localisation_example(study: pd.DataFrame, data_root: Path) -> dict:
    seed, info = pick_seed(study)
    records = {s: json.loads(Path(p).read_text()) for s, p in info["records"].items()}
    split, one_class, masks_map, res = _maps(
        "gt_mask", seed, info["lambda"]["gt_mask"], data_root, records["gt_mask"]
    )
    _, _, top_map, _ = _maps(
        "top_q", seed, info["lambda"]["top_q"], data_root, records["top_q"]
    )
    manifest = pd.read_parquet(data_root / "manifests" / "mvtec_ad.parquet")
    rows = manifest.set_index("image_id").loc[split.test].reset_index()
    seen = (
        rows["label"].eq(1) & rows["defect_type"].isin(split.support_abnormal)
    ).to_numpy()
    gt = load_masks(rows, data_root / "raw", res).numpy()
    pro = {
        "one_class": image_pro(one_class, gt, seen),
        "gt_mask": image_pro(masks_map, gt, seen),
        "top_q": image_pro(top_map, gt, seen),
    }
    ordered = (
        seen & (pro["gt_mask"] > pro["one_class"]) & (pro["one_class"] > pro["top_q"])
    )
    candidates = np.flatnonzero(ordered)
    if len(candidates) == 0:
        raise ValueError("no seen-type fault ranks pixel masks > one-class > top 10 %")
    gap = pro["gt_mask"] - pro["one_class"]
    chosen = candidates[np.argsort(gap[candidates])]
    i = int(chosen[len(chosen) // 2])
    lo = min(m[i].min() for m in (one_class, masks_map, top_map))
    hi = max(m[i].max() for m in (one_class, masks_map, top_map))
    return {
        "seed": seed,
        **info,
        "image_id": split.test[i],
        "defect_type": rows.loc[i, "defect_type"],
        "maps": [one_class[i], masks_map[i], top_map[i]],
        "mask": gt[i],
        "range": (lo, hi),
        "res": res,
        "pro": {k: float(v[i]) for k, v in pro.items()},
        "pro_mean": {k: float(np.nanmean(v[seen])) for k, v in pro.items()},
        "n_candidates": len(candidates),
        "n_seen": int(seen.sum()),
    }


def localisation_figure(ex: dict, data_root: Path):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 4, figsize=(6.3, 1.75), layout="constrained")
    image = _image(data_root, ex["image_id"], ex["res"])
    heads = [
        "image",
        "one-class scoring",
        f"{SOURCES['gt_mask'][2]} (λ = {ex['lambda']['gt_mask']:g})",
        f"{SOURCES['top_q'][2]} (λ = {ex['lambda']['top_q']:g})",
    ]
    axes[0].imshow(image)
    axes[0].contour(
        ex["mask"].astype(float), levels=[0.5], colors="#00e5ff", linewidths=0.6
    )
    lo, hi = ex["range"]
    for ax, m in zip(axes[1:], ex["maps"]):
        ax.imshow(image)
        ax.imshow(m, cmap=CMAP, vmin=lo, vmax=hi, alpha=0.65)
    for ax, h in zip(axes, heads):
        ax.set_xticks([]), ax.set_yticks([])
        ax.text(
            0.5,
            -0.05,
            h,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=5.5,
            wrap=True,
        )
    return figure


def write_localisation_maps(
    study: pd.DataFrame, out_dir: Path, data_root: Path
) -> list[Path]:
    if not (data_root / "features" / BACKBONE / "last_raw" / CATEGORY).exists():
        print(f"localisation_maps: no local data for {CATEGORY}: skipped")
        return []
    ex = localisation_example(study, data_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    p, pm = ex["pro"], ex["pro_mean"]
    note = (
        "ViT-S/14, screw, five labelled faults per defect type, λ in raw units (the runs behind "
        "the source table), each source at its selected λ. Anomaly maps upsampled to 448 px and "
        "blurred with a Gaussian of σ = 4 px, overlaid on the image, all three on one colour "
        "scale; the defect's pixel mask is outlined on the image.\n\n"
        f"- Run: seed {ex['seed']}. Selected λ: pixel masks {ex['lambda']['gt_mask']:g}, top 10 % "
        f"{ex['lambda']['top_q']:g}. AUPRO@0.3 of this run, pixel masks minus top 10 %: "
        f"{ex['aupro_diff']:+.2f} points; the median over the five seeds is "
        f"{ex['aupro_diff_median']:+.2f}, and this seed is the closest to it.\n"
        "- Per-image AUPRO: for each defect region, the share of its pixels above a threshold "
        "set on all normal pixels of the test set, averaged over the regions and over thresholds "
        f"up to a normal-pixel FPR of {FPR_LIMIT:g}.\n"
        f"- Image: `{ex['image_id']}` ({ex['defect_type']}, a labelled type). "
        f"{ex['n_candidates']} of the {ex['n_seen']} seen-type test faults follow screw's "
        "category order (pixel masks > one-class > top 10 %); this is the median of those by the "
        "gap between pixel masks and one-class scoring: a typical case, not the clearest.\n"
        f"- Per-image AUPRO of this image: one-class {p['one_class']:.1f}, pixel masks "
        f"{p['gt_mask']:.1f}, top 10 % {p['top_q']:.1f}. Mean over the seen-type faults: "
        f"one-class {pm['one_class']:.1f}, pixel masks {pm['gt_mask']:.1f}, top 10 % "
        f"{pm['top_q']:.1f}.\n"
    )
    md = out_dir / "localisation_maps.md"
    md.write_text(note)
    return [md, *save(localisation_figure(ex, data_root), out_dir, "localisation_maps")]
