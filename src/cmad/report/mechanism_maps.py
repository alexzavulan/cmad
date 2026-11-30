"""Anomaly maps without and with the negative bank, one example per mechanism.

ViT-S/14, negative patches from the pixel masks, lambda in normalised units, lambda = 0 (one-class
scoring) against lambda = 1. Each example's run is rebuilt from the cached features with the
settings it was run with (same split, support and scale), and its test scores are checked
against the stored record. The maps are the patch scores upsampled and blurred as in the
evaluation (bilinear to the input resolution, Gaussian sigma = 4 px); the two maps of one
example share one colour scale, so a spot that fades really is lower.

The examples are fixed in `PANELS`, with the reason each was chosen. The figure needs the
categories' cached features and images, so the report builds it only where they are present.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import cmad.run as R
from cmad.acquire import PreprocessConfig
from cmad.data.regimes import get_split, parse_regime
from cmad.eval import coverage_to_patches, upsample_and_blur
from cmad.features import default_resolution
from cmad.report.figures import panel_title, save
from cmad.scorers import NegBankScorer
from cmad.sweep import compose_run, expand, load_experiment

BACKBONE = "dinov2_vits14"
EXPERIMENT = {"few_abn": "e04a_lambda_scale", "lodo": "e06_lodo_neg_bank"}
SIGMA = 4.0
CMAP = "inferno"


@dataclass(frozen=True)
class Panel:
    title: str
    category: str
    family: str  # "few_abn" (k = 5, every type seen) or "lodo" (one type held out)
    held_out: str | None
    seed: int
    image_id: str
    reason: str
    inset: bool = False  # show the top patch beside its nearest negative-bank patch


PANELS = [
    Panel(
        "normal, off-part spot",
        "screw",
        "lodo",
        "scratch_neck",
        2,
        "mvtec_ad/screw/test/good/014.png",
        "the competing normal with the largest top-patch d_a among background top patches "
        "(1.78): a darker corner of the background, Δ = −2.7 SD against a median normal "
        "−1.6; its pairs with unseen faults are fixed at λ = 1",
    ),
    Panel(
        "normal, mark on the part",
        "pill",
        "few_abn",
        None,
        2,
        "mvtec_ad/pill/test/good/013.png",
        "a competing normal whose top patch is on the pill (a red speck), far from the bank "
        "(d_a 1.12), Δ = −1.36 SD against a median normal −1.09; fixed at λ = 1",
    ),
    Panel(
        "seen fault: scratch_head",
        "screw",
        "few_abn",
        None,
        0,
        "mvtec_ad/screw/test/scratch_head/010.png",
        "a seen-type fault in fixed pairs whose top patch lies on the defect, very close to "
        "the bank (d_a 0.16, nearest a scratch_head patch); Δ = −0.71 SD against a median "
        "normal −1.42",
    ),
    Panel(
        "unseen fault: crack",
        "capsule",
        "lodo",
        "crack",
        1,
        "mvtec_ad/capsule/test/crack/002.png",
        "a transfer example: the unseen-type fault in fixed pairs with the nearest "
        "bank patch among the masked categories (a poke, cosine distance 0.11)",
        inset=True,
    ),
]


def _overrides(panel: Panel) -> list[str]:
    regime = "few_abn_k5" if panel.family == "few_abn" else f"lodo_{panel.held_out}"
    (task,) = [
        t
        for t in expand(load_experiment(EXPERIMENT[panel.family]))
        if t.category == panel.category
    ]
    want = {f"regime.name={regime}", f"seed={panel.seed}"}
    found = [r for r in task.runs if want <= set(r) and BACKBONE in " ".join(r)]
    if not found:  # the few-fault experiment names its backbone in the base overrides
        found = [r for r in task.runs if want <= set(r)]
    (one,) = found
    return list(one)


def rebuild_run(overrides, category: str, seed: int, data_root: Path):
    """Rebuild a negative-bank run from the cached features with the settings it was run
    with, and score its test images. Returns (split, support, scorer, test, score output)."""
    cfg = compose_run(list(overrides))
    res = int(cfg["res"] or default_resolution(BACKBONE))
    manifest = pd.read_parquet(data_root / "manifests" / f"{cfg['dataset']}.parquet")
    split = get_split(
        manifest,
        category,
        parse_regime(cfg["regime"]["name"]),
        seed,
        data_root / "splits",
    )
    factors = R._factors(cfg, res, False, split)
    layers = factors["layers"]
    pre = PreprocessConfig(res=res, resize=cfg["resize"], interpolation="bilinear")
    origin = manifest.set_index("image_id")["orig_split"]
    support_ids = [i for ids in split.support_abnormal.values() for i in ids]
    wanted = split.train_normal + split.val_normal + support_ids + split.test
    dirs = {
        o: R._shard_dirs(data_root, manifest, category, o, BACKBONE, layers, pre)
        for o in sorted(set(origin[wanted]))
    }
    gather = lambda ids: R._gather(dirs, origin, ids, layers)
    sc = factors["scorer_params"]
    scorer = NegBankScorer(
        lambdas=tuple(sc["lambdas"]),
        source=sc["source"],
        scale=sc.get("scale", "none"),
        top_frac=sc.get("top_frac", 0.10),
        k=sc["k"],
        coreset_fraction=sc["coreset_fraction"],
        coreset_proj_dim=sc["coreset_proj_dim"],
        image_agg=sc["image_agg"],
        metric=sc["metric"],
        device="cpu",
        seed=seed,
        normalize=sc.get("normalize", False),
    )
    support = R._support_inputs(
        split,
        manifest,
        dirs,
        origin,
        layers,
        None,
        cfg["dataset"],
        data_root / "raw",
        res,
        cfg["resize"],
    )
    scorer.fit(
        gather(split.train_normal),
        support=support.features,
        support_masks={t: coverage_to_patches(c) for t, c in support.coverage.items()},
        support_ids=support.ids,
    )
    scorer.fit_scale(gather(split.val_normal))
    test = gather(split.test)
    out = scorer.score(test)
    return split, support, scorer, test, out


def rebuild(panel: Panel, data_root: Path, study: pd.DataFrame) -> dict:
    """The run behind one panel: maps at lambda = 0 and 1 for its image, its top patch, and the
    top patch's nearest negative-bank patch."""
    split, support, scorer, test, out = rebuild_run(
        _overrides(panel), panel.category, panel.seed, data_root
    )
    res = int(test.grid[0] * 14)
    i = split.test.index(panel.image_id)
    d_n, d_a = out.aux["d_normal"][i], out.aux["d_abnormal"][i]
    ratio = scorer.scale_info["raw_lambda_per_unit"]
    maps = {lam: d_n - lam * ratio * d_a for lam in (0.0, 1.0)}
    top = int(d_n.flatten().argmax())
    x = scorer._stack(test)[i, top].float()
    sims = x @ scorer.neg.float().T
    j = int(sims.argmax())
    owner = scorer.neg_owner_ids[int(scorer.neg_owner[j])]
    near_type = next(t for t, ids in support.ids.items() if owner in ids)
    # the bank patch's position in its image: its rank among that image's selected patches
    rows = torch.nonzero(scorer.neg_owner == scorer.neg_owner[j]).flatten().tolist()
    selected = torch.nonzero(
        scorer.neg_selection[near_type][support.ids[near_type].index(owner)]
    ).flatten()
    near_patch = int(selected[rows.index(j)])
    stored = stored_record(panel, study)["image_scores"]["test"]
    if list(stored["image_id"]) != list(split.test):
        raise ValueError(f"{panel.image_id}: test images differ from the stored run")
    for lam in (0.0, 1.0):
        gap = float(
            np.abs(
                np.array(stored["curve"][f"{lam:g}"]) - out.aux["curve"][lam].numpy()
            ).max()
        )
        if gap > 5e-3:  # CPU against the cluster's GPU half precision is about 1e-3
            raise ValueError(
                f"{panel.image_id}: rebuilt scores differ from the run by {gap}"
            )
    blurred = {
        lam: upsample_and_blur(m[None], size=res, sigma=SIGMA)[0].numpy()
        for lam, m in maps.items()
    }
    return {
        "res": res,
        "grid": tuple(test.grid),
        "maps": blurred,
        "top": top,
        "image_score": {lam: float(out.aux["curve"][lam][i]) for lam in (0.0, 1.0)},
        "near_image": owner,
        "near_type": near_type,
        "near_patch": near_patch,
        "near_d": float(1.0 - sims[j]),
    }


def stored_record(panel: Panel, study: pd.DataFrame) -> dict:
    """The stored record of the panel's run."""
    family = "lodo" if panel.family == "lodo" else "few_abn"
    rows = study[
        (study["family"] == family)
        & (study["scorer"] == "negbank")
        & (study["source"] == "gt_mask")
        & (study["scale"] == "val_median")
        & (study["bb"].astype(str) == "S")
        & (study["category"] == panel.category)
        & (study["seed"] == panel.seed)
        & (
            (study["k"] == 5)
            if family == "few_abn"
            else (study["held_out"] == panel.held_out)
        )
    ]
    (path,) = rows["path"]
    return json.loads(Path(path).read_text())


def _image(data_root: Path, image_id: str, res: int) -> np.ndarray:
    from PIL import Image

    with Image.open(data_root / "raw" / image_id) as im:
        return np.asarray(im.convert("RGB").resize((res, res), Image.BILINEAR))


def _crop(image: np.ndarray, patch: int, grid: int, res: int) -> np.ndarray:
    cell = res // grid
    r, c = divmod(patch, grid)
    r0, c0 = (
        min(max(0, (r - 1) * cell), res - 3 * cell),
        min(max(0, (c - 1) * cell), res - 3 * cell),
    )
    return image[r0 : r0 + 3 * cell, c0 : c0 + 3 * cell]


def mechanism_figure(examples: list[tuple[Panel, dict]], data_root: Path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    figure, axes = plt.subplots(2, 6, figsize=(6.3, 2.55), layout="constrained")
    heads = ["image", "without negative bank", "with negative bank"]
    for n, (panel, ex) in enumerate(examples):
        row, col = divmod(n, 2)
        ax = axes[row, 3 * col : 3 * col + 3]
        res, grid = ex["res"], ex["grid"][0]
        image = _image(data_root, panel.image_id, res)
        lo = min(m.min() for m in ex["maps"].values())
        hi = max(m.max() for m in ex["maps"].values())
        ax[0].imshow(image)
        cell = res / grid
        r, c = divmod(ex["top"], grid)
        ax[0].add_patch(
            Rectangle(
                (c * cell, r * cell), cell, cell, fill=False, ec="#00e5ff", lw=0.9
            )
        )
        for k, lam in enumerate((0.0, 1.0)):
            ax[1 + k].imshow(image)
            ax[1 + k].imshow(ex["maps"][lam], cmap=CMAP, vmin=lo, vmax=hi, alpha=0.65)
        panel_title(ax[0], "abcd"[n], panel.title)
        ax[0].title.set_fontsize(6.5)
        ax[0].title.set_y(1.0)
        ax[0].set_title(ax[0].get_title(loc="left"), loc="left", fontsize=6.5, pad=5)
        for a, h in zip(ax, heads):
            a.text(
                0.5, -0.06, h, transform=a.transAxes, ha="center", va="top", fontsize=6
            )
        if panel.inset:
            # two small crops in the plain background above the part: the test fault's top patch and
            # its nearest negative-bank patch, each named
            near = _image(data_root, ex["near_image"], res)
            fault_type = Path(panel.image_id).parent.name
            for k, (crop, label) in enumerate(
                (
                    (_crop(image, ex["top"], grid, res), f"{fault_type} (test)"),
                    (
                        _crop(near, ex["near_patch"], grid, res),
                        f"{ex['near_type']} (bank)",
                    ),
                )
            ):
                inset = ax[0].inset_axes([0.16 + 0.44 * k, 0.76, 0.23, 0.23])
                inset.imshow(crop)
                inset.set_xticks([]), inset.set_yticks([])
                for spine in inset.spines.values():
                    spine.set_edgecolor("#00e5ff" if k == 0 else "white")
                    spine.set_linewidth(0.8)
                inset.text(
                    0.5,
                    -0.04,
                    label,
                    transform=inset.transAxes,
                    ha="center",
                    va="top",
                    fontsize=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
                )
        for a in ax:
            a.set_xticks([]), a.set_yticks([])
    return figure


def write_mechanism_maps(
    study: pd.DataFrame, out_dir: Path, data_root: Path
) -> list[Path]:
    """The figure and its note, or nothing where a category's features or images are absent."""
    for panel in PANELS:
        if (
            not (data_root / "raw" / panel.image_id).exists()
            or not (
                data_root / "features" / BACKBONE / "last_raw" / panel.category
            ).exists()
        ):
            print(f"mechanism_maps: no local data for {panel.category}: skipped")
            return []
    examples = [(panel, rebuild(panel, data_root, study)) for panel in PANELS]
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for n, (panel, ex) in enumerate(examples):
        run = (
            f"few faults, k = 5, seed {panel.seed}"
            if panel.family == "few_abn"
            else f"{panel.held_out} held out, seed {panel.seed}"
        )
        lines.append(
            f"- ({'abcd'[n]}) {panel.title}: {panel.category}, {run}, `{panel.image_id}`. "
            f"Image score {ex['image_score'][0.0]:.3f} → {ex['image_score'][1.0]:.3f}. "
            f"Chosen as {panel.reason}."
        )
    note = (
        "ViT-S/14, negative patches from the pixel masks, λ in normalised units: anomaly maps "
        "without (λ = 0, one-class scoring) and with the negative bank (λ = 1). Patch scores "
        "upsampled bilinearly to 448 px and blurred with a Gaussian of σ = 4 px, overlaid on "
        "the image; the two maps of one example share one colour scale, so no colour bar is "
        "needed. The outlined patch is the image's top patch at λ = 0. In (d) the inset shows "
        "that patch beside its nearest negative-bank patch. Each run was rebuilt from the "
        "cached features and checked against its stored scores. Panel (d) is chosen as an "
        "example of transfer: on average, unseen defects are no closer to the negative bank "
        "than harmless oddities on the part.\n\n" + "\n".join(lines)
    )
    md = out_dir / "mechanism_maps.md"
    md.write_text(note + "\n")
    return [md, *save(mechanism_figure(examples, data_root), out_dir, "mechanism_maps")]
