"""How large the defects are, in the share of an image's patches they cover.

Per category and backbone: the median, over the category's faulty test images (the whole test
set, before any labelled faults are taken out), of the share of the image's patches that its
pixel mask covers. A patch counts as covered by the same rule the mask bank uses (any
overlapping pixel), at the backbone's own patch grid and image geometry.

python -m cmad.report.defect_size --data $CMAD_DATA_ROOT --out report/generated
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from cmad.eval.masks import coverage_to_patches, mask_coverage
from cmad.report.tables import markdown

# backbone -> (image side in pixels, patch grid), as the runs were made: whole image, no crop
GEOMETRY = {"S": (448, (32, 32)), "B": (448, (32, 32)), "WRN": (224, (28, 28))}
NAMES = {"S": "ViT-S/14", "B": "ViT-B/14", "WRN": "WRN-50-2"}


def defect_sizes(manifest: pd.DataFrame, raw_root: Path) -> pd.DataFrame:
    """One row per category and backbone: the median share of patches on a defect (%), and the
    number of faulty test images it is taken over."""
    faulty = manifest[(manifest["orig_split"] == "test") & (manifest["label"] == 1)]
    rows = []
    for category, images in faulty.groupby("category"):
        for bb, (res, grid) in GEOMETRY.items():
            covered = coverage_to_patches(mask_coverage(images, raw_root, res, grid))
            share = 100.0 * covered.float().mean(dim=1)
            rows.append(
                {
                    "category": category,
                    "bb": bb,
                    "defect_size": float(share.median()),
                    "n_images": len(images),
                }
            )
    return pd.DataFrame(rows)


def write_defect_size(sizes: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv, md = out_dir / "defect_size.csv", out_dir / "defect_size.md"
    sizes.to_csv(csv, index=False)
    wide = sizes.pivot(index="category", columns="bb", values="defect_size")
    header = ["category", *(NAMES[bb] for bb in GEOMETRY)]
    rows = [
        [category, *(f"{wide.loc[category, bb]:.2f}" for bb in GEOMETRY)]
        for category in wide.index
    ]
    note = (
        "Median over the category's faulty test images of the share of the image's patches "
        "that the pixel mask covers (any overlapping pixel), in percent, at each backbone's "
        "patch grid: 32 × 32 at 448 px for the ViTs, 28 × 28 at 224 px for WRN-50-2."
    )
    md.write_text(markdown(header, rows) + f"\n{note}\n")
    return [csv, md]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m cmad.report.defect_size")
    parser.add_argument("--data", type=Path, default=os.environ.get("CMAD_DATA_ROOT"))
    parser.add_argument("--dataset", default="mvtec_ad")
    parser.add_argument("--out", type=Path, default=Path("report/generated"))
    args = parser.parse_args(argv)
    if args.data is None:
        parser.error("pass --data or set CMAD_DATA_ROOT")
    data = Path(args.data).expanduser()
    manifest = pd.read_parquet(data / "manifests" / f"{args.dataset}.parquet")
    for path in write_defect_size(defect_sizes(manifest, data / "raw"), args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
