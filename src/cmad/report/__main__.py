"""Build every table from the result files.

python -m cmad.report --runs $CMAD_DATA_ROOT/results/runs --out report/generated
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from cmad.report.claims import write_claims
from cmad.report.few_abnormal import write_few_abnormal
from cmad.report.gate import REFERENCE_DIR, build_report
from cmad.report.h1_gain import write_h1_gain
from cmad.report.h2 import write_h2
from cmad.report.h3 import write_h3_probe
from cmad.report.h4 import write_h4_unseen
from cmad.report.h5 import write_h5_longtail
from cmad.report.lambda_curves import write_lambda
from cmad.report.localisation_maps import write_localisation_maps
from cmad.report.lodo import write_lodo
from cmad.report.longtail import write_longtail
from cmad.report.mechanism import write_selection_ceiling, write_unseen_mechanism
from cmad.report.mechanism_maps import write_mechanism_maps
from cmad.report.neg_source import write_neg_source
from cmad.report.normal_only import write_normal_only
from cmad.report.percat import write_percat
from cmad.report.probes import has_probes, write_probes
from cmad.report.runs import load_records, study_runs
from cmad.report.shots import write_shots
from cmad.report.thresholds import write_thresholds, write_valtest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m cmad.report")
    parser.add_argument(
        "--runs", type=Path, default=None, help="directory of per-run JSON files"
    )
    parser.add_argument("--reference", type=Path, default=REFERENCE_DIR)
    parser.add_argument("--out", type=Path, default=Path("report/generated"))
    args = parser.parse_args(argv)

    runs_dir = args.runs
    if runs_dir is None:
        root = os.environ.get("CMAD_DATA_ROOT")
        if not root:
            parser.error("pass --runs or set CMAD_DATA_ROOT")
        runs_dir = Path(root).expanduser() / "results" / "runs"

    args.out.mkdir(parents=True, exist_ok=True)
    written = [args.out / "gate1.md"]
    written[0].write_text(build_report(runs_dir, args.reference))

    records = load_records(runs_dir)
    study = study_runs(records)
    print(f"{len(records)} result files, {len(study)} study runs")
    # the DINOv2 middle block, run in the one-class setting only
    middle = study_runs(
        records, layers={"dinov2_vits14": "8_raw", "dinov2_vitb14": "8_raw"}
    )
    written += write_normal_only(study, middle[middle["layers"] == "8_raw"], args.out)
    written += write_few_abnormal(study, args.out)
    written += write_valtest(study, args.out)
    written += write_h1_gain(study, args.out)
    written += write_selection_ceiling(study, args.out)
    written += write_neg_source(study, args.out)
    written += write_h2(study, args.out)
    written += write_shots(study, args.out)
    written += write_lambda(study, args.out)
    written += write_percat(study, args.out)
    if (study["family"] == "lodo").any():
        written += write_lodo(study, args.out)
        written += write_claims(study, args.out)
    else:
        print("no leave-one-defect-type-out runs yet: skipped")
    if study["regime"].astype(str).str.startswith("longtail_r").any():
        written += write_longtail(study, args.out)
        written += write_h5_longtail(study, args.out)
    else:
        print("no long-tail runs yet: skipped")
    if has_probes(study):
        written += write_probes(study, args.out)
        written += write_h3_probe(study, args.out)
        written += write_thresholds(study, args.out)
        if (study["family"] == "lodo").any():
            written += write_h4_unseen(study, args.out)
            written += write_unseen_mechanism(study, args.out)
            written += write_mechanism_maps(study, args.out, runs_dir.parent.parent)
            written += write_localisation_maps(study, args.out, runs_dir.parent.parent)
    else:
        print("no linear-probe runs yet: skipped")
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
