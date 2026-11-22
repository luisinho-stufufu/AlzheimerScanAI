"""Audit MRI geometry, masks, labels, and subject-level splits."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from src.data.mri_volumes import (
    PROJECT_ROOT,
    SPLITS,
    load_mri_pair,
    load_split_records,
    validate_subject_splits,
)


def audit_dataset(project_root: Path, output_dir: Path) -> dict[str, Any]:
    """Audit every manifest volume and write local CSV and JSON reports."""
    records_by_split = {
        split: load_split_records(split, project_root=project_root) for split in SPLITS
    }
    validate_subject_splits(records_by_split)

    report_rows: list[dict[str, Any]] = []
    for split, records in records_by_split.items():
        for record in records:
            t1_path = project_root / record.source_image_path
            mask_path = t1_path.with_name("brainmask.mgz")
            organized_path = project_root / record.organized_image_path
            report: dict[str, Any] = {
                "participant_id": record.participant_id,
                "session_id": record.session_id,
                "split": split,
                "cdr": record.cdr,
                "binary_label": record.binary_label,
                "class_name": record.class_name,
                "source_image_path": record.source_image_path,
                "mask_path": str(mask_path.relative_to(project_root)),
                "status": "ok",
                "error": "",
            }
            try:
                if not organized_path.is_file():
                    raise FileNotFoundError(f"Organized image link is missing: {organized_path}")
                if organized_path.resolve() != t1_path.resolve():
                    raise ValueError(
                        f"Organized image link does not point to its manifest source: {organized_path}"
                    )
                mri = load_mri_pair(t1_path, mask_path)
                volume = mri.volume
                brain_values = volume[mri.brain_mask]
                report.update(
                    {
                        "original_orientation": mri.original_orientation,
                        "canonical_orientation": "".join(nib.aff2axcodes(mri.affine)),
                        "shape": "x".join(str(size) for size in volume.shape),
                        "voxel_size_mm": "x".join(
                            f"{size:.3f}" for size in mri.voxel_size_mm
                        ),
                        "finite_voxel_fraction": float(np.isfinite(volume).mean()),
                        "nonzero_voxel_fraction": float(np.count_nonzero(volume) / volume.size),
                        "brain_mask_voxel_fraction": float(mri.brain_mask.mean()),
                        "brain_intensity_mean": float(brain_values.mean(dtype=np.float64)),
                        "brain_intensity_std": float(brain_values.std(dtype=np.float64)),
                        "brain_intensity_p01": float(np.percentile(brain_values, 1)),
                        "brain_intensity_p50": float(np.percentile(brain_values, 50)),
                        "brain_intensity_p99": float(np.percentile(brain_values, 99)),
                    }
                )
            except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
                report.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            report_rows.append(report)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "3d_data_quality.csv"
    fieldnames = list(report_rows[0]) if report_rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)

    valid_rows = [row for row in report_rows if row["status"] == "ok"]
    geometry_counts = Counter(
        (row["shape"], row["voxel_size_mm"], row["canonical_orientation"])
        for row in valid_rows
    )
    summary = {
        "task": "subject-level binary CDR classification (CDR 0 vs CDR > 0)",
        "input": "FreeSurfer T1.mgz and matching brainmask.mgz",
        "normalization_applied": "none; this audit does not modify image data",
        "subjects_by_split": {
            split: len(records) for split, records in records_by_split.items()
        },
        "subjects_by_class": dict(
            Counter(record.class_name for records in records_by_split.values() for record in records)
        ),
        "subjects_audited": len(report_rows),
        "subjects_with_errors": sum(row["status"] != "ok" for row in report_rows),
        "canonical_geometry_variants": [
            {
                "shape": shape,
                "voxel_size_mm": voxel_size,
                "orientation": orientation,
                "subjects": count,
            }
            for (shape, voxel_size, orientation), count in sorted(geometry_counts.items())
        ],
        "report_csv": csv_path.name,
    }
    (output_dir / "3d_data_quality_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs/data_qc"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = audit_dataset(args.project_root, args.output_dir)
    print(json.dumps(summary, indent=2))
    if summary["subjects_with_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
