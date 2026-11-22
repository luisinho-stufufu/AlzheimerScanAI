"""Load subject-level FreeSurfer MRI volumes for 3D experiments."""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")
MANIFEST_COLUMNS = {
    "participant_id",
    "session_id",
    "cdr",
    "binary_label",
    "class_name",
    "source_image_path",
    "organized_image_path",
}


@dataclass(frozen=True)
class MRIRecord:
    participant_id: str
    session_id: str
    cdr: float
    binary_label: int
    class_name: str
    source_image_path: str
    organized_image_path: str
    split: str


@dataclass(frozen=True)
class MRIVolume:
    volume: np.ndarray
    brain_mask: np.ndarray
    affine: np.ndarray
    voxel_size_mm: tuple[float, float, float]
    original_orientation: str


def load_split_records(
    split: str, project_root: Path = PROJECT_ROOT
) -> list[MRIRecord]:
    """Load and validate one subject-level manifest."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")

    manifest_path = project_root / "data/processed/binary_cdr/splits" / f"{split}.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")

    records: list[MRIRecord] = []
    seen_sessions: set[str] = set()
    subject_labels: dict[str, int] = {}
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not MANIFEST_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(f"Split manifest has missing columns: {manifest_path}")

        for line_number, row in enumerate(reader, start=2):
            participant_id = row["participant_id"]
            session_id = row["session_id"]
            if not participant_id or not session_id or session_id in seen_sessions:
                raise ValueError(
                    f"Missing participant/session ID or duplicate session in "
                    f"{manifest_path}:{line_number}."
                )
            seen_sessions.add(session_id)
            try:
                cdr = float(row["cdr"])
                binary_label = int(row["binary_label"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid clinical label in {manifest_path}:{line_number}."
                ) from exc
            if not math.isfinite(cdr) or cdr < 0:
                raise ValueError(
                    f"Missing or invalid CDR value in {manifest_path}:{line_number}."
                )
            expected_label = int(cdr > 0)
            expected_class = "cdr_gt_0" if expected_label else "cdr_0"
            if binary_label not in (0, 1) or binary_label != expected_label:
                raise ValueError(
                    f"CDR/binary label mismatch for {participant_id} in {manifest_path}."
                )
            if row["class_name"] != expected_class:
                raise ValueError(
                    f"Class name does not match CDR for {participant_id} in {manifest_path}."
                )
            previous_label = subject_labels.setdefault(participant_id, binary_label)
            if previous_label != binary_label:
                raise ValueError(
                    f"Subject {participant_id} has inconsistent labels in {manifest_path}."
                )
            records.append(
                MRIRecord(
                    participant_id=participant_id,
                    session_id=session_id,
                    cdr=cdr,
                    binary_label=binary_label,
                    class_name=row["class_name"],
                    source_image_path=row["source_image_path"],
                    organized_image_path=row["organized_image_path"],
                    split=split,
                )
            )
    return records


def validate_subject_splits(
    records_by_split: dict[str, list[MRIRecord]],
) -> None:
    """Reject repeated subject IDs or visits assigned to different splits."""
    subject_splits: dict[str, str] = {}
    for split, records in records_by_split.items():
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")
        for record in records:
            if record.split != split:
                raise ValueError(
                    f"Record for {record.participant_id} declares split {record.split!r}, "
                    f"but was loaded under {split!r}."
                )
            session_subject = re.sub(r"_MR\d+$", "", record.session_id)
            if session_subject != record.participant_id:
                raise ValueError(
                    f"Session {record.session_id!r} does not match participant "
                    f"{record.participant_id!r}."
                )
            previous_split = subject_splits.setdefault(record.participant_id, split)
            if previous_split != split:
                raise ValueError(
                    f"Subject {record.participant_id} occurs in both "
                    f"{previous_split} and {split}."
                )


def load_mri_pair(t1_path: Path, mask_path: Path | None = None) -> MRIVolume:
    """Load a canonical T1 volume and its aligned FreeSurfer brain mask."""
    if mask_path is None:
        mask_path = t1_path.with_name("brainmask.mgz")
    for path in (t1_path, mask_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required MRI volume is missing: {path}")

    original_image = nib.load(str(t1_path))
    original_orientation = "".join(nib.aff2axcodes(original_image.affine))
    image = nib.as_closest_canonical(original_image)
    mask_image = nib.as_closest_canonical(nib.load(str(mask_path)))
    if image.shape != mask_image.shape or not np.allclose(
        image.affine, mask_image.affine, atol=1e-4
    ):
        raise ValueError(
            f"T1 and brain mask do not share a voxel grid: {t1_path} and {mask_path}"
        )
    if len(image.shape) != 3 or any(size <= 0 for size in image.shape):
        raise ValueError(f"Expected a non-empty 3D T1 volume, got {image.shape}: {t1_path}")

    volume = np.asarray(image.dataobj, dtype=np.float32)
    mask_values = np.asarray(mask_image.dataobj, dtype=np.float32)
    if not np.all(np.isfinite(volume)):
        raise ValueError(f"T1 volume contains non-finite values: {t1_path}")
    brain_mask = np.isfinite(mask_values) & (mask_values > 0)
    if not np.any(brain_mask):
        raise ValueError(f"Brain mask contains no positive finite voxels: {mask_path}")

    voxel_size = tuple(float(value) for value in image.header.get_zooms()[:3])
    return MRIVolume(
        volume=volume,
        brain_mask=brain_mask,
        affine=np.asarray(image.affine, dtype=np.float64),
        voxel_size_mm=voxel_size,
        original_orientation=original_orientation,
    )
