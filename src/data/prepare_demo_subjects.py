"""Create a numbered, local symlink collection for held-out Test demo subjects."""

from __future__ import annotations

import os
from pathlib import Path

from src.data.mri_volumes import MRIRecord, PROJECT_ROOT, load_split_records


DEMO_SUBJECTS_DIR = PROJECT_ROOT / "demo/subjects"


def prepare_subject_links(
    records: list[MRIRecord],
    project_root: Path,
    output_dir: Path,
) -> tuple[Path, ...]:
    if not records:
        raise ValueError("The Test split contains no subjects.")
    if any(record.split != "test" for record in records):
        raise ValueError("Only records from the held-out Test split may be staged.")

    ordered_records = sorted(records, key=lambda record: record.participant_id)
    output_dir = output_dir.absolute()
    if output_dir.is_symlink():
        raise ValueError(f"Demo subject output must not be a symlink: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Demo subject path is not a directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_directories = {
        f"subject_{index:03d}" for index in range(1, len(ordered_records) + 1)
    }
    subject_entries = tuple(output_dir.glob("subject_*"))
    if any(path.is_symlink() or not path.is_dir() for path in subject_entries):
        raise ValueError("Unexpected file or symlink found in the demo subjects directory.")
    existing_directories = {path.name for path in subject_entries}
    stale_directories = existing_directories - expected_directories
    if stale_directories:
        raise ValueError(
            "Stale subject folders exist in the demo directory; review them "
            f"before removing: {', '.join(sorted(stale_directories))}"
        )

    subject_directories = []
    for index, record in enumerate(ordered_records, start=1):
        image_source = (project_root / record.source_image_path).resolve(strict=True)
        mask_source = image_source.with_name("brainmask.mgz")
        if not image_source.is_file():
            raise FileNotFoundError(f"Test T1 volume is missing: {image_source}")
        if not mask_source.is_file():
            raise FileNotFoundError(f"Paired Test brain mask is missing: {mask_source}")
        segmentation_source = image_source.with_name("aseg.mgz")
        if not segmentation_source.is_file():
            raise FileNotFoundError(
                f"FreeSurfer aseg segmentation is missing: {segmentation_source}"
            )
        parcellation_source = image_source.with_name("aparc+aseg.mgz")

        subject_dir = output_dir / f"subject_{index:03d}"
        if subject_dir.is_symlink():
            raise ValueError(f"Demo subject folder must not be a symlink: {subject_dir}")
        subject_dir.mkdir(exist_ok=True)
        source_files = [
            ("T1.mgz", image_source),
            ("brainmask.mgz", mask_source.resolve(strict=True)),
            ("aseg.mgz", segmentation_source.resolve(strict=True)),
        ]
        if parcellation_source.is_file():
            source_files.append(
                ("aparc+aseg.mgz", parcellation_source.resolve(strict=True))
            )
        for filename, source in source_files:
            link_path = subject_dir / filename
            if link_path.is_symlink():
                if link_path.resolve(strict=True) == source:
                    continue
                raise FileExistsError(
                    f"Demo link points to a different file; refusing to replace it: "
                    f"{link_path}"
                )
            if link_path.exists():
                raise FileExistsError(
                    f"Demo subject file already exists; refusing to replace it: "
                    f"{link_path}"
                )
            link_path.symlink_to(os.path.relpath(source, start=subject_dir))
        subject_directories.append(subject_dir)
    return tuple(subject_directories)


def prepare_demo_subjects() -> tuple[Path, ...]:
    records = load_split_records("test")
    return prepare_subject_links(records, PROJECT_ROOT, DEMO_SUBJECTS_DIR)


def main() -> None:
    directories = prepare_demo_subjects()
    print(f"Prepared {len(directories)} held-out Test subjects in {DEMO_SUBJECTS_DIR}")
    for index, directory in enumerate(directories, start=1):
        print(f"Test subject #{index}: {directory.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
