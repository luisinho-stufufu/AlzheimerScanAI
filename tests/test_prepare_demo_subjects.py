import tempfile
import unittest
from pathlib import Path

from src.data.mri_volumes import MRIRecord
from src.data.prepare_demo_subjects import prepare_subject_links


def make_record(
    participant_id: str, image_path: str, split: str = "test"
) -> MRIRecord:
    return MRIRecord(
        participant_id=participant_id,
        session_id=f"{participant_id}_MR1",
        cdr=0.0,
        binary_label=0,
        class_name="cdr_0",
        source_image_path=image_path,
        organized_image_path=image_path,
        split=split,
    )


class PrepareDemoSubjectsTests(unittest.TestCase):
    def test_creates_stable_numbered_relative_links_without_copying_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for participant_id in ("OAS1_0002", "OAS1_0001"):
                mri_dir = root / "external" / participant_id / "mri"
                mri_dir.mkdir(parents=True)
                (mri_dir / "T1.mgz").write_bytes(b"mri")
                (mri_dir / "brainmask.mgz").write_bytes(b"mask")
                (mri_dir / "aseg.mgz").write_bytes(b"segmentation")
                (mri_dir / "aparc+aseg.mgz").write_bytes(b"parcellation")
            records = [
                make_record("OAS1_0002", "external/OAS1_0002/mri/T1.mgz"),
                make_record("OAS1_0001", "external/OAS1_0001/mri/T1.mgz"),
            ]
            output_dir = root / "demo" / "subjects"

            subject_dirs = prepare_subject_links(records, root, output_dir)

            self.assertEqual(
                [path.name for path in subject_dirs],
                ["subject_001", "subject_002"],
            )
            self.assertTrue((subject_dirs[0] / "T1.mgz").is_symlink())
            self.assertEqual(
                (subject_dirs[0] / "T1.mgz").resolve(),
                (root / "external/OAS1_0001/mri/T1.mgz").resolve(),
            )
            self.assertTrue((subject_dirs[0] / "brainmask.mgz").is_symlink())
            self.assertTrue((subject_dirs[0] / "aparc+aseg.mgz").is_symlink())
            self.assertEqual(
                prepare_subject_links(records, root, output_dir),
                subject_dirs,
            )

    def test_rejects_non_test_records_and_unrelated_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "demo" / "subjects"
            with self.assertRaisesRegex(ValueError, "held-out Test"):
                prepare_subject_links(
                    [make_record("OAS1_0001", "missing/T1.mgz", split="validation")],
                    root,
                    output_dir,
                )

            source_dir = root / "external" / "mri"
            source_dir.mkdir(parents=True)
            (source_dir / "T1.mgz").write_bytes(b"mri")
            (source_dir / "brainmask.mgz").write_bytes(b"mask")
            (source_dir / "aseg.mgz").write_bytes(b"segmentation")
            record = make_record("OAS1_0001", "external/mri/T1.mgz")
            output_dir.mkdir(parents=True)
            (output_dir / "subject_001").mkdir()
            (output_dir / "subject_001/T1.mgz").write_bytes(b"do not replace")

            with self.assertRaisesRegex(FileExistsError, "refusing to replace"):
                prepare_subject_links([record], root, output_dir)


if __name__ == "__main__":
    unittest.main()
