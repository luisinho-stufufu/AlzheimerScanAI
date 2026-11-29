import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from src.data.mri_volumes import MRIVolume
from src.data.preprocessing import PreprocessingConfig
from src.models.live_inference import (
    load_uploaded_mri_pair,
    preprocess_mri_for_model,
    uploaded_image_suffix,
)


class LiveInferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.preprocessing = PreprocessingConfig(
            method="baseline",
            clip_percentiles=(1.0, 99.0),
            clip_values=None,
            brain_mean=None,
            brain_std=None,
            clahe_kernel_size=32,
            clahe_clip_limit=0.01,
            fit_split="train",
            fit_subject_count=1,
            samples_per_subject=1,
            random_seed=42,
            train_subjects_sha256="training-only",
        )

    def test_preprocessing_resizes_volume_and_preserves_zero_background(self) -> None:
        mask = np.zeros((8, 8, 8), dtype=bool)
        mask[2:6, 2:6, 2:6] = True
        volume = np.zeros((8, 8, 8), dtype=np.float32)
        volume[mask] = 2.0
        mri = MRIVolume(
            volume=volume,
            brain_mask=mask,
            affine=np.eye(4),
            voxel_size_mm=(1.0, 1.0, 1.0),
            original_orientation="RAS",
        )

        model_volume, model_mask = preprocess_mri_for_model(
            mri, self.preprocessing, input_size=4
        )

        self.assertEqual(tuple(model_volume.shape), (1, 1, 4, 4, 4))
        self.assertEqual(tuple(model_mask.shape), (4, 4, 4))
        self.assertTrue(np.all(model_volume.numpy()[0, 0][~model_mask.numpy()] == 0))
        self.assertTrue(np.isfinite(model_volume.numpy()).all())

    def test_upload_suffix_allows_only_supported_3d_volume_formats(self) -> None:
        self.assertEqual(uploaded_image_suffix("subject.T1.nii.gz"), ".nii.gz")
        self.assertEqual(uploaded_image_suffix("brainmask.mgz"), ".mgz")
        with self.assertRaisesRegex(ValueError, "MGZ or NIfTI"):
            uploaded_image_suffix("screenshot.png")

    def test_uploaded_mri_and_mask_are_loaded_as_a_validated_pair(self) -> None:
        volume = np.zeros((8, 8, 8), dtype=np.float32)
        mask = np.zeros((8, 8, 8), dtype=np.uint8)
        volume[2:6, 2:6, 2:6] = 4.0
        mask[2:6, 2:6, 2:6] = 1
        with tempfile.TemporaryDirectory() as directory:
            mri_path = Path(directory) / "t1.nii.gz"
            mask_path = Path(directory) / "mask.nii.gz"
            nib.save(nib.Nifti1Image(volume, np.eye(4)), mri_path)
            nib.save(nib.Nifti1Image(mask, np.eye(4)), mask_path)

            loaded = load_uploaded_mri_pair(
                mri_path.name,
                mri_path.read_bytes(),
                mask_path.name,
                mask_path.read_bytes(),
            )

        self.assertEqual(loaded.volume.shape, (8, 8, 8))
        self.assertEqual(int(loaded.brain_mask.sum()), int(mask.sum()))


if __name__ == "__main__":
    unittest.main()
