import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from src.data.mri_volumes import MRIVolume
from src.data.preprocessing import PreprocessingConfig
from src.models.live_inference import (
    load_aligned_segmentation,
    load_uploaded_mri_pair,
    load_uploaded_segmentation,
    preprocess_mri_for_model,
    summarize_roi_attribution,
    structure_centered_slices,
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

    def test_segmentation_must_share_the_canonical_mri_grid(self) -> None:
        volume = np.ones((8, 8, 8), dtype=np.float32)
        mask = np.ones((8, 8, 8), dtype=bool)
        reference = MRIVolume(
            volume=volume,
            brain_mask=mask,
            affine=np.eye(4),
            voxel_size_mm=(1.0, 1.0, 1.0),
            original_orientation="RAS",
        )
        labels = np.zeros((8, 8, 8), dtype=np.int16)
        labels[2:4, 2:4, 2:4] = 17
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "aseg.nii.gz"
            nib.save(nib.Nifti1Image(labels, np.eye(4)), path)
            aligned = load_aligned_segmentation(path, reference)
            self.assertEqual(aligned.dtype, np.int32)
            self.assertEqual(int(np.count_nonzero(aligned == 17)), 8)
            uploaded = load_uploaded_segmentation(
                path.name,
                path.read_bytes(),
                reference,
            )
            np.testing.assert_array_equal(uploaded, aligned)

            shifted_affine = np.eye(4)
            shifted_affine[0, 3] = 2.0
            nib.save(nib.Nifti1Image(labels, shifted_affine), path)
            with self.assertRaisesRegex(ValueError, "not aligned"):
                load_aligned_segmentation(path, reference)

    def test_regional_summary_aggregates_known_aseg_labels(self) -> None:
        cam = np.zeros((4, 4, 4), dtype=np.float32)
        segmentation = np.zeros((4, 4, 4), dtype=np.int16)
        segmentation[0, :, :] = 17
        segmentation[1, :, :] = 53
        segmentation[2, :, :] = 18
        cam[segmentation == 17] = 0.2
        cam[segmentation == 53] = 0.4
        cam[segmentation == 18] = 0.8

        summary = summarize_roi_attribution(cam, segmentation)

        self.assertEqual(summary[0].structure, "Amygdala")
        self.assertAlmostEqual(summary[0].mean_normalized_gradcam, 0.8)
        self.assertAlmostEqual(summary[0].cam_mass_fraction, 12.8 / 22.4)
        hippocampus = next(item for item in summary if item.structure == "Hippocampus")
        self.assertEqual(hippocampus.voxel_count, 32)
        self.assertAlmostEqual(hippocampus.mean_normalized_gradcam, 0.3)
        self.assertLess(hippocampus.saliency_enrichment, 1)

    def test_entorhinal_aparc_labels_are_included_in_roi_summary(self) -> None:
        cam = np.full((4, 4, 4), 0.5, dtype=np.float32)
        segmentation = np.zeros((4, 4, 4), dtype=np.int16)
        segmentation[1, 1:3, 1:3] = 1006
        segmentation[2, 1:3, 1:3] = 2006

        summary = summarize_roi_attribution(cam, segmentation)

        entorhinal = next(item for item in summary if item.structure == "Entorhinal cortex")
        self.assertEqual(entorhinal.voxel_count, 8)
        self.assertAlmostEqual(entorhinal.cam_mass_fraction, 1)

    def test_structure_centered_slices_locate_amygdala_and_missing_labels(self) -> None:
        segmentation = np.zeros((8, 8, 8), dtype=np.int16)
        segmentation[2:4, 1:4, 4:6] = 18

        slices = structure_centered_slices(segmentation, "Amygdala")
        self.assertEqual(slices, (2, 1, 4))
        for axis, index in enumerate(slices):
            self.assertTrue(
                np.isin(np.take(segmentation, index, axis=axis), (18, 54)).any()
            )
        self.assertIsNone(
            structure_centered_slices(np.zeros_like(segmentation), "Amygdala")
        )
        with self.assertRaisesRegex(ValueError, "Unsupported anatomical structure"):
            structure_centered_slices(segmentation, "Cerebellum")


if __name__ == "__main__":
    unittest.main()
