import unittest

import torch
from torch import nn

from src.data.mri_volumes import MRIRecord
from src.models.gradcam_3d import (
    central_brain_slices,
    compute_gradcam,
    measure_perturbation_stability,
    select_validation_examples,
    upsample_gradcam,
)


def record(participant_id: str, label: int) -> MRIRecord:
    return MRIRecord(
        participant_id=participant_id,
        session_id=f"{participant_id}_MR1",
        cdr=float(label),
        binary_label=label,
        class_name="cdr_gt_0" if label else "cdr_0",
        source_image_path="data/raw/example/T1.mgz",
        organized_image_path="data/processed/example/T1.mgz",
        split="validation",
    )


class Tiny3DClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer2 = nn.Conv3d(1, 2, kernel_size=1, bias=False)
        self.layer3 = nn.Conv3d(2, 2, kernel_size=1, bias=False)
        self.layer4 = nn.Conv3d(2, 2, kernel_size=1, bias=False)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.layer2.weight.fill_(1)
            self.layer3.weight.fill_(1)
            self.layer4.weight.fill_(1)
            self.fc.weight.fill_(1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.fc(
            self.pool(self.layer4(self.layer3(self.layer2(image)))).flatten(1)
        )


class GradCAMTests(unittest.TestCase):
    def test_examples_are_fixed_by_subject_id_and_class(self) -> None:
        records = [
            record("subject-z", 1),
            record("subject-b", 0),
            record("subject-a", 1),
            record("subject-a0", 0),
        ]
        examples = select_validation_examples(records)
        self.assertEqual(
            [(example.participant_id, example.binary_label) for example in examples],
            [("subject-a0", 0), ("subject-a", 1)],
        )

    def test_gradcam_returns_finite_brain_masked_volume(self) -> None:
        model = Tiny3DClassifier().eval()
        volume = torch.ones((1, 1, 8, 8, 8))
        mask = torch.zeros((8, 8, 8), dtype=torch.bool)
        mask[2:6, 2:6, 2:6] = True

        cam, score, predicted_positive, feature_shape = compute_gradcam(
            model, volume, mask, threshold=0.5, target_layer_name="layer4"
        )

        self.assertEqual(tuple(cam.shape), (8, 8, 8))
        self.assertTrue(torch.isfinite(cam).all())
        self.assertEqual(float(cam[~mask].sum()), 0.0)
        self.assertAlmostEqual(float(cam.max()), 1.0)
        self.assertGreater(score, 0.5)
        self.assertTrue(predicted_positive)
        self.assertEqual(feature_shape, (8, 8, 8))

    def test_layer3_gradcam_can_be_resampled_to_native_mri_grid(self) -> None:
        model = Tiny3DClassifier().eval()
        volume = torch.ones((1, 1, 8, 8, 8))
        mask = torch.ones((8, 8, 8), dtype=torch.bool)
        cam, _, _, feature_shape = compute_gradcam(
            model, volume, mask, threshold=0.5, target_layer_name="layer3"
        )
        native_mask = torch.zeros((16, 16, 16), dtype=torch.bool).numpy()
        native_mask[2:14, 2:14, 2:14] = True

        native_cam = upsample_gradcam(cam, (16, 16, 16), native_mask)
        self.assertEqual(feature_shape, (8, 8, 8))
        self.assertEqual(native_cam.shape, (16, 16, 16))
        self.assertTrue(torch.isfinite(torch.from_numpy(native_cam)).all())
        self.assertEqual(float(native_cam[~native_mask].sum()), 0.0)
        self.assertAlmostEqual(float(native_cam.max()), 1.0)

    def test_central_slices_are_inside_the_brain_mask(self) -> None:
        mask = torch.zeros((16, 16, 16), dtype=torch.bool).numpy()
        mask[3:13, 4:12, 2:14] = True
        slices = central_brain_slices(mask)
        self.assertTrue(mask[slices])

    def test_layer2_gradcam_and_perturbation_stability_are_reproducible(self) -> None:
        model = Tiny3DClassifier().eval()
        volume = torch.ones((1, 1, 8, 8, 8))
        mask = torch.ones((8, 8, 8), dtype=torch.bool)
        cam, _, prediction, feature_shape = compute_gradcam(
            model, volume, mask, threshold=0.5, target_layer_name="layer2"
        )
        self.assertEqual(feature_shape, (8, 8, 8))

        first = measure_perturbation_stability(
            model, volume, mask, 0.5, "layer2", cam, prediction, repeats=3, seed=7
        )
        second = measure_perturbation_stability(
            model, volume, mask, 0.5, "layer2", cam, prediction, repeats=3, seed=7
        )
        self.assertEqual(first, second)
        self.assertEqual(first["repeats"], 3)
        self.assertGreaterEqual(first["mean_cosine_similarity_to_baseline"], 0.0)
        self.assertLessEqual(first["mean_cosine_similarity_to_baseline"], 1.0)
        self.assertEqual(first["prediction_flip_rate"], 0.0)

    def test_gradcam_rejects_missing_resnet_target_layer(self) -> None:
        model = nn.Sequential(nn.Conv3d(1, 1, 1))
        volume = torch.ones((1, 1, 8, 8, 8))
        mask = torch.ones((8, 8, 8), dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "layer4"):
            compute_gradcam(
                model, volume, mask, threshold=0.5, target_layer_name="layer4"
            )
        with self.assertRaisesRegex(
            ValueError, "must be 'layer2', 'layer3', or 'layer4'"
        ):
            compute_gradcam(
                Tiny3DClassifier(),
                volume,
                mask,
                threshold=0.5,
                target_layer_name="layer1",
            )


if __name__ == "__main__":
    unittest.main()
