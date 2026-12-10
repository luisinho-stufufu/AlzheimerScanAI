import unittest

import numpy as np
import torch
from torch import nn

from src.models.explainability_3d import (
    compute_guided_gradcam,
    compute_layercam,
    compute_occlusion_sensitivity,
    monte_carlo_dropout_scores,
)


class TinyBinaryModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer2 = nn.Conv3d(1, 2, kernel_size=1, bias=False)
        self.relu2 = nn.ReLU()
        self.layer3 = nn.Conv3d(2, 2, kernel_size=1, bias=False)
        self.relu3 = nn.ReLU()
        self.layer4 = nn.Conv3d(2, 1, kernel_size=1, bias=False)
        self.relu4 = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(1, 1))

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        value = self.relu2(self.layer2(volume))
        value = self.relu3(self.layer3(value))
        value = self.relu4(self.layer4(value))
        return self.fc(self.pool(value).flatten(1))


class Explainability3DTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = TinyBinaryModel().eval()
        with torch.no_grad():
            for module in self.model.modules():
                if isinstance(module, nn.Conv3d):
                    module.weight.fill_(0.25)
                elif isinstance(module, nn.Linear):
                    module.weight.fill_(1.0)
                    module.bias.zero_()
        self.volume = torch.ones((1, 1, 8, 8, 8))
        self.mask = torch.ones((8, 8, 8), dtype=torch.bool)

    def test_layercam_returns_masked_normalized_map(self) -> None:
        cam, score, predicted, feature_shape = compute_layercam(
            self.model,
            self.volume,
            self.mask,
            threshold=0.5,
            target_layer_name="layer2",
        )

        self.assertEqual(tuple(cam.shape), (8, 8, 8))
        self.assertEqual(feature_shape, (8, 8, 8))
        self.assertTrue(torch.isfinite(cam).all())
        self.assertGreaterEqual(float(cam.min()), 0)
        self.assertLessEqual(float(cam.max()), 1)
        self.assertTrue(np.isfinite(score))
        self.assertEqual(predicted, score >= 0.5)

    def test_occlusion_sensitivity_maps_score_drops_to_blocks(self) -> None:
        score_map, baseline_score, window_count = compute_occlusion_sensitivity(
            self.model,
            self.volume,
            self.mask,
            patch_size=4,
            stride=4,
            batch_size=2,
        )

        self.assertEqual(tuple(score_map.shape), (8, 8, 8))
        self.assertEqual(window_count, 8)
        self.assertTrue(np.isfinite(baseline_score))
        self.assertTrue(torch.isfinite(score_map).all())

    def test_guided_gradcam_returns_a_finite_3d_map(self) -> None:
        cam, score, predicted, feature_shape = compute_guided_gradcam(
            self.model,
            self.volume,
            self.mask,
            threshold=0.5,
            target_layer_name="layer2",
        )

        self.assertEqual(tuple(cam.shape), (8, 8, 8))
        self.assertEqual(feature_shape, (8, 8, 8))
        self.assertTrue(torch.isfinite(cam).all())
        self.assertTrue(np.isfinite(score))
        self.assertEqual(predicted, score >= 0.5)

    def test_mc_dropout_scores_are_reproducible_and_model_mode_is_restored(self) -> None:
        self.model.eval()

        first = monte_carlo_dropout_scores(self.model, self.volume, samples=8, seed=3)
        second = monte_carlo_dropout_scores(self.model, self.volume, samples=8, seed=3)

        np.testing.assert_array_equal(first, second)
        self.assertFalse(self.model.training)
        self.assertFalse(self.model.fc[0].training)
        self.assertTrue(np.isfinite(first).all())
        self.assertTrue(np.all((first >= 0) & (first <= 1)))


if __name__ == "__main__":
    unittest.main()
