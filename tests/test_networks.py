import unittest

import torch

from src.models.networks import MODEL_NAMES, create_model


class NetworkFactoryTests(unittest.TestCase):
    def test_vit3d_returns_one_raw_logit_per_volume(self) -> None:
        model = create_model("ViT3D", dropout=0.1, input_size=32)
        logits = model(torch.zeros(2, 1, 32, 32, 32))

        self.assertEqual(MODEL_NAMES, ("ResNet18", "DenseNet121", "ViT3D"))
        self.assertEqual(tuple(logits.shape), (2, 1))
        self.assertTrue(torch.isfinite(logits).all())

    def test_vit3d_rejects_input_size_not_divisible_by_patch_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "multiple of 16"):
            create_model("ViT3D", dropout=0.1, input_size=30)

    def test_model_factory_rejects_invalid_dropout(self) -> None:
        with self.assertRaisesRegex(ValueError, "dropout"):
            create_model("ViT3D", dropout=1.0, input_size=32)


if __name__ == "__main__":
    unittest.main()
