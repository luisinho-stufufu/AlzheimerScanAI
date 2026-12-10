"""MONAI 3D binary-classification network factory."""

from __future__ import annotations

import torch
from torch import nn
from monai.networks.nets import ViT, densenet121, resnet18


MODEL_NAMES = ("ResNet18", "DenseNet121", "ViT3D")


class ViT3DClassifier(nn.Module):
    """Small from-scratch MONAI ViT for fixed-size 3D volumes."""

    patch_size = 16

    def __init__(self, dropout: float, input_size: int) -> None:
        super().__init__()
        if input_size < self.patch_size or input_size % self.patch_size:
            raise ValueError(
                f"ViT3D input_size must be a positive multiple of {self.patch_size}."
            )
        self.backbone = ViT(
            in_channels=1,
            img_size=(input_size,) * 3,
            patch_size=(self.patch_size,) * 3,
            hidden_size=192,
            mlp_dim=384,
            num_layers=4,
            num_heads=4,
            classification=True,
            num_classes=1,
            dropout_rate=dropout,
            spatial_dims=3,
            post_activation=None,
        )

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        logits, _ = self.backbone(volume)
        return logits


def create_model(
    model_name: str,
    dropout: float,
    input_size: int = 64,
) -> nn.Module:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}; expected one of {MODEL_NAMES}.")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1).")
    if input_size <= 0:
        raise ValueError("input_size must be positive.")
    if model_name == "ViT3D":
        return ViT3DClassifier(dropout, input_size)
    if model_name == "ResNet18":
        model = resnet18(spatial_dims=3, n_input_channels=1, num_classes=1)
        classifier = model.fc
        model.fc = nn.Sequential(nn.Dropout(p=dropout), classifier)
        return model
    return densenet121(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        dropout_prob=dropout,
    )
