"""MONAI 3D binary-classification network factory."""

from __future__ import annotations

import torch.nn as nn
from monai.networks.nets import densenet121, resnet18


MODEL_NAMES = ("ResNet18", "DenseNet121")


def create_model(model_name: str, dropout: float) -> nn.Module:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}; expected one of {MODEL_NAMES}.")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1).")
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
