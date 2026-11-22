"""Conservative stochastic augmentation for 3D brain MRI tensors."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional


def augment_brain_volume(
    image: torch.Tensor,
    brain_mask: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Apply a small affine perturbation and masked intensity noise."""
    if image.ndim != 4 or image.shape[0] != 1 or brain_mask.shape != image.shape:
        raise ValueError("Expected aligned image and mask tensors shaped (1, D, H, W).")
    if not torch.isfinite(image).all() or not torch.any(brain_mask > 0):
        raise ValueError("Input image must be finite and brain mask must be non-empty.")

    def uniform(low: float, high: float) -> float:
        value = torch.rand((), generator=generator).item()
        return low + (high - low) * value

    angles = [math.radians(uniform(-5.0, 5.0)) for _ in range(3)]
    scale = uniform(0.95, 1.05)
    translations = [uniform(-0.04, 0.04) for _ in range(3)]
    ax, ay, az = angles
    rotation_x = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, math.cos(ax), -math.sin(ax)], [0.0, math.sin(ax), math.cos(ax)]]
    )
    rotation_y = torch.tensor(
        [[math.cos(ay), 0.0, math.sin(ay)], [0.0, 1.0, 0.0], [-math.sin(ay), 0.0, math.cos(ay)]]
    )
    rotation_z = torch.tensor(
        [[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]]
    )
    affine = torch.zeros((3, 4), dtype=image.dtype)
    affine[:, :3] = (rotation_z @ rotation_y @ rotation_x).to(image.dtype) * scale
    affine[:, 3] = torch.tensor(translations, dtype=image.dtype)

    input_shape = (1, 1, *image.shape[-3:])
    grid = functional.affine_grid(
        affine.unsqueeze(0), input_shape, align_corners=False
    )
    transformed_image = functional.grid_sample(
        image.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).squeeze(0)
    transformed_mask = functional.grid_sample(
        brain_mask.unsqueeze(0),
        grid,
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    ).squeeze(0)
    transformed_mask = transformed_mask > 0.5

    gain = uniform(0.9, 1.1)
    bias = uniform(-0.05, 0.05)
    noise = torch.randn(
        transformed_image.shape,
        generator=generator,
        dtype=transformed_image.dtype,
    ) * 0.03
    transformed_image = (transformed_image * gain + bias + noise) * transformed_mask
    return transformed_image.contiguous()
