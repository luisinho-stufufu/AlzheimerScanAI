"""Complementary 3D attribution and score-variability methods."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn


def _validate_input(
    volume: torch.Tensor,
    brain_mask: torch.Tensor,
    threshold: float,
    target_layer_name: str,
) -> None:
    if volume.ndim != 5 or volume.shape[:2] != (1, 1):
        raise ValueError("Attribution expects one MRI tensor with shape [1, 1, D, H, W].")
    if brain_mask.shape != volume.shape[-3:]:
        raise ValueError("Brain mask and MRI tensor must have the same 3D shape.")
    if not torch.isfinite(torch.tensor(threshold)) or not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be finite and lie in [0, 1].")
    if target_layer_name not in ("layer2", "layer3", "layer4"):
        raise ValueError("Target layer must be 'layer2', 'layer3', or 'layer4'.")


def _normalized_cam(
    cam: torch.Tensor,
    volume: torch.Tensor,
    brain_mask: torch.Tensor,
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    if cam.ndim != 5 or cam.shape[:2] != (1, 1):
        raise ValueError("Attribution layer must produce one 3D feature map.")
    feature_shape = tuple(int(size) for size in cam.shape[-3:])
    cam = functional.interpolate(
        cam,
        size=volume.shape[-3:],
        mode="trilinear",
        align_corners=False,
    )[0, 0]
    cam = torch.relu(cam) * brain_mask.to(device=cam.device, dtype=cam.dtype)
    maximum = cam.max()
    if not torch.isfinite(maximum) or float(maximum.detach().cpu()) <= torch.finfo(
        cam.dtype
    ).tiny:
        raise RuntimeError("Attribution has no positive saliency inside the brain mask.")
    return (cam / maximum).detach(), feature_shape


def compute_layercam(
    model: nn.Module,
    volume: torch.Tensor,
    brain_mask: torch.Tensor,
    threshold: float,
    target_layer_name: str = "layer2",
) -> tuple[torch.Tensor, float, bool, tuple[int, int, int]]:
    """Compute positive-gradient LayerCAM for the model's predicted class."""
    _validate_input(volume, brain_mask, threshold, target_layer_name)
    target_layer = getattr(model, target_layer_name, None)
    if target_layer is None:
        raise ValueError(f"Model has no LayerCAM target {target_layer_name!r}.")

    captured: dict[str, torch.Tensor] = {}

    def capture(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError("LayerCAM target layer must return a tensor.")
        output.retain_grad()
        captured["activation"] = output

    handle = target_layer.register_forward_hook(capture)
    model.zero_grad(set_to_none=True)
    try:
        logits = model(volume).reshape(-1)
        if logits.numel() != 1:
            raise ValueError("LayerCAM expects a model with one binary output logit.")
        probability = float(torch.sigmoid(logits[0]).detach().cpu())
        predicted_positive = probability >= threshold
        target_score = logits[0] if predicted_positive else -logits[0]
        target_score.backward()
        activation = captured.get("activation")
        if activation is None or activation.grad is None:
            raise RuntimeError("LayerCAM gradients were not captured.")
        weights = torch.relu(activation.grad)
        cam = torch.relu((weights * torch.relu(activation)).sum(dim=1, keepdim=True))
        normalized, feature_shape = _normalized_cam(cam, volume, brain_mask)
        return normalized, probability, predicted_positive, feature_shape
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


class _TwoClassLogits(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        logit = self.model(volume).reshape(-1)
        return torch.stack((-logit, logit), dim=1)


def compute_guided_gradcam(
    model: nn.Module,
    volume: torch.Tensor,
    brain_mask: torch.Tensor,
    threshold: float,
    target_layer_name: str = "layer2",
) -> tuple[torch.Tensor, float, bool, tuple[int, int, int]]:
    """Compute Captum Guided Grad-CAM for the predicted binary class."""
    _validate_input(volume, brain_mask, threshold, target_layer_name)
    target_layer = getattr(model, target_layer_name, None)
    if target_layer is None:
        raise ValueError(f"Model has no Guided Grad-CAM target {target_layer_name!r}.")
    try:
        from captum.attr import GuidedGradCam
    except ImportError as exc:
        raise RuntimeError(
            "Guided Grad-CAM requires the project dependency 'captum'."
        ) from exc

    captured_shape: list[tuple[int, int, int]] = []

    def capture_shape(
        _module: nn.Module, _inputs: tuple, output: torch.Tensor
    ) -> None:
        captured_shape.append(tuple(int(size) for size in output.shape[-3:]))

    handle = target_layer.register_forward_hook(capture_shape)
    try:
        with torch.no_grad():
            logits = model(volume).reshape(-1)
            if logits.numel() != 1:
                raise ValueError("Guided Grad-CAM expects one binary output logit.")
            probability = float(torch.sigmoid(logits[0]).cpu())
        predicted_positive = probability >= threshold
        model.zero_grad(set_to_none=True)
        attribution = GuidedGradCam(
            _TwoClassLogits(model),
            target_layer,
        ).attribute(volume, target=int(predicted_positive))
        normalized, _ = _normalized_cam(
            torch.relu(attribution),
            volume,
            brain_mask,
        )
        if not captured_shape:
            raise RuntimeError("Guided Grad-CAM target-layer shape was not captured.")
        return normalized, probability, predicted_positive, captured_shape[-1]
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def compute_occlusion_sensitivity(
    model: nn.Module,
    volume: torch.Tensor,
    brain_mask: torch.Tensor,
    *,
    patch_size: int = 8,
    stride: int = 8,
    batch_size: int = 2,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[torch.Tensor, float, int]:
    """Measure raw CDR>0 sigmoid-score decrease for neutralized 3D blocks."""
    if volume.ndim != 5 or volume.shape[:2] != (1, 1):
        raise ValueError("Occlusion expects one MRI tensor with shape [1, 1, D, H, W].")
    if brain_mask.shape != volume.shape[-3:]:
        raise ValueError("Brain mask and MRI tensor must have the same 3D shape.")
    if patch_size < 1 or stride < 1 or batch_size < 1:
        raise ValueError("Patch size, stride, and batch size must be positive.")
    dimensions = tuple(int(size) for size in volume.shape[-3:])
    if any(patch_size > size for size in dimensions):
        raise ValueError("Occlusion patch size cannot exceed the model input shape.")

    def starts(length: int) -> list[int]:
        values = list(range(0, length - patch_size + 1, stride))
        last = length - patch_size
        if values[-1] != last:
            values.append(last)
        return values

    windows = [
        (d, h, w)
        for d in starts(dimensions[0])
        for h in starts(dimensions[1])
        for w in starts(dimensions[2])
        if torch.any(
            brain_mask[
                d : d + patch_size,
                h : h + patch_size,
                w : w + patch_size,
            ]
        )
    ]
    if not windows:
        raise ValueError("No occlusion windows intersect the brain mask.")

    modes = {module: module.training for module in model.modules()}
    model.eval()
    try:
        with torch.no_grad():
            baseline_score = float(torch.sigmoid(model(volume).reshape(-1)[0]).cpu())
            score_map = torch.zeros(
                dimensions, dtype=volume.dtype, device=volume.device
            )
            hit_count = torch.zeros_like(score_map)
            for offset in range(0, len(windows), batch_size):
                batch_windows = windows[offset : offset + batch_size]
                occluded = volume.expand(len(batch_windows), -1, -1, -1, -1).clone()
                for batch_index, (d, h, w) in enumerate(batch_windows):
                    occluded[
                        batch_index,
                        :,
                        d : d + patch_size,
                        h : h + patch_size,
                        w : w + patch_size,
                    ] = 0.0
                scores = torch.sigmoid(model(occluded).reshape(-1))
                drops = baseline_score - scores
                for (d, h, w), drop in zip(batch_windows, drops, strict=True):
                    patch = (
                        slice(d, d + patch_size),
                        slice(h, h + patch_size),
                        slice(w, w + patch_size),
                    )
                    score_map[patch] += drop
                    hit_count[patch] += 1
                completed = min(offset + len(batch_windows), len(windows))
                if progress_callback is not None:
                    progress_callback(completed, len(windows))
            valid = hit_count > 0
            score_map[valid] /= hit_count[valid]
            score_map *= brain_mask.to(device=score_map.device, dtype=score_map.dtype)
            return score_map.detach(), baseline_score, len(windows)
    finally:
        for module, was_training in modes.items():
            module.training = was_training


def monte_carlo_dropout_scores(
    model: nn.Module,
    volume: torch.Tensor,
    *,
    samples: int = 50,
    seed: int = 2026,
) -> np.ndarray:
    """Return reproducible raw sigmoid scores with only dropout layers active."""
    if volume.ndim != 5 or volume.shape[:2] != (1, 1):
        raise ValueError("MC Dropout expects one MRI tensor with shape [1, 1, D, H, W].")
    if samples < 2:
        raise ValueError("MC Dropout requires at least two samples.")
    dropout_layers = [
        module
        for module in model.modules()
        if isinstance(module, nn.Dropout) and module.p > 0
    ]
    if not dropout_layers:
        raise ValueError("The model contains no active dropout layer.")

    modes = {module: module.training for module in model.modules()}
    devices = [volume.device] if volume.device.type == "cuda" else []
    model.eval()
    try:
        for dropout in dropout_layers:
            dropout.training = True
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            scores = []
            with torch.no_grad():
                for _ in range(samples):
                    score = torch.sigmoid(model(volume).reshape(-1)[0])
                    scores.append(float(score.cpu()))
        return np.asarray(scores, dtype=np.float64)
    finally:
        for module, was_training in modes.items():
            module.training = was_training
