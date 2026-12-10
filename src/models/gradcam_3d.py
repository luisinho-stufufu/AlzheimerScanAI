"""Generate exploratory 3D Grad-CAM figures for fixed Validation examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from src.data.mri_volumes import PROJECT_ROOT, MRIRecord, load_mri_pair, load_split_records
from src.data.preprocessing import PreprocessingConfig
from src.data.torch_dataset import SubjectMRIDataset
from src.models.networks import create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/gradcam/final_seed44",
    )
    return parser.parse_args()


def select_validation_examples(records: list[MRIRecord]) -> list[MRIRecord]:
    """Choose one deterministic subject per binary class, independent of outputs."""
    examples = []
    for label in (0, 1):
        candidates = sorted(
            (record for record in records if record.binary_label == label),
            key=lambda record: record.participant_id,
        )
        if not candidates:
            raise ValueError(f"Validation has no subjects for binary label {label}.")
        examples.append(candidates[0])
    return examples


def compute_gradcam(
    model: nn.Module,
    volume: torch.Tensor,
    brain_mask: torch.Tensor,
    threshold: float,
    target_layer_name: str,
    attribution_target_positive: bool | None = None,
) -> tuple[torch.Tensor, float, bool, tuple[int, int, int]]:
    """Return a normalized 3D Grad-CAM for the model's predicted binary class."""
    if volume.ndim != 5 or volume.shape[:2] != (1, 1):
        raise ValueError("Grad-CAM expects one MRI tensor with shape [1, 1, D, H, W].")
    if brain_mask.shape != volume.shape[-3:]:
        raise ValueError("Brain mask and MRI tensor must have the same 3D shape.")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be finite and lie in [0, 1].")
    if target_layer_name not in ("layer2", "layer3", "layer4"):
        raise ValueError("Grad-CAM target layer must be 'layer2', 'layer3', or 'layer4'.")
    target_layer = getattr(model, target_layer_name, None)
    if target_layer is None:
        raise ValueError(
            f"Grad-CAM target layer {target_layer_name!r} is unavailable in this model."
        )

    captured: dict[str, torch.Tensor] = {}

    def capture_activation(
        _module: nn.Module, _inputs: tuple, output: torch.Tensor
    ) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError("Grad-CAM target layer must return a tensor.")
        output.retain_grad()
        captured["activation"] = output

    handle = target_layer.register_forward_hook(capture_activation)
    model.zero_grad(set_to_none=True)
    try:
        logits = model(volume).reshape(-1)
        if logits.numel() != 1:
            raise ValueError("Grad-CAM expects a model with one binary output logit.")
        probability = float(torch.sigmoid(logits[0]).detach().cpu())
        predicted_positive = probability >= threshold
        target_positive = (
            predicted_positive
            if attribution_target_positive is None
            else attribution_target_positive
        )
        score = logits[0] if target_positive else -logits[0]
        score.backward()
        activations = captured.get("activation")
        if activations is None or activations.grad is None:
            raise RuntimeError("Gradients were not captured for the Grad-CAM target layer.")

        feature_map_shape = tuple(int(size) for size in activations.shape[-3:])
        channel_weights = activations.grad.mean(dim=(2, 3, 4), keepdim=True)
        cam = torch.relu((channel_weights * activations).sum(dim=1, keepdim=True))
        cam = functional.interpolate(
            cam,
            size=volume.shape[-3:],
            mode="trilinear",
            align_corners=False,
        )[0, 0]
        cam = cam * brain_mask.to(device=cam.device, dtype=cam.dtype)
        maximum = cam.max()
        if not torch.isfinite(maximum) or float(maximum.detach().cpu()) <= torch.finfo(
            cam.dtype
        ).eps:
            raise RuntimeError("Grad-CAM has no positive attribution inside the brain mask.")
        cam = cam / maximum
        return cam.detach(), probability, predicted_positive, feature_map_shape
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def measure_perturbation_stability(
    model: nn.Module,
    volume: torch.Tensor,
    brain_mask: torch.Tensor,
    threshold: float,
    target_layer_name: str,
    baseline_cam: torch.Tensor,
    baseline_prediction: bool,
    repeats: int = 8,
    noise_std: float = 0.03,
    seed: int = 2026,
) -> dict[str, float | int | str]:
    """Compare fixed-class CAMs after small masked Gaussian input perturbations."""
    if repeats < 1:
        raise ValueError("Perturbation stability requires at least one repeat.")
    if not np.isfinite(noise_std) or noise_std <= 0:
        raise ValueError("Perturbation noise standard deviation must be finite and positive.")
    mask = brain_mask.to(device=volume.device, dtype=volume.dtype)
    if baseline_cam.shape != brain_mask.shape or not torch.any(mask):
        raise ValueError("Baseline Grad-CAM and non-empty brain mask must be aligned.")

    generator = torch.Generator(device=volume.device)
    generator.manual_seed(seed)
    similarities = []
    prediction_flips = 0
    for _ in range(repeats):
        noise = torch.randn(
            volume.shape,
            generator=generator,
            device=volume.device,
            dtype=volume.dtype,
        )
        perturbed_volume = volume + noise * noise_std * mask[None, None]
        perturbed_cam, _, predicted_positive, _ = compute_gradcam(
            model,
            perturbed_volume,
            brain_mask,
            threshold,
            target_layer_name,
            attribution_target_positive=baseline_prediction,
        )
        prediction_flips += predicted_positive != baseline_prediction
        similarities.append(
            functional.cosine_similarity(
                baseline_cam[brain_mask], perturbed_cam[brain_mask], dim=0
            )
        )

    similarity_values = torch.stack(similarities)
    return {
        "perturbation": "masked_additive_gaussian_noise",
        "noise_std": noise_std,
        "repeats": repeats,
        "seed": seed,
        "attribution_target": "baseline_predicted_class",
        "mean_cosine_similarity_to_baseline": float(similarity_values.mean().cpu()),
        "std_cosine_similarity_to_baseline": float(
            similarity_values.std(unbiased=False).cpu()
        ),
        "prediction_flip_rate": prediction_flips / repeats,
    }


def display_image(volume: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    image = np.asarray(volume, dtype=np.float32)
    mask = np.asarray(brain_mask, dtype=bool)
    if image.ndim != 3 or mask.shape != image.shape:
        raise ValueError("MRI volume and brain mask must be aligned 3D arrays.")
    values = image[mask]
    low, high = np.percentile(values, (1, 99))
    if not np.isfinite(low + high) or high <= low:
        raise ValueError("Validation MRI has no usable intensity range inside its mask.")
    scaled = np.clip((image - low) / (high - low), 0, 1)
    return np.where(mask, scaled, 0)


def upsample_gradcam(
    cam: torch.Tensor,
    output_shape: tuple[int, int, int],
    brain_mask: np.ndarray,
) -> np.ndarray:
    """Resize a model-input CAM for display on the aligned native MRI grid."""
    if cam.ndim != 3 or len(output_shape) != 3 or tuple(brain_mask.shape) != output_shape:
        raise ValueError("Grad-CAM output shape and native brain mask must be aligned.")
    resized = functional.interpolate(
        cam[None, None],
        size=output_shape,
        mode="trilinear",
        align_corners=False,
    )[0, 0]
    mask = torch.as_tensor(brain_mask, dtype=torch.bool, device=resized.device)
    resized = resized * mask
    maximum = resized.max()
    if not torch.isfinite(maximum) or float(maximum.detach().cpu()) <= torch.finfo(
        resized.dtype
    ).eps:
        raise RuntimeError("Upsampled Grad-CAM has no positive attribution in the brain mask.")
    return (resized / maximum).detach().cpu().numpy()


def central_brain_slices(brain_mask: np.ndarray) -> tuple[int, int, int]:
    if brain_mask.ndim != 3 or not brain_mask.any():
        raise ValueError("A non-empty 3D brain mask is required.")
    centers = []
    for axis in range(3):
        occupied = np.flatnonzero(brain_mask.any(axis=tuple(i for i in range(3) if i != axis)))
        centers.append(int(occupied[len(occupied) // 2]))
    return tuple(centers)


def save_figure(
    image: np.ndarray,
    cam: torch.Tensor,
    record: MRIRecord,
    probability: float,
    predicted_positive: bool,
    threshold: float,
    target_layer_name: str,
    slice_indices: tuple[int, int, int],
    output_path: Path,
) -> tuple[int, int, int]:
    heatmap = cam
    peak = tuple(int(value) for value in np.unravel_index(np.argmax(heatmap), heatmap.shape))
    x_index, y_index, z_index = slice_indices
    views = (
        ("Axial", image[:, :, z_index].T, heatmap[:, :, z_index].T),
        ("Coronal", image[:, y_index, :].T, heatmap[:, y_index, :].T),
        ("Sagittal", image[x_index, :, :].T, heatmap[x_index, :, :].T),
    )
    true_label = "CDR > 0" if record.binary_label else "CDR 0"
    predicted_label = "CDR > 0" if predicted_positive else "CDR 0"

    figure, axes = plt.subplots(1, 3, figsize=(13, 5))
    for axis, (plane, anatomy, attribution) in zip(axes, views, strict=True):
        axis.imshow(anatomy, cmap="gray", origin="lower", vmin=0, vmax=1)
        overlay = np.ma.masked_where(attribution < 0.15, attribution)
        axis.imshow(overlay, cmap="jet", alpha=0.45, origin="lower", vmin=0, vmax=1)
        axis.set_title(plane)
        axis.axis("off")

    figure.suptitle(
        f"3D Grad-CAM ({target_layer_name}) | Validation | {record.participant_id}\n"
        f"True: {true_label} | Predicted: {predicted_label} | "
        f"Sigmoid score: {probability:.3f} | Threshold: {threshold:.3f}",
        y=0.98,
    )
    figure.subplots_adjust(top=0.78, bottom=0.23, wspace=0.04)
    figure.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="jet"),
        ax=axes,
        orientation="horizontal",
        fraction=0.045,
        pad=0.08,
        label="Normalized Grad-CAM attribution",
    )
    figure.text(
        0.5,
        0.025,
        "Uncalibrated score; upsampled saliency, not clinical localization.",
        ha="center",
        fontsize=10,
    )
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return peak


def generate_gradcam(
    checkpoint_path: Path,
    threshold: float,
    output_dir: Path,
) -> dict[str, Any]:
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be finite and lie in [0, 1].")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_name") != "ResNet18":
        raise ValueError("3D Grad-CAM comparison currently supports ResNet18 only.")
    preprocessing = PreprocessingConfig(**checkpoint["preprocessing"])
    if preprocessing.fit_split != "train":
        raise ValueError("Checkpoint preprocessing parameters were not fitted on Train.")
    records = load_split_records("validation")
    examples = select_validation_examples(records)
    input_size = int(checkpoint["input_size"])
    dataset = SubjectMRIDataset(records, preprocessing, input_size=input_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(
        checkpoint["model_name"],
        float(checkpoint["dropout"]),
        input_size=input_size,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    record_indices = {record.session_id: index for index, record in enumerate(records)}
    for record in examples:
        volume, _ = dataset[record_indices[record.session_id]]
        volume = volume.unsqueeze(0).to(device)
        mri_path = PROJECT_ROOT / record.source_image_path
        mri = load_mri_pair(mri_path)
        native_mask = mri.brain_mask
        native_shape = tuple(int(size) for size in mri.volume.shape)
        native_mask_tensor = torch.from_numpy(
            native_mask[None, None, ...].astype(np.float32)
        )
        model_mask = functional.interpolate(
            native_mask_tensor,
            size=(input_size,) * 3,
            mode="nearest",
        )[0, 0].to(device=device, dtype=torch.bool)
        image = display_image(mri.volume, native_mask)
        slice_indices = central_brain_slices(native_mask)
        class_name = "cdr_gt_0" if record.binary_label else "cdr_0"
        layer_results = {}
        for target_layer_name in ("layer2", "layer3", "layer4"):
            cam, score, predicted_positive, feature_map_shape = compute_gradcam(
                model, volume, model_mask, threshold, target_layer_name
            )
            native_cam = upsample_gradcam(cam, native_shape, native_mask)
            output_path = (
                output_dir
                / target_layer_name
                / f"gradcam_validation_{class_name}.png"
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            peak_voxel = save_figure(
                image,
                native_cam,
                record,
                score,
                predicted_positive,
                threshold,
                target_layer_name,
                slice_indices,
                output_path,
            )
            layer_results[target_layer_name] = {
                "feature_map_shape": feature_map_shape,
                "peak_voxel_index_native": peak_voxel,
                "figure": output_path.relative_to(output_dir).as_posix(),
            }
            if target_layer_name == "layer2":
                layer_results[target_layer_name][
                    "perturbation_stability"
                ] = measure_perturbation_stability(
                    model,
                    volume,
                    model_mask,
                    threshold,
                    target_layer_name,
                    cam,
                    predicted_positive,
                    seed=2026 + sum(ord(char) for char in record.participant_id),
                )
        results.append(
            {
                "participant_id": record.participant_id,
                "session_id": record.session_id,
                "split": "validation",
                "true_label": record.binary_label,
                "predicted_label": int(predicted_positive),
                "sigmoid_score_cdr_gt_0": score,
                "decision_threshold": threshold,
                "attribution_target": "predicted_class",
                "model_input_shape": (input_size,) * 3,
                "display_volume_shape": native_shape,
                "shared_slice_indices_native": slice_indices,
                "layers": layer_results,
            }
        )

    report = {
        "task": "CDR 0 vs CDR > 0 (research classification; not an Alzheimer diagnosis)",
        "method": "3D Grad-CAM comparison of ResNet18 layer2, layer3, and layer4",
        "interpretation": (
            "Exploratory model saliency; it does not establish affected anatomy "
            "or causal evidence. CAMs are interpolated to the native MRI grid "
            "for display; no spatial detail is recovered by interpolation."
        ),
        "checkpoint": str(checkpoint_path),
        "split": "validation",
        "selection_policy": "lowest participant ID per true class, fixed before inference",
        "threshold": threshold,
        "examples": results,
    }
    report_path = output_dir / "gradcam_validation_examples.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Grad-CAM examples saved to: {output_dir}")
    print(f"Grad-CAM metadata: {report_path}")
    for result in results:
        print(
            f"{result['participant_id']} | true={result['true_label']} | "
            f"predicted={result['predicted_label']} | "
            f"sigmoid_score={result['sigmoid_score_cdr_gt_0']:.4f} | "
            f"layer2={result['layers']['layer2']['figure']} | "
            f"layer3={result['layers']['layer3']['figure']} | "
            f"layer4={result['layers']['layer4']['figure']}"
        )
    return report


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {args.checkpoint}")
    generate_gradcam(args.checkpoint, args.threshold, args.output_dir)


if __name__ == "__main__":
    main()
