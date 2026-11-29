"""Local inference and Grad-CAM helpers for the interactive research demo."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from src.data.mri_volumes import MRIVolume, PROJECT_ROOT, load_mri_pair, load_split_records
from src.data.preprocessing import PreprocessingConfig, apply_preprocessing
from src.models.chatbot_responses import ModelResult
from src.models.gradcam_3d import (
    central_brain_slices,
    compute_gradcam,
    display_image,
    upsample_gradcam,
)
from src.models.networks import create_model


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "outputs/training/final_seed44/"
    "ResNet18_zscore_clip_44_20261121T085326181171Z/best_model.pt"
)
DEMO_SUBJECTS_DIR = PROJECT_ROOT / "demo/subjects"
FROZEN_THRESHOLD = 0.42147454619407654
DEFAULT_GRADCAM_LAYER = "layer3"
SUPPORTED_MRI_SUFFIXES = (".nii.gz", ".nii", ".mgz")


@dataclass(frozen=True)
class DemoClassifier:
    model: nn.Module
    preprocessing: PreprocessingConfig
    input_size: int
    device: torch.device
    checkpoint_path: Path


@dataclass(frozen=True)
class LiveInferenceResult:
    model_result: ModelResult
    display_volume: np.ndarray
    brain_mask: np.ndarray
    gradcam: np.ndarray
    feature_map_shape: tuple[int, int, int]


def load_demo_classifier(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
) -> DemoClassifier:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"3D model checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_name") != "ResNet18":
        raise ValueError("The live demo requires the frozen ResNet18 3D checkpoint.")
    if checkpoint.get("preprocessing_method") != "zscore_clip":
        raise ValueError("The live demo requires the frozen zscore_clip preprocessing.")
    try:
        preprocessing = PreprocessingConfig(**checkpoint["preprocessing"])
        input_size = int(checkpoint["input_size"])
        dropout = float(checkpoint["dropout"])
        model_state = checkpoint["model_state_dict"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The model checkpoint is missing required configuration.") from exc
    if preprocessing.fit_split != "train":
        raise ValueError("Checkpoint preprocessing must be fitted on Train only.")
    if preprocessing.method != "zscore_clip":
        raise ValueError("Checkpoint preprocessing configuration must use zscore_clip.")
    if input_size <= 0 or not isinstance(model_state, dict):
        raise ValueError("The model checkpoint configuration is invalid.")

    model = create_model("ResNet18", dropout)
    model.load_state_dict(model_state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return DemoClassifier(
        model=model,
        preprocessing=preprocessing,
        input_size=input_size,
        device=device,
        checkpoint_path=checkpoint_path,
    )


def load_test_mri_paths() -> tuple[Path, ...]:
    """Return numbered demo links without exposing labels or subject IDs."""
    records = sorted(
        load_split_records("test"),
        key=lambda record: record.participant_id,
    )
    if not records:
        raise ValueError("The prepared Test split contains no MRI volumes.")
    paths = []
    for index, record in enumerate(records, start=1):
        subject_dir = DEMO_SUBJECTS_DIR / f"subject_{index:03d}"
        if not subject_dir.is_dir():
            raise FileNotFoundError(
                "Numbered Test subject links are missing. Run "
                ".venv/bin/python -m src.data.prepare_demo_subjects first."
            )
        mri_path = subject_dir / "T1.mgz"
        mask_path = subject_dir / "brainmask.mgz"
        expected_mri = (PROJECT_ROOT / record.source_image_path).resolve(strict=True)
        expected_mask = expected_mri.with_name("brainmask.mgz").resolve(strict=True)
        if not mri_path.is_file() or mri_path.resolve(strict=True) != expected_mri:
            raise ValueError(f"Demo subject #{index} does not match the Test manifest.")
        if not mask_path.is_file() or mask_path.resolve(strict=True) != expected_mask:
            raise ValueError(f"Demo subject #{index} has a mismatched brain mask.")
        paths.append(mri_path)
    return tuple(paths)


def uploaded_image_suffix(filename: str) -> str:
    normalized = Path(filename).name.casefold()
    for suffix in SUPPORTED_MRI_SUFFIXES:
        if normalized.endswith(suffix):
            return suffix
    raise ValueError("Upload a FreeSurfer MGZ or NIfTI MRI/brain-mask pair.")


def load_uploaded_mri_pair(
    mri_filename: str,
    mri_bytes: bytes,
    mask_filename: str,
    mask_bytes: bytes,
) -> MRIVolume:
    if not mri_bytes or not mask_bytes:
        raise ValueError("Both the T1 MRI volume and its brain mask are required.")
    mri_suffix = uploaded_image_suffix(mri_filename)
    mask_suffix = uploaded_image_suffix(mask_filename)
    with tempfile.TemporaryDirectory(prefix="alzheimer-demo-") as directory:
        mri_path = Path(directory) / f"t1{mri_suffix}"
        mask_path = Path(directory) / f"brainmask{mask_suffix}"
        mri_path.write_bytes(mri_bytes)
        mask_path.write_bytes(mask_bytes)
        return load_mri_pair(mri_path, mask_path)


def preprocess_mri_for_model(
    mri: MRIVolume,
    preprocessing: PreprocessingConfig,
    input_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if input_size <= 0:
        raise ValueError("Model input size must be positive.")
    processed = apply_preprocessing(mri.volume, mri.brain_mask, preprocessing)
    volume = torch.from_numpy(processed[None, None, ...])
    mask = torch.from_numpy(
        mri.brain_mask[None, None, ...].astype(np.float32, copy=False)
    )
    target_shape = (input_size,) * 3
    if tuple(volume.shape[-3:]) != target_shape:
        volume = functional.interpolate(
            volume, size=target_shape, mode="trilinear", align_corners=False
        )
        mask = functional.interpolate(mask, size=target_shape, mode="nearest")
        volume *= mask
    return (
        volume.contiguous(),
        mask[0, 0].to(dtype=torch.bool).contiguous(),
    )


def infer_with_gradcam(
    classifier: DemoClassifier,
    mri: MRIVolume,
    target_layer: str = DEFAULT_GRADCAM_LAYER,
) -> LiveInferenceResult:
    volume, model_mask = preprocess_mri_for_model(
        mri, classifier.preprocessing, classifier.input_size
    )
    volume = volume.to(classifier.device)
    model_mask = model_mask.to(classifier.device)
    with torch.enable_grad():
        cam, score, predicted_positive, feature_map_shape = compute_gradcam(
            classifier.model,
            volume,
            model_mask,
            FROZEN_THRESHOLD,
            target_layer,
        )
    native_cam = upsample_gradcam(cam, tuple(mri.volume.shape), mri.brain_mask)
    return LiveInferenceResult(
        model_result=ModelResult(
            predicted_label=int(predicted_positive),
            score_cdr_gt_0=score,
            threshold=FROZEN_THRESHOLD,
            gradcam_layer=target_layer,
        ),
        display_volume=display_image(mri.volume, mri.brain_mask),
        brain_mask=mri.brain_mask,
        gradcam=native_cam,
        feature_map_shape=feature_map_shape,
    )


def create_gradcam_figure(result: LiveInferenceResult):
    import matplotlib.pyplot as plt

    image = result.display_volume
    heatmap = result.gradcam
    x_index, y_index, z_index = central_brain_slices(result.brain_mask)
    views = (
        ("Axial", image[:, :, z_index].T, heatmap[:, :, z_index].T),
        ("Coronal", image[:, y_index, :].T, heatmap[:, y_index, :].T),
        ("Sagittal", image[x_index, :, :].T, heatmap[x_index, :, :].T),
    )
    predicted_class = (
        "CDR > 0" if result.model_result.predicted_label else "CDR 0"
    )
    figure, axes = plt.subplots(1, 3, figsize=(13, 5))
    for axis, (plane, anatomy, attribution) in zip(axes, views, strict=True):
        axis.imshow(anatomy, cmap="gray", origin="lower", vmin=0, vmax=1)
        overlay = np.ma.masked_where(attribution < 0.15, attribution)
        axis.imshow(overlay, cmap="jet", alpha=0.45, origin="lower", vmin=0, vmax=1)
        axis.set_title(plane)
        axis.axis("off")
    figure.suptitle(
        f"3D Grad-CAM ({result.model_result.gradcam_layer}) | "
        f"Predicted class: {predicted_class} | "
        f"Raw score: {result.model_result.score_cdr_gt_0:.3f} | "
        f"Threshold: {result.model_result.threshold:.3f}",
        y=0.98,
    )
    figure.subplots_adjust(top=0.82, bottom=0.23, wspace=0.04)
    figure.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="jet"),
        ax=axes,
        orientation="horizontal",
        fraction=0.045,
        pad=0.08,
        label="Normalized Grad-CAM saliency",
    )
    figure.text(
        0.5,
        0.025,
        "Research use only; CDR is not an Alzheimer diagnosis. "
        "Saliency is exploratory, not clinical localization.",
        ha="center",
        fontsize=9,
    )
    return figure
