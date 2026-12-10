"""Local inference and Grad-CAM helpers for the interactive research demo."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from src.data.mri_volumes import MRIVolume, PROJECT_ROOT, load_mri_pair, load_split_records
from src.data.preprocessing import PreprocessingConfig, apply_preprocessing
from src.models.chatbot_responses import ModelResult, ROIAttribution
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
REGION_LABELS = {
    "Lateral ventricles": (4, 43),
    "Inferior lateral ventricles": (5, 44),
    "Thalamus": (10, 49),
    "Caudate": (11, 50),
    "Putamen": (12, 51),
    "Pallidum": (13, 52),
    "Hippocampus": (17, 53),
    "Amygdala": (18, 54),
    "Nucleus accumbens": (26, 58),
}
DISPLAY_REGION_LABELS = {
    "Lateral ventricles": REGION_LABELS["Lateral ventricles"],
    "Hippocampus": REGION_LABELS["Hippocampus"],
    "Amygdala": REGION_LABELS["Amygdala"],
}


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
    segmentation: np.ndarray | None = None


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
        segmentation_path = subject_dir / "aseg.mgz"
        expected_mri = (PROJECT_ROOT / record.source_image_path).resolve(strict=True)
        expected_mask = expected_mri.with_name("brainmask.mgz").resolve(strict=True)
        expected_segmentation = expected_mri.with_name("aseg.mgz").resolve(strict=True)
        if not mri_path.is_file() or mri_path.resolve(strict=True) != expected_mri:
            raise ValueError(f"Demo subject #{index} does not match the Test manifest.")
        if not mask_path.is_file() or mask_path.resolve(strict=True) != expected_mask:
            raise ValueError(f"Demo subject #{index} has a mismatched brain mask.")
        if (
            not segmentation_path.is_file()
            or segmentation_path.resolve(strict=True) != expected_segmentation
        ):
            raise ValueError(f"Demo subject #{index} has a mismatched aseg segmentation.")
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


def load_aligned_segmentation(
    segmentation_path: Path,
    reference_mri: MRIVolume,
) -> np.ndarray:
    if not segmentation_path.is_file():
        raise FileNotFoundError(f"Anatomical segmentation is missing: {segmentation_path}")
    image = nib.as_closest_canonical(nib.load(str(segmentation_path)))
    if len(image.shape) != 3 or tuple(image.shape) != tuple(reference_mri.volume.shape):
        raise ValueError("Anatomical segmentation must match the T1 MRI's 3D voxel grid.")
    if not np.allclose(image.affine, reference_mri.affine, atol=1e-4):
        raise ValueError("Anatomical segmentation is not aligned with the T1 MRI.")
    values = np.asarray(image.dataobj, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("Anatomical segmentation contains non-finite labels.")
    rounded = np.rint(values)
    if not np.allclose(values, rounded, atol=1e-4):
        raise ValueError("Anatomical segmentation must contain integer label IDs.")
    return rounded.astype(np.int32, copy=False)


def load_uploaded_segmentation(
    filename: str,
    contents: bytes,
    reference_mri: MRIVolume,
) -> np.ndarray:
    if not contents:
        raise ValueError("The uploaded anatomical segmentation is empty.")
    suffix = uploaded_image_suffix(filename)
    with tempfile.TemporaryDirectory(prefix="alzheimer-segmentation-") as directory:
        path = Path(directory) / f"aseg{suffix}"
        path.write_bytes(contents)
        return load_aligned_segmentation(path, reference_mri)


def summarize_roi_attribution(
    gradcam: np.ndarray,
    segmentation: np.ndarray,
) -> tuple[ROIAttribution, ...]:
    if gradcam.ndim != 3 or segmentation.shape != gradcam.shape:
        raise ValueError("Grad-CAM and anatomical segmentation must share a 3D grid.")
    if not np.all(np.isfinite(gradcam)):
        raise ValueError("Grad-CAM contains non-finite values.")
    if not np.issubdtype(segmentation.dtype, np.integer):
        raise ValueError("Anatomical segmentation labels must be integers.")
    summary = []
    for structure, label_ids in REGION_LABELS.items():
        region = np.isin(segmentation, label_ids)
        voxel_count = int(region.sum())
        if voxel_count:
            mean_value = float(np.mean(gradcam[region], dtype=np.float64))
            summary.append(
                ROIAttribution(
                    structure=structure,
                    voxel_count=voxel_count,
                    mean_normalized_gradcam=mean_value,
                )
            )
    return tuple(
        sorted(
            summary,
            key=lambda item: (-item.mean_normalized_gradcam, item.structure),
        )
    )


def structure_centered_slices(
    segmentation: np.ndarray,
    structure: str,
) -> tuple[int, int, int] | None:
    if segmentation.ndim != 3 or not np.issubdtype(segmentation.dtype, np.integer):
        raise ValueError("Anatomical segmentation must be a 3D integer label volume.")
    label_ids = DISPLAY_REGION_LABELS.get(structure)
    if label_ids is None:
        raise ValueError(f"Unsupported anatomical structure: {structure}")
    region = np.isin(segmentation, label_ids)
    if not region.any():
        return None
    return tuple(
        int(region.sum(axis=tuple(other for other in range(3) if other != axis)).argmax())
        for axis in range(3)
    )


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
    segmentation: np.ndarray | None = None,
) -> LiveInferenceResult:
    if segmentation is not None and (
        segmentation.shape != mri.volume.shape
        or not np.issubdtype(segmentation.dtype, np.integer)
    ):
        raise ValueError("Anatomical segmentation must be integer-labeled and MRI-aligned.")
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
    roi_attributions = (
        summarize_roi_attribution(native_cam, segmentation)
        if segmentation is not None
        else ()
    )
    return LiveInferenceResult(
        model_result=ModelResult(
            predicted_label=int(predicted_positive),
            score_cdr_gt_0=score,
            threshold=FROZEN_THRESHOLD,
            gradcam_layer=target_layer,
            roi_attributions=roi_attributions,
        ),
        display_volume=display_image(mri.volume, mri.brain_mask),
        brain_mask=mri.brain_mask,
        gradcam=native_cam,
        feature_map_shape=feature_map_shape,
        segmentation=segmentation,
    )


def create_gradcam_figure(
    result: LiveInferenceResult,
    outline_structures: tuple[str, ...] = ("Hippocampus", "Amygdala"),
    slice_target: str | None = None,
):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    image = result.display_volume
    heatmap = result.gradcam
    slice_indices = (
        structure_centered_slices(result.segmentation, slice_target)
        if result.segmentation is not None and slice_target is not None
        else None
    )
    x_index, y_index, z_index = slice_indices or central_brain_slices(result.brain_mask)
    views = (
        ("Axial", image[:, :, z_index].T, heatmap[:, :, z_index].T),
        ("Coronal", image[:, y_index, :].T, heatmap[:, y_index, :].T),
        ("Sagittal", image[x_index, :, :].T, heatmap[x_index, :, :].T),
    )
    segmentation_views = None
    if result.segmentation is not None:
        segmentation_views = (
            result.segmentation[:, :, z_index].T,
            result.segmentation[:, y_index, :].T,
            result.segmentation[x_index, :, :].T,
        )
    predicted_class = (
        "CDR > 0" if result.model_result.predicted_label else "CDR 0"
    )
    figure, axes = plt.subplots(1, 3, figsize=(13, 5))
    outline_colors = {
        "Lateral ventricles": "#00ffff",
        "Hippocampus": "#00ff66",
        "Amygdala": "#ff66ff",
    }
    for index, (axis, (plane, anatomy, attribution)) in enumerate(
        zip(axes, views, strict=True)
    ):
        axis.imshow(anatomy, cmap="gray", origin="lower", vmin=0, vmax=1)
        overlay = np.ma.masked_where(attribution < 0.15, attribution)
        axis.imshow(overlay, cmap="jet", alpha=0.45, origin="lower", vmin=0, vmax=1)
        if segmentation_views is not None:
            segmentation_plane = segmentation_views[index]
            for structure in outline_structures:
                label_ids = DISPLAY_REGION_LABELS.get(structure)
                if label_ids is None:
                    continue
                region = np.isin(segmentation_plane, label_ids)
                if region.any():
                    axis.contour(
                        region.astype(np.uint8),
                        levels=[0.5],
                        colors=[outline_colors[structure]],
                        linewidths=0.8,
                        origin="lower",
                    )
        axis.set_title(
            f"{plane} · {slice_target}"
            if slice_indices is not None and slice_target is not None
            else plane
        )
        axis.axis("off")
    figure.suptitle(
        f"3D Grad-CAM ({result.model_result.gradcam_layer}) | "
        f"Predicted class: {predicted_class} | "
        f"Raw score: {result.model_result.score_cdr_gt_0:.3f} | "
        f"Threshold: {result.model_result.threshold:.3f}",
        y=0.98,
    )
    figure.subplots_adjust(top=0.82, bottom=0.29, wspace=0.04)
    figure.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="jet"),
        ax=axes,
        orientation="horizontal",
        fraction=0.045,
        pad=0.1,
        label="Normalized Grad-CAM saliency",
    )
    if result.segmentation is not None:
        handles = [
            Line2D(
                [0],
                [0],
                color=outline_colors[structure],
                lw=1.5,
                label=f"{structure} boundary",
            )
            for structure in outline_structures
            if structure in DISPLAY_REGION_LABELS
        ]
        if handles:
            figure.legend(
                handles=handles,
                loc="lower center",
                ncol=len(handles),
                frameon=False,
                bbox_to_anchor=(0.5, 0.09),
            )
    figure.text(
        0.5,
        0.025,
        "Regional outlines provide anatomical context only; Grad-CAM is "
        "exploratory saliency, not clinical localization.",
        ha="center",
        fontsize=9,
    )
    return figure
