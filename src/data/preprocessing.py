"""Train-fitted MRI intensity preprocessing for leakage-safe experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from skimage import exposure

from src.data.mri_volumes import MRIRecord, PROJECT_ROOT, load_mri_pair, validate_subject_splits


PreprocessingMethod = Literal["baseline", "zscore_clip", "clahe"]
METHODS = ("baseline", "zscore_clip", "clahe")


@dataclass(frozen=True)
class PreprocessingConfig:
    method: PreprocessingMethod
    clip_percentiles: tuple[float, float]
    clip_values: tuple[float, float] | None
    brain_mean: float | None
    brain_std: float | None
    clahe_kernel_size: int
    clahe_clip_limit: float
    fit_split: str
    fit_subject_count: int
    samples_per_subject: int
    random_seed: int
    train_subjects_sha256: str

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> PreprocessingConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["clip_percentiles"] = tuple(raw["clip_percentiles"])
        if raw["clip_values"] is not None:
            raw["clip_values"] = tuple(raw["clip_values"])
        return cls(**raw)


def fit_preprocessing(
    train_records: list[MRIRecord],
    method: PreprocessingMethod,
    *,
    project_root: Path = PROJECT_ROOT,
    samples_per_subject: int = 100_000,
    random_seed: int = 42,
) -> PreprocessingConfig:
    """Fit intensity thresholds/statistics from training subjects only."""
    if method not in METHODS:
        raise ValueError(f"Unknown preprocessing method {method!r}; expected {METHODS}.")
    if not train_records or any(record.split != "train" for record in train_records):
        raise ValueError("Preprocessing parameters must be fitted on training records only.")
    if samples_per_subject <= 0:
        raise ValueError("samples_per_subject must be positive.")
    validate_subject_splits({"train": train_records})

    subject_ids = sorted({record.participant_id for record in train_records})
    subject_hash = hashlib.sha256("\n".join(subject_ids).encode("utf-8")).hexdigest()
    if method == "baseline":
        return PreprocessingConfig(
            method=method,
            clip_percentiles=(1.0, 99.0),
            clip_values=None,
            brain_mean=None,
            brain_std=None,
            clahe_kernel_size=32,
            clahe_clip_limit=0.01,
            fit_split="train",
            fit_subject_count=len(subject_ids),
            samples_per_subject=samples_per_subject,
            random_seed=random_seed,
            train_subjects_sha256=subject_hash,
        )

    samples: list[np.ndarray] = []
    rng = np.random.default_rng(random_seed)
    unique_training_records: dict[str, MRIRecord] = {}
    for record in sorted(train_records, key=lambda item: (item.participant_id, item.session_id)):
        unique_training_records.setdefault(record.participant_id, record)
    for record in unique_training_records.values():
        mri = load_mri_pair(project_root / record.source_image_path)
        values = mri.volume[mri.brain_mask]
        if values.size == 0:
            raise ValueError(f"Empty brain mask for training subject {record.participant_id}.")
        if values.size > samples_per_subject:
            indices = rng.choice(values.size, size=samples_per_subject, replace=False)
            values = values[indices]
        samples.append(np.asarray(values, dtype=np.float64))
    training_values = np.concatenate(samples)
    if not np.all(np.isfinite(training_values)):
        raise ValueError("Non-finite intensities found while fitting training preprocessing.")

    clip_values = tuple(float(value) for value in np.percentile(training_values, (1, 99)))
    if not clip_values[0] < clip_values[1]:
        raise ValueError("Training percentile clipping bounds are not distinct.")
    clipped = np.clip(training_values, *clip_values)
    brain_mean = float(clipped.mean(dtype=np.float64))
    brain_std = float(clipped.std(dtype=np.float64))
    if not np.isfinite(brain_std) or brain_std <= 0:
        raise ValueError("Training brain intensity standard deviation is invalid.")
    return PreprocessingConfig(
        method=method,
        clip_percentiles=(1.0, 99.0),
        clip_values=clip_values,
        brain_mean=brain_mean,
        brain_std=brain_std,
        clahe_kernel_size=32,
        clahe_clip_limit=0.01,
        fit_split="train",
        fit_subject_count=len(subject_ids),
        samples_per_subject=samples_per_subject,
        random_seed=random_seed,
        train_subjects_sha256=subject_hash,
    )


def apply_preprocessing(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    config: PreprocessingConfig,
) -> np.ndarray:
    """Transform one volume using fixed training-fitted parameters."""
    if volume.ndim != 3 or brain_mask.shape != volume.shape:
        raise ValueError("Expected aligned 3D volume and brain mask arrays.")
    if not np.all(np.isfinite(volume)) or not np.any(brain_mask):
        raise ValueError("Input volume must be finite and the brain mask must be non-empty.")
    if config.fit_split != "train":
        raise ValueError("Preprocessing config was not fitted exclusively on training data.")

    output = np.zeros(volume.shape, dtype=np.float32)
    if config.method == "baseline":
        output[brain_mask] = volume[brain_mask]
        return output
    if config.clip_values is None:
        raise ValueError(f"{config.method} preprocessing requires fitted clipping bounds.")

    brain_values = np.clip(volume[brain_mask], *config.clip_values)
    if config.method == "zscore_clip":
        if config.brain_mean is None or config.brain_std is None or config.brain_std <= 0:
            raise ValueError("Z-score preprocessing requires valid training-fitted statistics.")
        output[brain_mask] = (brain_values - config.brain_mean) / config.brain_std
        return output
    if config.method == "clahe":
        if not 0 < config.clahe_clip_limit <= 1 or config.clahe_kernel_size <= 0:
            raise ValueError("CLAHE configuration is invalid.")
        low, high = config.clip_values
        scaled = np.zeros(volume.shape, dtype=np.float32)
        scaled[brain_mask] = (brain_values - low) / (high - low)
        enhanced = exposure.equalize_adapthist(
            np.clip(scaled, 0, 1),
            kernel_size=config.clahe_kernel_size,
            clip_limit=config.clahe_clip_limit,
        )
        output[brain_mask] = enhanced[brain_mask]
        return output
    raise ValueError(f"Unsupported preprocessing method {config.method!r}.")
