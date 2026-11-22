"""PyTorch dataset for leakage-safe 3D MRI classification."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as functional
from torch.utils.data import Dataset

from src.data.augmentation import augment_brain_volume
from src.data.mri_volumes import MRIRecord, PROJECT_ROOT, load_mri_pair
from src.data.preprocessing import PreprocessingConfig, apply_preprocessing


class SubjectMRIDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        records: list[MRIRecord],
        preprocessing: PreprocessingConfig,
        input_size: int = 128,
        project_root: Path = PROJECT_ROOT,
        augmentation: str = "none",
        augmentation_seed: int = 42,
    ) -> None:
        if input_size <= 0:
            raise ValueError("input_size must be positive.")
        if augmentation not in ("none", "light"):
            raise ValueError("augmentation must be 'none' or 'light'.")
        self.records = records
        self.preprocessing = preprocessing
        self.input_size = input_size
        self.project_root = project_root
        self.augmentation = augmentation
        self._augmentation_generator = torch.Generator().manual_seed(augmentation_seed)
        self._clahe_cache: list[torch.Tensor | None] | None = (
            [None] * len(records) if preprocessing.method == "clahe" else None
        )
        self._clahe_mask_cache: list[torch.Tensor | None] | None = (
            [None] * len(records) if preprocessing.method == "clahe" else None
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        cached_image = (
            self._clahe_cache[index] if self._clahe_cache is not None else None
        )
        if cached_image is not None:
            image = cached_image
            brain_mask = self._clahe_mask_cache[index]
        else:
            image_path = self.project_root / record.source_image_path
            organized_path = self.project_root / record.organized_image_path
            if not organized_path.is_file() or organized_path.resolve() != image_path.resolve():
                raise ValueError(
                    f"Organized image link is missing or mismatched for {record.participant_id}."
                )
            mri = load_mri_pair(image_path)
            volume = apply_preprocessing(mri.volume, mri.brain_mask, self.preprocessing)
            image = torch.from_numpy(volume[None, ...])
            brain_mask = torch.from_numpy(
                mri.brain_mask[None, None, ...].astype("float32", copy=False)
            )
            if tuple(image.shape[-3:]) != (self.input_size,) * 3:
                image = functional.interpolate(
                    image.unsqueeze(0),
                    size=(self.input_size,) * 3,
                    mode="trilinear",
                    align_corners=False,
                ).squeeze(0)
                brain_mask = functional.interpolate(
                    brain_mask, size=(self.input_size,) * 3, mode="nearest"
                ).squeeze(0)
                image *= brain_mask
            if self._clahe_cache is not None:
                self._clahe_cache[index] = image.contiguous()
                self._clahe_mask_cache[index] = brain_mask.contiguous()
        if self.augmentation == "light":
            image = augment_brain_volume(
                image, brain_mask, self._augmentation_generator
            )
        target = torch.tensor(float(record.binary_label), dtype=torch.float32)
        return image.contiguous(), target
