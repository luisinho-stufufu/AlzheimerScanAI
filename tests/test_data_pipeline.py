import unittest
import json
from dataclasses import replace
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from src.data.augmentation import augment_brain_volume
from src.data.mri_volumes import MRIRecord, validate_subject_splits
from src.data.preprocessing import (
    PreprocessingConfig,
    apply_preprocessing,
    fit_preprocessing,
)
from src.data.prepare_binary_splits import stratified_assignments
from src.data.torch_dataset import SubjectMRIDataset
from src.models.metrics import binary_metrics, select_youden_threshold
from src.models.evaluate import evaluate
from src.models.cross_validation import grouped_folds, run_cross_validation
from src.models.train import make_optimizer, run_training


def record(participant_id: str, session_id: str, label: int, split: str = "train") -> MRIRecord:
    return MRIRecord(
        participant_id=participant_id,
        session_id=session_id,
        cdr=float(label),
        binary_label=label,
        class_name="cdr_gt_0" if label else "cdr_0",
        source_image_path="data/raw/example/T1.mgz",
        organized_image_path="data/processed/example/T1.mgz",
        split=split,
    )


class SubjectSplitTests(unittest.TestCase):
    def test_repeated_visits_are_assigned_as_one_subject_group(self) -> None:
        rows = []
        for label in (0, 1):
            for subject_number in range(20):
                participant_id = f"subject-{label}-{subject_number}"
                rows.append({"participant_id": participant_id, "binary_label": label})
                rows.append({"participant_id": participant_id, "binary_label": label})
        assignments = stratified_assignments(rows, seed=42)
        self.assertEqual(len(assignments), 40)
        self.assertEqual(
            assignments,
            stratified_assignments(rows, seed=42),
        )

    def test_inconsistent_subject_labels_are_rejected(self) -> None:
        rows = [
            {"participant_id": "subject-1", "binary_label": 0},
            {"participant_id": "subject-1", "binary_label": 1},
        ]
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            stratified_assignments(rows, seed=42)

    def test_cross_partition_subject_overlap_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "occurs in both"):
            validate_subject_splits(
                {
                    "train": [record("OAS1_0001", "OAS1_0001_MR1", 0)],
                    "test": [record("OAS1_0001", "OAS1_0001_MR2", 0, split="test")],
                }
            )

    def test_same_subject_visits_within_one_partition_are_allowed(self) -> None:
        validate_subject_splits(
            {
                "train": [
                    record("OAS1_0001", "OAS1_0001_MR1", 0),
                    record("OAS1_0001", "OAS1_0001_MR2", 0),
                ]
            }
        )

    def test_record_split_must_match_manifest_split(self) -> None:
        with self.assertRaisesRegex(ValueError, "declares split"):
            validate_subject_splits(
                {"validation": [record("OAS1_0001", "OAS1_0001_MR1", 0)]}
            )

    def test_stratified_group_folds_keep_each_subject_together(self) -> None:
        records = []
        for label in (0, 1):
            for index in range(12):
                participant = f"subject-{label}-{index}"
                records.append(record(participant, f"{participant}_MR1", label))
                records.append(record(participant, f"{participant}_MR2", label))
        for train_indices, validation_indices in grouped_folds(records, folds=3, seed=42):
            train_ids = {records[index].participant_id for index in train_indices}
            validation_ids = {
                records[index].participant_id for index in validation_indices
            }
            self.assertFalse(train_ids & validation_ids)
            self.assertEqual(len(validation_ids), 8)


class PreprocessingTests(unittest.TestCase):
    def config(self, method: str) -> PreprocessingConfig:
        return PreprocessingConfig(
            method=method,
            clip_percentiles=(1.0, 99.0),
            clip_values=(1.0, 9.0) if method != "baseline" else None,
            brain_mean=5.0 if method == "zscore_clip" else None,
            brain_std=2.0 if method == "zscore_clip" else None,
            clahe_kernel_size=8,
            clahe_clip_limit=0.01,
            fit_split="train",
            fit_subject_count=2,
            samples_per_subject=100,
            random_seed=42,
            train_subjects_sha256="train-only",
        )

    def test_zscore_clips_using_fixed_train_parameters_and_preserves_background(self) -> None:
        volume = np.asarray([[[0, -100, 2], [5, 9, 100]]], dtype=np.float32)
        mask = np.asarray([[[False, True, True], [True, True, True]]])
        transformed = apply_preprocessing(volume, mask, self.config("zscore_clip"))
        np.testing.assert_allclose(transformed[mask], [-2.0, -1.5, 0.0, 2.0, 2.0])
        self.assertEqual(float(transformed[0, 0, 0]), 0.0)

    def test_baseline_keeps_brain_intensities_and_zeros_background(self) -> None:
        volume = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
        mask = volume > 0
        transformed = apply_preprocessing(volume, mask, self.config("baseline"))
        np.testing.assert_array_equal(transformed[mask], volume[mask])
        self.assertTrue(np.all(transformed[~mask] == 0))

    def test_clahe_is_finite_and_background_remains_zero(self) -> None:
        volume = np.zeros((16, 16, 16), dtype=np.float32)
        mask = np.zeros_like(volume, dtype=bool)
        mask[3:13, 3:13, 3:13] = True
        volume[mask] = np.linspace(1, 9, int(mask.sum()), dtype=np.float32)
        transformed = apply_preprocessing(volume, mask, self.config("clahe"))
        self.assertTrue(np.isfinite(transformed).all())
        self.assertTrue(np.all(transformed[~mask] == 0))
        self.assertGreater(float(transformed[mask].std()), 0)

    def test_preprocessing_fit_rejects_nontraining_records(self) -> None:
        with self.assertRaisesRegex(ValueError, "training records only"):
            fit_preprocessing([record("OAS1_0001", "OAS1_0001_MR1", 0, "validation")], "baseline")


class DatasetTests(unittest.TestCase):
    def test_light_augmentation_is_reproducible_and_keeps_background_zero(self) -> None:
        image = torch.zeros((1, 16, 16, 16))
        image[:, 3:13, 3:13, 3:13] = 1.0
        mask = torch.zeros_like(image)
        mask[:, 3:13, 3:13, 3:13] = 1.0

        first = augment_brain_volume(
            image, mask, torch.Generator().manual_seed(123)
        )
        repeated = augment_brain_volume(
            image, mask, torch.Generator().manual_seed(123)
        )

        self.assertTrue(torch.equal(first, repeated))
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue(torch.all(first[mask == 0] == 0))
        self.assertFalse(torch.equal(first, image))

    def test_clahe_samples_are_cached_after_first_transform(self) -> None:
        config = PreprocessingConfig(
            method="clahe",
            clip_percentiles=(1.0, 99.0),
            clip_values=(1.0, 9.0),
            brain_mean=5.0,
            brain_std=2.0,
            clahe_kernel_size=8,
            clahe_clip_limit=0.01,
            fit_split="train",
            fit_subject_count=1,
            samples_per_subject=100,
            random_seed=42,
            train_subjects_sha256="train-only",
        )
        with TemporaryDirectory() as root:
            project_root = Path(root)
            image_path = project_root / "data/raw/example/T1.mgz"
            organized_path = project_root / "data/processed/example/T1.mgz"
            image_path.parent.mkdir(parents=True)
            organized_path.parent.mkdir(parents=True)
            image_path.touch()
            organized_path.symlink_to(image_path)
            sample = replace(
                record("subject-1", "subject-1_MR1", 1),
                source_image_path="data/raw/example/T1.mgz",
                organized_image_path="data/processed/example/T1.mgz",
            )
            dataset = SubjectMRIDataset(
                [sample], config, input_size=2, project_root=project_root
            )
            mri = SimpleNamespace(
                volume=np.ones((2, 2, 2), dtype=np.float32),
                brain_mask=np.ones((2, 2, 2), dtype=bool),
            )
            with (
                patch("src.data.torch_dataset.load_mri_pair", return_value=mri) as load_mri,
                patch(
                    "src.data.torch_dataset.apply_preprocessing",
                    return_value=np.ones((2, 2, 2), dtype=np.float32),
                ) as transform,
            ):
                first_image, _ = dataset[0]
                second_image, second_label = dataset[0]

        self.assertIs(first_image, second_image)
        self.assertEqual(float(second_label), 1.0)
        load_mri.assert_called_once()
        transform.assert_called_once()


class MetricTests(unittest.TestCase):
    def test_required_confusion_and_classification_metrics(self) -> None:
        metrics = binary_metrics(
            np.asarray([0, 0, 1, 1]),
            np.asarray([0.1, 0.6, 0.4, 0.9]),
        )
        self.assertEqual(
            (metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]),
            (1, 1, 1, 1),
        )
        for name in ("accuracy", "precision", "recall", "specificity", "f1", "auc"):
            self.assertAlmostEqual(metrics[name], 0.5 if name != "auc" else 0.75)

    def test_metrics_use_requested_threshold(self) -> None:
        metrics = binary_metrics(
            np.asarray([0, 0, 1, 1]),
            np.asarray([0.1, 0.6, 0.4, 0.9]),
            threshold=0.4,
        )
        self.assertEqual(
            (metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]),
            (2, 1, 1, 0),
        )

    def test_youden_threshold_balances_sensitivity_and_specificity(self) -> None:
        targets = np.asarray([0, 0, 1, 1])
        probabilities = np.asarray([0.1, 0.4, 0.6, 0.9])
        threshold = select_youden_threshold(targets, probabilities)
        metrics = binary_metrics(targets, probabilities, threshold)
        self.assertEqual(threshold, 0.6)
        self.assertEqual(metrics["sensitivity"], 1.0)
        self.assertEqual(metrics["specificity"], 1.0)

    def test_youden_threshold_requires_both_classes(self) -> None:
        with self.assertRaisesRegex(ValueError, "both binary classes"):
            select_youden_threshold(np.asarray([0, 0]), np.asarray([0.1, 0.2]))

    def test_operating_threshold_cannot_be_selected_on_test(self) -> None:
        with self.assertRaisesRegex(ValueError, "only be selected on Validation"):
            evaluate(
                Path("missing-checkpoint.pt"),
                "test",
                Path("unused-output"),
                select_threshold_youden=True,
            )


class OptimizerTests(unittest.TestCase):
    def test_weight_decay_is_configurable_without_changing_defaults(self) -> None:
        parameter = torch.nn.Parameter(torch.ones(1))
        default = make_optimizer("AdamW", [parameter], 1e-4)
        configured = make_optimizer("AdamW", [parameter], 1e-4, weight_decay=0.05)
        self.assertEqual(default.defaults["weight_decay"], 0.01)
        self.assertEqual(configured.defaults["weight_decay"], 0.05)


class FinalTrainingAugmentationTests(unittest.TestCase):
    def test_augmentation_is_enabled_for_train_only_and_saved(self) -> None:
        train_records = [
            record(f"train-{label}-{index}", f"train-{label}-{index}_MR1", label)
            for label in (0, 1)
            for index in range(2)
        ]
        validation_records = [
            record(
                f"validation-{label}-{index}",
                f"validation-{label}-{index}_MR1",
                label,
                split="validation",
            )
            for label in (0, 1)
            for index in range(2)
        ]
        preprocessing = PreprocessingConfig(
            method="baseline",
            clip_percentiles=(1.0, 99.0),
            clip_values=None,
            brain_mean=None,
            brain_std=None,
            clahe_kernel_size=32,
            clahe_clip_limit=0.01,
            fit_split="train",
            fit_subject_count=4,
            samples_per_subject=100,
            random_seed=7,
            train_subjects_sha256="synthetic-train-only",
        )

        class SyntheticDataset(torch.utils.data.Dataset):
            dataset_augmentations = []
            augmentation_seeds = []

            def __init__(
                self,
                subset,
                _preprocessing,
                input_size,
                augmentation="none",
                augmentation_seed=42,
            ):
                self.input_size = input_size
                self.labels = [item.binary_label for item in subset]
                self.augmentation_seed = augmentation_seed
                self.dataset_augmentations.append(augmentation)
                self.augmentation_seeds.append(augmentation_seed)

            def __len__(self):
                return len(self.labels)

            def __getitem__(self, index):
                label = self.labels[index]
                return torch.tensor([float(label)]), torch.tensor(float(label))

        args = Namespace(
            seed=7,
            augmentation="light",
            augmentation_seed=None,
            preprocessing="baseline",
            output_dir=Path("."),
            input_size=1,
            model="ResNet18",
            learning_rate=1e-2,
            lr_scheduler="none",
            scheduler_start_epoch=6,
            mixed_precision=False,
            batch_size=1,
            optimizer="SGD",
            weight_decay=0.05,
            dropout=0.0,
            wandb=False,
            wandb_project="test",
            epochs=1,
            selection_metric="val_auc",
        )
        with TemporaryDirectory() as output_dir:
            args.output_dir = Path(output_dir)
            with (
                patch(
                    "src.models.train.load_records",
                    return_value={
                        "train": train_records,
                        "validation": validation_records,
                    },
                ),
                patch(
                    "src.models.train.get_preprocessing_config",
                    return_value=preprocessing,
                ),
                patch("src.models.train.SubjectMRIDataset", SyntheticDataset),
                patch(
                    "src.models.train.create_model",
                    side_effect=lambda *_, **__: torch.nn.Linear(1, 1),
                ),
            ):
                checkpoint_path = run_training(args)

            run_dir = checkpoint_path.parent
            run_config = json.loads((run_dir / "run_config.json").read_text())
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        self.assertEqual(SyntheticDataset.dataset_augmentations, ["light", "none"])
        self.assertEqual(SyntheticDataset.augmentation_seeds, [10_007, 42])
        self.assertEqual(run_config["augmentation"], "light")
        self.assertEqual(run_config["augmentation_seed"], 10_007)
        self.assertEqual(run_config["lr_scheduler"], "none")
        self.assertFalse(run_config["mixed_precision"])
        self.assertTrue(run_config["augmentation_applied_to_training_only"])
        self.assertEqual(checkpoint["augmentation"], "light")
        self.assertEqual(checkpoint["augmentation_seed"], 10_007)
        self.assertEqual(run_config["weight_decay"], 0.05)
        self.assertEqual(checkpoint["weight_decay"], 0.05)


class CrossValidationSmokeTests(unittest.TestCase):
    def test_runs_all_folds_and_epochs_with_synthetic_data(self) -> None:
        records = [
            record(
                f"subject-{label}-{index}",
                f"subject-{label}-{index}_MR1",
                label,
            )
            for label in (0, 1)
            for index in range(6)
        ]
        preprocessing = PreprocessingConfig(
            method="baseline",
            clip_percentiles=(1.0, 99.0),
            clip_values=None,
            brain_mean=None,
            brain_std=None,
            clahe_kernel_size=32,
            clahe_clip_limit=0.01,
            fit_split="train",
            fit_subject_count=8,
            samples_per_subject=100,
            random_seed=42,
            train_subjects_sha256="synthetic-train-only",
        )

        class SyntheticDataset(torch.utils.data.Dataset):
            augmentations = []

            def __init__(
                self,
                subset,
                _preprocessing,
                _input_size,
                augmentation="none",
                augmentation_seed=42,
            ):
                self.labels = [item.binary_label for item in subset]
                self.augmentation = augmentation
                self.augmentations.append(augmentation)

            def __len__(self):
                return len(self.labels)

            def __getitem__(self, index):
                label = self.labels[index]
                return torch.tensor([float(label)]), torch.tensor(float(label))

        args = Namespace(
            seed=99,
            fold_seed=42,
            model_seed=43,
            augmentation="light",
            augmentation_seed=10_042,
            folds=3,
            preprocessing="baseline",
            output_dir=Path("."),
            wandb_project="test",
            wandb=False,
            model="ResNet18",
            learning_rate=1e-2,
            batch_size=2,
            optimizer="SGD",
            weight_decay=None,
            lr_scheduler="cosine",
            scheduler_start_epoch=1,
            mixed_precision=False,
            dropout=0.2,
            input_size=1,
            epochs=2,
            selection_metric="val_auc",
        )
        with TemporaryDirectory() as output_dir:
            args.output_dir = Path(output_dir)
            with (
                patch("src.models.cross_validation.load_split_records", return_value=records),
                patch(
                    "src.models.cross_validation.grouped_folds",
                    wraps=grouped_folds,
                ) as make_folds,
                patch("src.models.cross_validation.fit_preprocessing", return_value=preprocessing),
                patch("src.models.cross_validation.SubjectMRIDataset", SyntheticDataset),
                patch(
                    "src.models.cross_validation.create_model",
                    side_effect=lambda *_, **__: torch.nn.Linear(1, 1),
                ) as create_model,
            ):
                run_dir = run_cross_validation(args)

            self.assertTrue((run_dir / "best_cv_models.pt").is_file())
            run_config = json.loads((run_dir / "run_config.json").read_text())
            self.assertEqual(run_config["weight_decay"], 0.0)
            self.assertEqual(run_config["fold_seed"], 42)
            self.assertEqual(run_config["model_seed"], 43)
            self.assertEqual(run_config["training_shuffle_seed"], 42)
            self.assertEqual(run_config["lr_scheduler"], "cosine")
            self.assertEqual(run_config["scheduler_start_epoch"], 1)
            self.assertTrue(run_config["augmentation_applied_to_training_only"])
            self.assertGreater(run_config["duration_seconds"], 0)
            self.assertEqual(
                SyntheticDataset.augmentations,
                ["light", "none"] * args.folds,
            )
            make_folds.assert_called_once_with(records, args.folds, 42)
            metrics = [
                line
                for line in (run_dir / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(metrics), args.epochs)
            epoch_learning_rates = [
                json.loads(line)["learning_rate"] for line in metrics
            ]
            self.assertLess(epoch_learning_rates[1], epoch_learning_rates[0])
            self.assertEqual(create_model.call_count, args.folds)
            epoch_metrics = json.loads(metrics[0])
            self.assertIn("fold_1_val_auc", epoch_metrics)
            self.assertIn("fold_3_val_f1", epoch_metrics)


if __name__ == "__main__":
    unittest.main()
