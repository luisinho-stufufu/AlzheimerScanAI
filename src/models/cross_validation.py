"""Run leakage-safe subject-grouped cross-validation for W&B sweeps."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from src.data.mri_volumes import (
    PROJECT_ROOT,
    load_split_records,
    validate_subject_splits,
)
from src.data.preprocessing import METHODS, PreprocessingConfig, fit_preprocessing
from src.data.torch_dataset import SubjectMRIDataset
from src.models.metrics import binary_metrics
from src.models.networks import MODEL_NAMES, create_model
from src.models.train import make_optimizer, make_scheduler, run_epoch, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessing", choices=METHODS, default="zscore_clip")
    parser.add_argument("--model", choices=MODEL_NAMES, default="ResNet18")
    parser.add_argument("--learning-rate", "--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler", choices=("none", "cosine"), default="none")
    parser.add_argument("--scheduler-start-epoch", type=int, default=6)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=2)
    parser.add_argument("--optimizer", choices=("Adam", "AdamW", "SGD"), default="AdamW")
    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--input-size", type=int, default=64)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold-seed", type=int, default=None)
    parser.add_argument("--model-seed", type=int, default=None)
    parser.add_argument("--augmentation", choices=("none", "light"), default="none")
    parser.add_argument("--augmentation-seed", type=int, default=None)
    parser.add_argument("--selection-metric", choices=("val_f1", "val_auc"), default="val_auc")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/cross_validation")
    parser.add_argument("--wandb-project", default="AlzheimerScanAI")
    parser.add_argument("--wandb", action="store_true")
    return parser.parse_args()


def grouped_folds(records, folds: int, seed: int):
    if folds < 2:
        raise ValueError("At least two cross-validation folds are required.")
    labels = np.asarray([record.binary_label for record in records], dtype=np.int64)
    groups = np.asarray([record.participant_id for record in records])
    if len(set(groups)) < folds:
        raise ValueError("There are fewer unique training subjects than requested folds.")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    indices = np.arange(len(records))
    result = []
    for train_indices, validation_indices in splitter.split(indices, labels, groups):
        train_groups = set(groups[train_indices])
        validation_groups = set(groups[validation_indices])
        if train_groups & validation_groups:
            raise RuntimeError("Subject leakage detected between cross-validation folds.")
        if np.unique(labels[train_indices]).size != 2 or np.unique(labels[validation_indices]).size != 2:
            raise ValueError("Every cross-validation train and validation fold must contain both classes.")
        result.append((train_indices, validation_indices))
    return result


def run_cross_validation(args: argparse.Namespace) -> Path:
    run_started_at = perf_counter()
    fold_seed = getattr(args, "fold_seed", None)
    fold_seed = args.seed if fold_seed is None else fold_seed
    model_seed = getattr(args, "model_seed", None)
    model_seed = fold_seed if model_seed is None else model_seed
    augmentation_seed = getattr(args, "augmentation_seed", None)
    augmentation_seed = fold_seed + 10_000 if augmentation_seed is None else augmentation_seed
    augmentation = getattr(args, "augmentation", "none")
    set_seed(fold_seed)
    records = load_split_records("train")
    validate_subject_splits({"train": records})
    folds = grouped_folds(records, args.folds, fold_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wandb_run = None
    if args.wandb or os.environ.get("WANDB_SWEEP_ID"):
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            config={
                "model": args.model,
                "learning_rate": args.learning_rate,
                "lr_scheduler": args.lr_scheduler,
                "scheduler_start_epoch": args.scheduler_start_epoch,
                "mixed_precision": args.mixed_precision,
                "batch_size": args.batch_size,
                "optimizer": args.optimizer,
                "weight_decay": args.weight_decay,
                "dropout": args.dropout,
                "preprocessing": args.preprocessing,
                "input_size": args.input_size,
                "epochs": args.epochs,
                "folds": args.folds,
                "seed": args.seed,
                "fold_seed": fold_seed,
                "model_seed": model_seed,
                "augmentation": augmentation,
                "augmentation_seed": augmentation_seed,
            },
        )
        config = wandb.config
        model_name = config.model
        learning_rate = float(config.learning_rate)
        lr_scheduler_name = config.lr_scheduler
        scheduler_start_epoch = int(config.scheduler_start_epoch)
        mixed_precision = bool(config.mixed_precision)
        batch_size = int(config.batch_size)
        optimizer_name = config.optimizer
        weight_decay = (
            None if config.weight_decay is None else float(config.weight_decay)
        )
        dropout = float(config.dropout)
    else:
        model_name = args.model
        learning_rate = args.learning_rate
        lr_scheduler_name = getattr(args, "lr_scheduler", "none")
        scheduler_start_epoch = getattr(args, "scheduler_start_epoch", 6)
        mixed_precision = getattr(args, "mixed_precision", False)
        batch_size = args.batch_size
        optimizer_name = args.optimizer
        weight_decay = args.weight_decay
        dropout = args.dropout

    print(
        "Data Leakage Prevention: cross-validation uses Train subjects only; "
        "StratifiedGroupKFold keeps every participant and visit in one fold; "
        "each fold fits its own preprocessing parameters on fold-Train only; "
        "official Validation/Test do not participate in sweep scoring."
    )
    fold_datasets = []
    fold_preprocessing = []
    for fold_index, (train_indices, validation_indices) in enumerate(folds, start=1):
        fold_train_records = [records[index] for index in train_indices]
        fold_validation_records = [records[index] for index in validation_indices]
        preprocessing = fit_preprocessing(
            fold_train_records,
            args.preprocessing,
            random_seed=fold_seed,
        )
        fold_preprocessing.append(preprocessing)
        fold_datasets.append(
            (
                SubjectMRIDataset(
                    fold_train_records,
                    preprocessing,
                    args.input_size,
                    augmentation=augmentation,
                    augmentation_seed=augmentation_seed + fold_index,
                ),
                SubjectMRIDataset(fold_validation_records, preprocessing, args.input_size),
                fold_train_records,
            )
        )
        print(
            f"Fold {fold_index}: train subjects="
            f"{len({record.participant_id for record in fold_train_records})}, "
            f"validation subjects="
            f"{len({record.participant_id for record in fold_validation_records})}, "
            f"preprocessing fit subjects={preprocessing.fit_subject_count}"
        )

    run_id = getattr(wandb_run, "id", None) or datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    run_name = getattr(wandb_run, "name", None) or f"{model_name}_{args.preprocessing}"
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name)
    run_dir = args.output_dir / f"{safe_name}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "model": model_name,
        "preprocessing": args.preprocessing,
        "brain_mask_applied": True,
        "baseline_definition": "original intensities inside brain mask; background zero",
        "learning_rate": learning_rate,
        "lr_scheduler": lr_scheduler_name,
        "scheduler_start_epoch": scheduler_start_epoch,
        "mixed_precision": mixed_precision,
        "batch_size": batch_size,
        "optimizer": optimizer_name,
        "dropout": dropout,
        "epochs": args.epochs,
        "input_size": args.input_size,
        "folds": args.folds,
        "seed": args.seed,
        "fold_seed": fold_seed,
        "model_seed": model_seed,
        "training_shuffle_seed": fold_seed,
        "augmentation": augmentation,
        "augmentation_seed": augmentation_seed,
        "augmentation_seed_by_fold": [
            augmentation_seed + index for index in range(1, args.folds + 1)
        ],
        "augmentation_applied_to_training_only": True,
        "official_validation_used_for_search": False,
        "official_test_used_for_search": False,
        "fold_train_subject_fingerprints": [
            preprocessing.train_subjects_sha256 for preprocessing in fold_preprocessing
        ],
    }
    fold_runners = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for fold_index, (train_dataset, validation_dataset, fold_train_records) in enumerate(
        fold_datasets, start=1
    ):
        train_labels = np.asarray([record.binary_label for record in fold_train_records])
        positives = int((train_labels == 1).sum())
        negatives = int((train_labels == 0).sum())
        if positives == 0 or negatives == 0:
            raise ValueError("Each fold training set must contain both classes.")
        train_generator = torch.Generator()
        train_generator.manual_seed(fold_seed + fold_index)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
            generator=train_generator,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        set_seed(model_seed + fold_index)
        model = create_model(
            model_name, dropout, input_size=args.input_size
        ).to(device)
        pos_weight = torch.tensor([negatives / positives], device=device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = make_optimizer(
            optimizer_name, model.parameters(), learning_rate, weight_decay
        )
        scheduler = make_scheduler(
            lr_scheduler_name, optimizer, args.epochs, scheduler_start_epoch
        )
        scaler = torch.amp.GradScaler(
            "cuda", enabled=mixed_precision and device.type == "cuda"
        )
        fold_runners.append(
            (
                model,
                train_loader,
                validation_loader,
                criterion,
                optimizer,
                scheduler,
                scaler,
            )
        )

    run_config["weight_decay"] = fold_runners[0][4].defaults["weight_decay"]
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    best_score = -float("inf")
    best_state = None
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file:
        for epoch in range(1, args.epochs + 1):
            fold_results = []
            epoch_learning_rate = fold_runners[0][4].param_groups[0]["lr"]
            for (
                model,
                train_loader,
                validation_loader,
                criterion,
                optimizer,
                scheduler,
                scaler,
            ) in fold_runners:
                train_loss, _, _ = run_epoch(
                    model,
                    train_loader,
                    criterion,
                    device,
                    optimizer,
                    mixed_precision,
                    scaler,
                )
                validation_loss, targets, probabilities = run_epoch(
                    model,
                    validation_loader,
                    criterion,
                    device,
                    optimizer=None,
                    mixed_precision=mixed_precision,
                )
                metrics = binary_metrics(targets, probabilities)
                fold_results.append((model, train_loss, validation_loss, metrics))
                if scheduler is not None and epoch >= scheduler_start_epoch:
                    scheduler.step()

            metric_names = ("accuracy", "precision", "recall", "specificity", "f1", "auc")
            averaged_metrics = {
                metric_name: float(np.nanmean([result[3][metric_name] for result in fold_results]))
                for metric_name in metric_names
            }
            log_values = {
                "epoch": epoch,
                "learning_rate": epoch_learning_rate,
                "cv_train_loss": float(np.mean([result[1] for result in fold_results])),
                "cv_val_loss": float(np.mean([result[2] for result in fold_results])),
                "cv_val_accuracy": averaged_metrics["accuracy"],
                "cv_val_precision": averaged_metrics["precision"],
                "cv_val_recall": averaged_metrics["recall"],
                "cv_val_specificity": averaged_metrics["specificity"],
                "cv_val_f1": averaged_metrics["f1"],
                "cv_val_auc": averaged_metrics["auc"],
                "train_loss": float(np.mean([result[1] for result in fold_results])),
                "val_loss": float(np.mean([result[2] for result in fold_results])),
                "val_accuracy": averaged_metrics["accuracy"],
                "val_precision": averaged_metrics["precision"],
                "val_recall": averaged_metrics["recall"],
                "val_f1": averaged_metrics["f1"],
                "val_auc": averaged_metrics["auc"],
            }
            for fold_index, (_, train_loss, validation_loss, metrics) in enumerate(
                fold_results, start=1
            ):
                log_values[f"fold_{fold_index}_train_loss"] = float(train_loss)
                log_values[f"fold_{fold_index}_val_loss"] = float(validation_loss)
                for metric_name, metric_value in metrics.items():
                    log_values[f"fold_{fold_index}_val_{metric_name}"] = float(
                        metric_value
                    )
            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"cv_train_loss={log_values['cv_train_loss']:.5f} | "
                f"cv_val_loss={log_values['cv_val_loss']:.5f} | "
                f"cv_val_f1={log_values['cv_val_f1']:.4f} | "
                f"cv_val_auc={log_values['cv_val_auc']:.4f}"
            )
            print(
                "  Fold ROC-AUC: "
                + " | ".join(
                    f"{index}={log_values[f'fold_{index}_val_auc']:.4f}"
                    for index in range(1, args.folds + 1)
                )
            )
            metrics_file.write(json.dumps(log_values, allow_nan=False) + "\n")
            metrics_file.flush()
            if wandb_run is not None:
                import wandb

                wandb.log(log_values, step=epoch)
            score_name = args.selection_metric.removeprefix("val_")
            score = averaged_metrics[score_name]
            if not np.isfinite(score):
                raise ValueError(f"Cross-validation {args.selection_metric} is not finite.")
            if score > best_score:
                best_score = score
                best_state = [
                    copy.deepcopy(result[0].state_dict()) for result in fold_results
                ]

    if best_state is None:
        raise RuntimeError("Cross-validation did not produce a finite selection metric.")
    run_config["duration_seconds"] = perf_counter() - run_started_at
    run_config["peak_gpu_memory_bytes"] = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    if wandb_run is not None:
        score_name = args.selection_metric.removeprefix("val_")
        wandb_run.summary[f"cv_val_{score_name}"] = best_score
        wandb_run.summary["best_cv_score"] = best_score
        wandb_run.summary["duration_seconds"] = run_config["duration_seconds"]
        if run_config["peak_gpu_memory_bytes"] is not None:
            wandb_run.summary["peak_gpu_memory_bytes"] = run_config[
                "peak_gpu_memory_bytes"
            ]
        wandb_run.finish()
    torch.save(
        {
            "fold_model_state_dicts": best_state,
            "model_name": model_name,
            "dropout": dropout,
            "input_size": args.input_size,
            "preprocessing_configs": [asdict(item) for item in fold_preprocessing],
            "preprocessing_method": args.preprocessing,
            "selection_metric": args.selection_metric,
            "best_cross_validation_score": best_score,
            "folds": args.folds,
            "seed": args.seed,
            "fold_seed": fold_seed,
            "model_seed": model_seed,
            "lr_scheduler": lr_scheduler_name,
            "scheduler_start_epoch": scheduler_start_epoch,
            "mixed_precision": mixed_precision,
        },
        run_dir / "best_cv_models.pt",
    )
    print(f"Best grouped-CV {args.selection_metric}: {best_score:.5f}")
    print(
        f"Run duration: {run_config['duration_seconds']:.1f}s | "
        f"peak GPU memory allocated: {run_config['peak_gpu_memory_bytes']}"
    )
    print(f"Cross-validation artifacts saved: {run_dir}")
    return run_dir


def main() -> None:
    args = parse_args()
    if args.learning_rate <= 0 or args.batch_size <= 0 or args.epochs <= 0:
        raise ValueError("Learning rate, batch size, and epochs must be positive.")
    if not 0 <= args.dropout < 1:
        raise ValueError("Dropout must be in [0, 1).")
    if args.weight_decay is not None and args.weight_decay < 0:
        raise ValueError("Weight decay must be non-negative.")
    if args.lr_scheduler == "cosine" and not (
        1 <= args.scheduler_start_epoch < args.epochs
    ):
        raise ValueError(
            "Cosine scheduler start epoch must be between 1 and epochs - 1."
        )
    run_cross_validation(args)


if __name__ == "__main__":
    main()
