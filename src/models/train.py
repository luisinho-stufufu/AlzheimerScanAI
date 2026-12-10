"""Train a MONAI 3D binary classifier using subject-level manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections.abc import Iterable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.mri_volumes import (
    MRIRecord,
    PROJECT_ROOT,
    load_split_records,
    validate_subject_splits,
)
from src.data.preprocessing import (
    METHODS,
    PreprocessingConfig,
    fit_preprocessing,
)
from src.data.torch_dataset import SubjectMRIDataset
from src.models.metrics import binary_metrics
from src.models.networks import MODEL_NAMES, create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessing", choices=METHODS, default="zscore_clip")
    parser.add_argument("--model", choices=MODEL_NAMES, default="ResNet18")
    parser.add_argument("--learning-rate", "--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler", choices=("none", "cosine"), default="none")
    parser.add_argument("--scheduler-start-epoch", type=int, default=6)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=1)
    parser.add_argument("--optimizer", choices=("Adam", "AdamW", "SGD"), default="AdamW")
    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augmentation", choices=("none", "light"), default="none")
    parser.add_argument("--augmentation-seed", type=int, default=None)
    parser.add_argument("--selection-metric", choices=("val_f1", "val_auc"), default="val_auc")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/training")
    parser.add_argument("--wandb-project", default="AlzheimerScanAI")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_records() -> dict[str, list[MRIRecord]]:
    records = {
        "train": load_split_records("train"),
        "validation": load_split_records("validation"),
    }
    validate_subject_splits(records)
    train_validation_ids = {
        record.participant_id
        for split_records in records.values()
        for record in split_records
    }
    test_manifest = PROJECT_ROOT / "data/processed/binary_cdr/splits/test.csv"
    if not test_manifest.is_file():
        raise FileNotFoundError(f"Split manifest not found: {test_manifest}")
    with test_manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"participant_id", "session_id"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"Test manifest is missing subject identifiers: {test_manifest}")
        for row in reader:
            participant_id = row["participant_id"]
            session_subject = re.sub(r"_MR\d+$", "", row["session_id"])
            if not participant_id or session_subject != participant_id:
                raise ValueError(f"Invalid subject/session identifier in {test_manifest}.")
            if participant_id in train_validation_ids:
                raise ValueError(
                    f"Test subject {participant_id} overlaps with Train or Validation."
                )
    return records


def get_preprocessing_config(
    train_records: list[MRIRecord], method: str, output_dir: Path, seed: int
) -> PreprocessingConfig:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / f"preprocessing_{method}.json"
    subject_ids = sorted({record.participant_id for record in train_records})
    subject_hash = hashlib.sha256("\n".join(subject_ids).encode("utf-8")).hexdigest()
    if config_path.is_file():
        config = PreprocessingConfig.load(config_path)
        if (
            config.fit_split != "train"
            or config.train_subjects_sha256 != subject_hash
            or config.random_seed != seed
        ):
            raise ValueError(
                f"Existing preprocessing parameters do not match the training subjects "
                f"or seed: {config_path}"
            )
        return config
    config = fit_preprocessing(
        train_records,
        method,
        random_seed=seed,
    )
    config.save(config_path)
    return config


def make_optimizer(
    name: str,
    parameters: Iterable[torch.nn.Parameter],
    learning_rate: float,
    weight_decay: float | None = None,
) -> torch.optim.Optimizer:
    optimizer_kwargs = {"lr": learning_rate}
    if weight_decay is not None:
        optimizer_kwargs["weight_decay"] = weight_decay
    if name == "Adam":
        return torch.optim.Adam(parameters, **optimizer_kwargs)
    if name == "AdamW":
        return torch.optim.AdamW(parameters, **optimizer_kwargs)
    if name == "SGD":
        return torch.optim.SGD(parameters, momentum=0.9, **optimizer_kwargs)
    raise ValueError(f"Unknown optimizer {name!r}.")


def make_scheduler(
    name: str,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    start_epoch: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    if name == "none":
        return None
    if name == "cosine":
        if start_epoch < 1 or start_epoch >= epochs:
            raise ValueError(
                "Cosine scheduler start epoch must be between 1 and epochs - 1."
            )
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs - start_epoch,
            eta_min=optimizer.defaults["lr"] * 0.01,
        )
    raise ValueError(f"Unknown learning-rate scheduler {name!r}.")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    mixed_precision: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    training = optimizer is not None
    amp_enabled = mixed_precision and device.type == "cuda"
    if training and amp_enabled and scaler is None:
        raise ValueError("A gradient scaler is required for mixed-precision training.")
    model.train(training)
    losses: list[float] = []
    targets_all: list[np.ndarray] = []
    probabilities_all: list[np.ndarray] = []
    with torch.set_grad_enabled(training):
        for volumes, targets in loader:
            volumes = volumes.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(volumes).reshape(-1)
                loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            losses.append(float(loss.detach().cpu()) * targets.numel())
            targets_all.append(targets.detach().cpu().numpy())
            probabilities_all.append(torch.sigmoid(logits).detach().cpu().numpy())
    total_subjects = sum(len(values) for values in targets_all)
    if total_subjects == 0:
        raise ValueError("A training or validation loader is empty.")
    return (
        sum(losses) / total_subjects,
        np.concatenate(targets_all),
        np.concatenate(probabilities_all),
    )


def run_training(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    augmentation_seed = args.augmentation_seed
    augmentation_seed = args.seed + 10_000 if augmentation_seed is None else augmentation_seed
    records = load_records()
    train_records, val_records = records["train"], records["validation"]
    train_labels = np.asarray([record.binary_label for record in train_records])
    positives = int((train_labels == 1).sum())
    negatives = int((train_labels == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("Training data must contain both CDR classes.")

    print(
        "Data Leakage Prevention: subject-level split IDs are disjoint; preprocessing "
        "percentiles and statistics are fitted on Train only; Validation selects the "
        "checkpoint; Test labels and images are not used during training (only IDs "
        "are checked for overlap)."
    )
    preprocessing = get_preprocessing_config(
        train_records, args.preprocessing, args.output_dir, args.seed
    )
    print(
        f"Preprocessing fit split: {preprocessing.fit_split} | "
        f"subjects={preprocessing.fit_subject_count} | "
        f"training subject fingerprint={preprocessing.train_subjects_sha256}"
    )
    if preprocessing.clip_values is not None:
        print(
            f"Training-fitted clipping bounds: {preprocessing.clip_values} | "
            f"training-fitted brain mean/std: {preprocessing.brain_mean}/{preprocessing.brain_std}"
        )

    train_dataset = SubjectMRIDataset(
        train_records,
        preprocessing,
        input_size=args.input_size,
        augmentation=args.augmentation,
        augmentation_seed=augmentation_seed,
    )
    val_dataset = SubjectMRIDataset(
        val_records, preprocessing, input_size=args.input_size
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    lr_scheduler_name = args.lr_scheduler
    scheduler_start_epoch = args.scheduler_start_epoch
    mixed_precision = args.mixed_precision
    optimizer_name = args.optimizer
    weight_decay = getattr(args, "weight_decay", None)
    model_name = args.model
    dropout = args.dropout
    wandb_run = None
    if args.wandb or os.environ.get("WANDB_SWEEP_ID"):
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            config={
                "model": model_name,
                "learning_rate": learning_rate,
                "lr_scheduler": lr_scheduler_name,
                "scheduler_start_epoch": scheduler_start_epoch,
                "mixed_precision": mixed_precision,
                "batch_size": batch_size,
                "optimizer": optimizer_name,
                "weight_decay": weight_decay,
                "dropout": dropout,
                "preprocessing": args.preprocessing,
                "input_size": args.input_size,
                "epochs": args.epochs,
                "seed": args.seed,
                "augmentation": args.augmentation,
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
        weight_decay = getattr(config, "weight_decay", None)
        dropout = float(config.dropout)

    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = create_model(model_name, dropout, input_size=args.input_size).to(device)
    pos_weight = torch.tensor([negatives / positives], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = make_optimizer(
        optimizer_name,
        model.parameters(),
        learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = make_scheduler(
        lr_scheduler_name, optimizer, args.epochs, scheduler_start_epoch
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=mixed_precision and device.type == "cuda"
    )

    run_name = getattr(wandb_run, "name", None) or (
        f"{model_name}_{args.preprocessing}_{args.seed}"
    )
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name)
    run_id = getattr(wandb_run, "id", None) or datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    run_dir = args.output_dir / f"{safe_name}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "model": model_name,
        "preprocessing": args.preprocessing,
        "learning_rate": learning_rate,
        "lr_scheduler": lr_scheduler_name,
        "scheduler_start_epoch": scheduler_start_epoch,
        "mixed_precision": mixed_precision,
        "batch_size": batch_size,
        "optimizer": optimizer_name,
        "dropout": dropout,
        "epochs": args.epochs,
        "input_size": args.input_size,
        "seed": args.seed,
        "augmentation": args.augmentation,
        "augmentation_seed": augmentation_seed,
        "weight_decay": weight_decay if weight_decay is not None else 0.0,
        "augmentation_applied_to_training_only": True,
        "training_shuffle_seed": args.seed,
        "selection_metric": args.selection_metric,
        "positive_class_pos_weight": negatives / positives,
        "train_subject_count": len({record.participant_id for record in train_records}),
        "train_class_counts": {
            "cdr_0": negatives,
            "cdr_gt_0": positives,
        },
        "validation_subject_count": len({record.participant_id for record in val_records}),
        "training_subject_fingerprint": preprocessing.train_subjects_sha256,
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    best_score = -float("inf")
    checkpoint_path = run_dir / "best_model.pt"
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file:
        for epoch in range(1, args.epochs + 1):
            epoch_learning_rate = optimizer.param_groups[0]["lr"]
            train_loss, _, _ = run_epoch(
                model, train_loader, criterion, device, optimizer, mixed_precision, scaler
            )
            val_loss, val_targets, val_probabilities = run_epoch(
                model,
                val_loader,
                criterion,
                device,
                optimizer=None,
                mixed_precision=mixed_precision,
            )
            metrics = binary_metrics(val_targets, val_probabilities)
            log_values = {
                "epoch": epoch,
                "learning_rate": epoch_learning_rate,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": metrics["accuracy"],
                "val_f1": metrics["f1"],
                "val_precision": metrics["precision"],
                "val_recall": metrics["recall"],
                "val_auc": metrics["auc"],
                "val_specificity": metrics["specificity"],
                "val_tp": metrics["tp"],
                "val_tn": metrics["tn"],
                "val_fp": metrics["fp"],
                "val_fn": metrics["fn"],
            }
            print(
                f"Epoch {epoch:03d}/{args.epochs} | train_loss={train_loss:.5f} | "
                f"val_loss={val_loss:.5f} | val_accuracy={metrics['accuracy']:.4f} | "
                f"val_f1={metrics['f1']:.4f} | val_auc={metrics['auc']:.4f}"
            )
            metrics_file.write(json.dumps(log_values, allow_nan=False) + "\n")
            metrics_file.flush()
            if wandb_run is not None:
                import wandb

                wandb.log(log_values, step=epoch)

            score = metrics[args.selection_metric.removeprefix("val_")]
            if not np.isfinite(score):
                raise ValueError(f"Validation metric {args.selection_metric} is not finite.")
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_name": model_name,
                        "dropout": dropout,
                        "input_size": args.input_size,
                        "optimizer": optimizer_name,
                        "learning_rate": learning_rate,
                        "weight_decay": weight_decay if weight_decay is not None else 0.0,
                        "preprocessing": asdict(preprocessing),
                        "preprocessing_method": args.preprocessing,
                        "selection_metric": args.selection_metric,
                        "best_validation_score": best_score,
                        "positive_class_pos_weight": negatives / positives,
                        "seed": args.seed,
                        "augmentation": args.augmentation,
                        "augmentation_seed": augmentation_seed,
                        "lr_scheduler": lr_scheduler_name,
                        "scheduler_start_epoch": scheduler_start_epoch,
                        "mixed_precision": mixed_precision,
                    },
                    checkpoint_path,
                )
            if scheduler is not None and epoch >= scheduler_start_epoch:
                scheduler.step()
    if wandb_run is not None:
        wandb_run.summary["best_validation_score"] = best_score
        wandb_run.summary["checkpoint"] = str(checkpoint_path)
        wandb_run.finish()
    print(f"Best validation {args.selection_metric}: {best_score:.5f}")
    print(f"Checkpoint saved: {checkpoint_path}")
    return checkpoint_path


def main() -> None:
    args = parse_args()
    if args.learning_rate <= 0 or args.batch_size <= 0 or args.epochs <= 0:
        raise ValueError("Learning rate, batch size, and epochs must be positive.")
    if args.weight_decay is not None and args.weight_decay < 0:
        raise ValueError("Weight decay must be non-negative.")
    if args.lr_scheduler == "cosine" and not (
        1 <= args.scheduler_start_epoch < args.epochs
    ):
        raise ValueError(
            "Cosine scheduler start epoch must be between 1 and epochs - 1."
        )
    if not 0 <= args.dropout < 1:
        raise ValueError("Dropout must be in [0, 1).")
    run_training(args)


if __name__ == "__main__":
    main()
