"""Evaluate a saved MONAI 3D classifier on one subject-level split."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.mri_volumes import PROJECT_ROOT, load_split_records, validate_subject_splits
from src.data.preprocessing import PreprocessingConfig
from src.data.torch_dataset import SubjectMRIDataset
from src.models.metrics import binary_metrics, select_youden_threshold
from src.models.networks import create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/evaluation")
    parser.add_argument(
        "--select-threshold-youden",
        action="store_true",
        help="Select the threshold maximizing Youden's J; Validation only.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def verify_test_grouping() -> None:
    train_records = load_split_records("train")
    validation_records = load_split_records("validation")
    test_records = load_split_records("test")
    validate_subject_splits(
        {"train": train_records, "validation": validation_records, "test": test_records}
    )


def evaluate(
    checkpoint_path: Path,
    split: str,
    output_dir: Path,
    threshold: float = 0.5,
    select_threshold_youden: bool = False,
) -> dict[str, Any]:
    if select_threshold_youden and split != "validation":
        raise ValueError("The operating threshold can only be selected on Validation.")
    if split == "test":
        verify_test_grouping()
        print(
            "Data Leakage Prevention: this is a final held-out Test evaluation. "
            "Do not use these results to select preprocessing, thresholds, or hyperparameters."
        )
    else:
        print(
            "Data Leakage Prevention: Validation is used for model selection; "
            "do not treat it as an unbiased final performance estimate."
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    preprocessing = PreprocessingConfig(**checkpoint["preprocessing"])
    if preprocessing.fit_split != "train":
        raise ValueError("Checkpoint preprocessing parameters were not fitted on Train.")
    records = load_split_records(split)
    dataset = SubjectMRIDataset(
        records,
        preprocessing,
        input_size=int(checkpoint["input_size"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(
        checkpoint["model_name"],
        float(checkpoint["dropout"]),
        input_size=int(checkpoint["input_size"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for volumes, labels in loader:
            logits = model(volumes.to(device)).reshape(-1)
            targets.append(labels.numpy())
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    all_targets = np.concatenate(targets)
    all_probabilities = np.concatenate(probabilities)
    threshold_method = "fixed"
    if select_threshold_youden:
        threshold = select_youden_threshold(all_targets, all_probabilities)
        threshold_method = "validation_max_youden_j"
    metrics = binary_metrics(all_targets, all_probabilities, threshold)
    report = {
        "split": split,
        "subjects": len(records),
        "task": "CDR 0 vs CDR > 0 (research classification; not an Alzheimer diagnosis)",
        "model": checkpoint["model_name"],
        "preprocessing": checkpoint["preprocessing_method"],
        "training_fitted_preprocessing_subject_fingerprint": preprocessing.train_subjects_sha256,
        "best_validation_selection_metric": checkpoint["selection_metric"],
        "best_validation_score": checkpoint["best_validation_score"],
        "decision_threshold": threshold,
        "threshold_selection_method": threshold_method,
        "confusion_matrix": {
            "true_positive": metrics["tp"],
            "true_negative": metrics["tn"],
            "false_positive": metrics["fp"],
            "false_negative": metrics["fn"],
        },
        "metrics": {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall_sensitivity": metrics["sensitivity"],
            "specificity": metrics["specificity"],
            "f1_score": metrics["f1"],
            "roc_auc": metrics["auc"],
        },
    }
    print(f"Evaluation split: {split} | subjects: {len(records)}")
    print(
        "Confusion matrix: "
        f"TP={metrics['tp']} TN={metrics['tn']} FP={metrics['fp']} FN={metrics['fn']}"
    )
    print(
        f"Accuracy={metrics['accuracy']:.4f} | Precision={metrics['precision']:.4f} | "
        f"Recall/Sensitivity={metrics['sensitivity']:.4f} | "
        f"Specificity={metrics['specificity']:.4f} | F1={metrics['f1']:.4f} | "
        f"ROC-AUC={metrics['auc']:.4f}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_checkpoint = re.sub(r"[^A-Za-z0-9_.-]+", "_", checkpoint_path.parent.name)
    report_path = output_dir / f"{safe_checkpoint}_{split}.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Evaluation report: {report_path}")
    return report


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {args.checkpoint}")
    if not 0 <= args.threshold <= 1:
        raise ValueError("Decision threshold must lie in [0, 1].")
    evaluate(
        args.checkpoint,
        args.split,
        args.output_dir,
        threshold=args.threshold,
        select_threshold_youden=args.select_threshold_youden,
    )


if __name__ == "__main__":
    main()
