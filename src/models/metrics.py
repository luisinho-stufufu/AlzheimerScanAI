"""Binary classification metrics for CDR 0 versus CDR greater than zero."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if targets.size == 0 or targets.shape != probabilities.shape:
        raise ValueError("Targets and probabilities must be non-empty arrays of equal size.")
    if not np.isin(targets, (0, 1)).all() or not np.isfinite(probabilities).all():
        raise ValueError("Binary labels and finite probabilities are required.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted probabilities must lie in [0, 1].")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be finite and lie in [0, 1].")
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=(0, 1)).ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "sensitivity": float(recall_score(targets, predictions, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "auc": float(roc_auc_score(targets, probabilities))
        if np.unique(targets).size == 2
        else float("nan"),
    }


def select_youden_threshold(targets: np.ndarray, probabilities: np.ndarray) -> float:
    """Choose the Validation threshold maximizing sensitivity + specificity - 1."""
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if targets.size == 0 or targets.shape != probabilities.shape:
        raise ValueError("Targets and probabilities must be non-empty arrays of equal size.")
    if not np.isin(targets, (0, 1)).all() or np.unique(targets).size != 2:
        raise ValueError("Threshold selection requires both binary classes.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Finite predicted probabilities in [0, 1] are required.")

    candidates = np.unique(np.concatenate(([0.0, 1.0], probabilities)))
    scores = []
    for threshold in candidates:
        predictions = probabilities >= threshold
        positives = targets == 1
        negatives = targets == 0
        sensitivity = np.mean(predictions[positives])
        specificity = np.mean(~predictions[negatives])
        scores.append(sensitivity + specificity - 1)

    best_score = max(scores)
    tied_thresholds = [
        float(threshold)
        for threshold, score in zip(candidates, scores, strict=True)
        if score == best_score
    ]
    return min(tied_thresholds, key=lambda threshold: (abs(threshold - 0.5), threshold))
