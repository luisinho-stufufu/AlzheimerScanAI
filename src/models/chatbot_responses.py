"""Deterministic, model-grounded responses for the research demo."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class ROIAttribution:
    structure: str
    voxel_count: int
    mean_normalized_gradcam: float
    cam_mass_fraction: float = 0.0
    brain_volume_fraction: float = 0.0
    saliency_enrichment: float = 0.0


@dataclass(frozen=True)
class ModelResult:
    predicted_label: int
    score_cdr_gt_0: float
    threshold: float
    gradcam_layer: str = "layer3"
    roi_attributions: tuple[ROIAttribution, ...] = ()


def _normalize_question(question: str) -> str:
    normalized = unicodedata.normalize("NFKD", question.casefold())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def requires_deterministic_safety_response(question: str) -> bool:
    """Keep clinical/diagnostic requests out of the generative path."""
    text = _normalize_question(question)
    restricted_terms = (
        "alzheimer",
        "diagnost",
        "lesion",
        "danad",
        "tratamiento",
        "sintoma",
        "enfermedad",
        "zona afectada",
        "diagnosis",
        "injury",
        "damage",
        "treatment",
        "symptom",
        "disease",
        "affected area",
    )
    return any(term in text for term in restricted_terms)


def explain_question(question: str, result: ModelResult) -> str:
    """Answer supported questions from validated model fields only."""
    if result.predicted_label not in (0, 1):
        raise ValueError("Predicted label must be binary.")
    if not math.isfinite(result.score_cdr_gt_0) or not 0 <= result.score_cdr_gt_0 <= 1:
        raise ValueError("Model score must be finite and lie in [0, 1].")
    if not math.isfinite(result.threshold) or not 0 <= result.threshold <= 1:
        raise ValueError("Decision threshold must be finite and lie in [0, 1].")
    if result.predicted_label != int(result.score_cdr_gt_0 >= result.threshold):
        raise ValueError("Predicted label does not match the score and threshold.")
    if result.gradcam_layer not in ("layer2", "layer3", "layer4"):
        raise ValueError("Grad-CAM layer is not supported.")

    text = _normalize_question(question)
    if not text.strip():
        return "Please ask a question about the model output."

    if requires_deterministic_safety_response(question):
        return (
            "This prototype cannot determine a diagnosis, lesion, or treatment. "
            "CDR > 0 does not confirm Alzheimer disease; consult a healthcare "
            "professional for clinical assessment."
        )

    if any(
        term in text
        for term in (
            "gradcam",
            "map",
            "heatmap",
            "zone",
            "region",
            "mapa",
            "zona",
        )
    ):
        return (
            f"The {result.gradcam_layer} Grad-CAM is an exploratory saliency "
            "visualization for this prediction. It does not identify a lesion, "
            "establish causality, or confirm that a region is affected. "
            "Resampling the map for display does not add spatial detail."
        )

    if any(
        term in text
        for term in (
            "why",
            "because",
            "class",
            "classif",
            "predict",
            "score",
            "threshold",
            "result",
            "por que",
            "porque",
            "clasific",
            "predic",
            "umbral",
            "cdr",
        )
    ):
        predicted_class = "CDR > 0" if result.predicted_label else "CDR 0"
        relation = "met or exceeded" if result.predicted_label else "was below"
        return (
            f"The model assigned class {predicted_class} because its raw sigmoid "
            f"score for CDR > 0 ({result.score_cdr_gt_0:.4f}) {relation} the "
            f"decision threshold ({result.threshold:.4f}). The score is not "
            "calibrated, and this decision rule does not provide a clinical "
            "cause for the classification."
        )

    return (
        "I can explain the assigned class, the score versus the threshold, and "
        "the limitations of Grad-CAM. I cannot infer findings that are not "
        "included in the model output."
    )
