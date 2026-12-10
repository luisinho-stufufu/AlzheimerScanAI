"""Small allowlisted knowledge base for grounded chatbot explanations."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class KnowledgeSource:
    source_id: str
    title: str
    reference: str
    content: str


KNOWLEDGE_SOURCES = (
    KnowledgeSource(
        source_id="project_scope",
        title="Project scope and CDR task",
        reference="docs/PROJECT_CONTEXT.md",
        content=(
            "This is a research prototype for binary classification of CDR 0 "
            "versus CDR greater than 0 from T1 MRI. A CDR value greater than "
            "zero describes impairment on that scale and is not, by itself, "
            "an etiologically confirmed Alzheimer disease diagnosis. The "
            "system is not an autonomous diagnostic tool."
        ),
    ),
    KnowledgeSource(
        source_id="model_decision",
        title="Frozen model decision rule",
        reference="docs/experiments/004_final_evaluation_2026-11-21.md",
        content=(
            "The frozen 3D ResNet18 outputs a raw sigmoid score for the "
            "CDR-greater-than-zero class. The app compares that score with "
            "the fixed Validation-selected decision threshold to assign the "
            "binary model class. The score is not calibrated as a clinical "
            "probability. The decision rule explains the assigned class, not "
            "a clinical cause."
        ),
    ),
    KnowledgeSource(
        source_id="gradcam_limits",
        title="Grad-CAM interpretation limits",
        reference="docs/experiments/005_gradcam_demo_2026-11-22.md",
        content=(
            "Grad-CAM is exploratory model saliency. It is not a lesion "
            "segmentation and does not establish causality, an affected "
            "anatomical region, or clinical relevance. The layer3 feature "
            "grid is 8 by 8 by 8 for the 64-cubed model input. Interpolating "
            "the map for display does not recover spatial detail. Stability "
            "to a small input perturbation does not establish explanation "
            "fidelity. If a regional Grad-CAM summary is supplied, its mean "
            "over a FreeSurfer aseg label (for example hippocampus, amygdala, "
            "thalamus, or ventricles) is a descriptive aggregation of the "
            "normalized saliency map, not evidence that the structure is "
            "abnormal, causal, clinically important, or accurately segmented."
        ),
    ),
    KnowledgeSource(
        source_id="preprocessing",
        title="MRI preprocessing",
        reference="docs/notes/mri-normalization.md",
        content=(
            "The baseline uses masked z-score preprocessing with percentile "
            "clipping. Fitted clipping and normalization statistics come "
            "from training data only and are reused for evaluation data. "
            "Preprocessing consistency is required when interpreting a "
            "model score."
        ),
    ),
)


def _tokens(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    ascii_text = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    return set(re.findall(r"[a-z0-9]+", ascii_text))


def retrieve_knowledge(question: str, limit: int = 3) -> tuple[KnowledgeSource, ...]:
    """Return a deterministic, allowlisted set of relevant source snippets."""
    if limit <= 0:
        raise ValueError("Knowledge retrieval limit must be positive.")
    question_tokens = _tokens(question)
    ranked = []
    for source in KNOWLEDGE_SOURCES:
        source_tokens = _tokens(f"{source.title} {source.content}")
        overlap = question_tokens & source_tokens
        ranked.append((len(overlap), source.source_id, source))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    relevant = [source for score, _, source in ranked if score > 0][:limit]
    return tuple(relevant)
