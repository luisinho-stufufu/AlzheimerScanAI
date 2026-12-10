"""Local, allowlisted knowledge base with deterministic hybrid lexical retrieval."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class KnowledgeSource:
    source_id: str
    title: str
    reference: str
    content: str
    keywords: tuple[str, ...] = ()


KNOWLEDGE_SOURCES = (
    KnowledgeSource(
        source_id="project_scope",
        title="Project scope and CDR task",
        reference="PROJECT_CONTEXT.md",
        content=(
            "This is a research prototype for binary classification of CDR 0 "
            "versus CDR greater than 0 from T1 MRI. CDR greater than zero "
            "describes impairment on that scale and is not, by itself, an "
            "etiologically confirmed Alzheimer disease diagnosis. The system "
            "is not an autonomous diagnostic tool."
        ),
        keywords=("deterioro cognitivo", "demencia", "alzheimer", "diagnostico"),
    ),
    KnowledgeSource(
        source_id="model_decision",
        title="Frozen model decision rule",
        reference="docs/experiments/004_final_evaluation_2026-11-21.md",
        content=(
            "The frozen 3D ResNet18 outputs a raw sigmoid score for the "
            "CDR-greater-than-zero class. The app compares that score with the "
            "fixed Validation-selected decision threshold to assign the "
            "binary model class. The score is not calibrated as a clinical "
            "probability. The decision rule explains the assigned class, not "
            "a clinical cause."
        ),
        keywords=("puntuacion", "probabilidad", "umbral", "clasificacion"),
    ),
    KnowledgeSource(
        source_id="preprocessing",
        title="MRI preprocessing",
        reference="docs/notes/mri-normalization.md",
        content=(
            "The baseline uses masked z-score preprocessing with percentile "
            "clipping. Fitted clipping and normalization statistics come from "
            "training data only and are reused for evaluation data. "
            "Preprocessing consistency is required when interpreting a model "
            "score."
        ),
        keywords=(
            "normalizacion",
            "normalize",
            "normalized",
            "normalization",
            "zscore",
            "intensity",
            "intensities",
            "intensidad",
            "intensidades",
            "normalizar",
            "preprocesamiento",
        ),
    ),
    KnowledgeSource(
        source_id="three_dimensional_input",
        title="3D MRI input and display slices",
        reference="demo/README.md",
        content=(
            "The classifier processes a full 3D T1 MRI volume. Axial, coronal, "
            "and sagittal slices are display views of that volume; they are "
            "not three independent model inputs. The displayed MRI and "
            "attribution are resampled for visualization."
        ),
        keywords=("resonancia", "volumen", "cortes", "axial", "coronal", "sagital"),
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
            "fidelity."
        ),
        keywords=("gradcam", "grad-cam", "heatmap", "mapa de calor", "saliencia"),
    ),
    KnowledgeSource(
        source_id="alternative_explanations",
        title="LayerCAM, Guided Grad-CAM, and occlusion",
        reference="demo/README.md",
        content=(
            "LayerCAM, Guided Grad-CAM, and 3D occlusion are exploratory "
            "comparisons, not validated explanations. Guided Grad-CAM can "
            "appear sparse. Occlusion sensitivity reports the change in raw "
            "sigmoid score when 8-cubed input blocks are set to zero; a "
            "positive score drop means that occluding that block lowered the "
            "model score. Neither method proves causal importance."
        ),
        keywords=(
            "layercam",
            "guided gradcam",
            "occlusion",
            "oclusion",
            "sensibilidad",
            "attribution",
            "atribucion",
        ),
    ),
    KnowledgeSource(
        source_id="segmentation_and_regions",
        title="Anatomical segmentation and regional saliency",
        reference="demo/README.md",
        content=(
            "Existing aligned FreeSurfer aseg and aparc+aseg parcellations can "
            "be displayed as anatomical contours. Regional Grad-CAM summaries "
            "compare saliency mass with region size and are descriptive only. "
            "They do not show that a region is abnormal, causal, clinically "
            "important, or accurately segmented."
        ),
        keywords=(
            "hippocampus",
            "hipocampo",
            "amygdala",
            "amigdala",
            "entorhinal",
            "entorrinal",
            "roi",
            "segmentacion",
            "segmentation",
            "ventricles",
            "ventriculos",
        ),
    ),
    KnowledgeSource(
        source_id="validation_context",
        title="Validation score context",
        reference="demo/README.md",
        content=(
            "The score-context view compares a case's raw score with scores "
            "from 34 Validation participants. Validation was already used "
            "for checkpoint and threshold selection, so this is not an "
            "independent population reference, a population percentile, or "
            "a calibrated probability."
        ),
        keywords=("validation", "percentile", "poblacional", "cohorte"),
    ),
    KnowledgeSource(
        source_id="mc_dropout",
        title="MC Dropout score variability",
        reference="demo/README.md",
        content=(
            "MC Dropout samples raw model scores with dropout layers enabled "
            "at inference. The sample mean, spread, and empirical range are "
            "model-variability summaries, not a confidence interval, "
            "calibrated probability, or clinical uncertainty estimate."
        ),
        keywords=("dropout", "variabilidad", "incertidumbre", "intervalo"),
    ),
    KnowledgeSource(
        source_id="data_splits",
        title="Subject-level data splits",
        reference="docs/PROJECT_STATUS.md",
        content=(
            "The prepared binary cohort contains 226 eligible subjects and "
            "uses subject-level Train, Validation, and Test partitions. "
            "Repeated visits from the same participant must not be split "
            "across partitions. Preprocessing parameters are fitted on Train "
            "and reused for Validation and Test."
        ),
        keywords=("dataset", "datos", "particion", "split", "visitas", "leakage"),
    ),
    KnowledgeSource(
        source_id="vit3d_candidate",
        title="Experimental 3D Vision Transformer candidate",
        reference="src/models/networks.py",
        content=(
            "ViT3D is an experimental from-scratch MONAI Vision Transformer "
            "candidate with 16-cubed patches, four transformer blocks, and "
            "no pretrained weights. It is available for grouped Train "
            "cross-validation, but it does not replace the frozen ResNet18 "
            "live-demo model. A candidate must be compared without using Test "
            "for model selection."
        ),
        keywords=("vit", "vision transformer", "transformer", "atencion", "swin"),
    ),
    KnowledgeSource(
        source_id="local_rag",
        title="Local Qwen retrieval and answer limits",
        reference="docs/chatbot_prompt.md",
        content=(
            "The optional Qwen chatbot runs through the local Ollama endpoint "
            "and receives the validated model result, selected curated "
            "knowledge, and the user's question, not MRI data or participant "
            "identifiers. The extractive RAG response must select exact "
            "source quotations; the application verifies each quotation and "
            "builds citations. Unsupported questions are rejected and use "
            "the deterministic fallback. This reduces unsupported generated "
            "claims but cannot guarantee that every source is correct."
        ),
        keywords=("rag", "retrieval", "qwen", "ollama", "citation", "cita", "alucinacion"),
    ),
)

_STOP_WORDS = frozenset(
    """
    a about after again all am an and any are as at be because been before
    being between both but by can     could did do does doing down during each
    few for from further had has have having he her here hers herself him
    himself his how i if in into is it its itself just me more most my
    mean means meaning myself no nor not of off on once only or other our ours ourselves out
    over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until
    up very was we were what when where which while who whom why will with
    would you your yours yourself yourselves
    al algo algun alguna algunas algunos ante bajo cabe cada como con contra
    cual cuales cuando de del desde donde durante e el ella ellas ello ellos
    en entre era erais eran eras eres es esa esas ese eso esos esta estaba
    estabais estaban estabas estad estamos estan estar estas este esto estos
    fue fueron fui fuimos ha habia habian haber hubo la las le les lo los
    mas me mi mis mucha muchas mucho muchos muy nada ni no nos o os otra
    otras otro otros para pero poco por porque que quien quienes se sea
    sean ser si sido sin sobre son su sus te tener tengo ti tu tus un una
    uno unos unas y ya
    """.split()
)
_GENERIC_QUERY_TERMS = frozenset(
    {"model", "project", "system", "prototype", "data", "result", "question", "please"}
)
_CONCEPT_GROUPS = (
    frozenset(
        {
            "gradcam",
            "grad",
            "cam",
            "heatmap",
            "map",
            "mapa",
            "saliency",
            "saliencia",
            "layercam",
            "attribution",
            "atribucion",
            "explanation",
            "explicacion",
        }
    ),
    frozenset(
        {
            "threshold",
            "umbral",
            "score",
            "sigmoid",
            "probability",
            "probabilidad",
            "puntuacion",
            "class",
            "clase",
        }
    ),
    frozenset(
        {"vit", "vision", "transformer", "attention", "atencion", "swin"}
    ),
    frozenset(
        {
            "mri",
            "t1",
            "resonancia",
            "volume",
            "volumen",
            "slice",
            "slices",
            "corte",
            "cortes",
        }
    ),
    frozenset(
        {
            "hippocampus",
            "hipocampo",
            "amygdala",
            "amigdala",
            "entorhinal",
            "entorrinal",
            "segmentation",
            "segmentacion",
            "roi",
        }
    ),
    frozenset(
        {
            "dropout",
            "variability",
            "variabilidad",
            "uncertainty",
            "incertidumbre",
            "interval",
            "intervalo",
        }
    ),
    frozenset(
        {
            "rag",
            "retrieval",
            "qwen",
            "ollama",
            "citation",
            "cita",
            "hallucination",
            "alucinacion",
            "evidence",
            "evidencia",
        }
    ),
)


def _tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    ascii_text = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    return [
        token
        for token in re.findall(r"[a-z0-9]+", ascii_text)
        if token not in _STOP_WORDS and len(token) > 1
    ]


def _query_terms(question: str) -> tuple[set[str], set[str]]:
    original_terms = set(_tokens(question)) - _GENERIC_QUERY_TERMS
    expanded_terms = set(original_terms)
    for group in _CONCEPT_GROUPS:
        if original_terms & group:
            expanded_terms.update(group)
    return original_terms, expanded_terms


def retrieve_knowledge(
    question: str, limit: int = 2
) -> tuple[KnowledgeSource, ...]:
    """Rank allowlisted snippets with BM25 and bilingual concept expansion."""
    if limit <= 0:
        raise ValueError("Knowledge retrieval limit must be positive.")
    original_terms, query_terms = _query_terms(question)
    if not query_terms:
        return ()
    term_weights = {term: 2.0 for term in original_terms}
    for group in _CONCEPT_GROUPS:
        if original_terms & group:
            for term in group - original_terms:
                term_weights[term] = max(term_weights.get(term, 0.0), 0.25)

    documents = [
        _tokens(" ".join((source.title, source.content, *source.keywords)))
        for source in KNOWLEDGE_SOURCES
    ]
    document_frequencies = Counter(
        term for document in documents for term in set(document)
    )
    average_length = sum(map(len, documents)) / len(documents)
    ranked: list[tuple[float, str, KnowledgeSource]] = []
    for source, document in zip(KNOWLEDGE_SOURCES, documents, strict=True):
        counts = Counter(document)
        length = len(document)
        score = 0.0
        for term in sorted(query_terms):
            frequency = counts[term]
            if not frequency:
                continue
            frequency_in_corpus = document_frequencies[term]
            inverse_document_frequency = math.log(
                1
                + (len(documents) - frequency_in_corpus + 0.5)
                / (frequency_in_corpus + 0.5)
            )
            denominator = frequency + 1.5 * (
                1 - 0.75 + 0.75 * length / average_length
            )
            score += term_weights[term] * (
                inverse_document_frequency
                * frequency
                * (1.5 + 1)
                / denominator
            )
        exact_match_count = len(original_terms & counts.keys())
        if len(original_terms) >= 3 and exact_match_count < 2:
            strongest_match = max(
                (
                    math.log(
                        1
                        + (len(documents) - document_frequencies[term] + 0.5)
                        / (document_frequencies[term] + 0.5)
                    )
                    for term in original_terms
                    if counts[term]
                ),
                default=0.0,
            )
            if strongest_match < 1.5:
                continue
        exact_term_coverage = (
            exact_match_count / len(original_terms)
            if original_terms
            else 0.0
        )
        score += exact_term_coverage
        if score >= 0.35:
            ranked.append((score, source.source_id, source))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    max_sources = min(limit, 2)
    return tuple(source for _, _, source in ranked[:max_sources])
