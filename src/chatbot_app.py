"""Local Streamlit demo grounded in saved Validation predictions and Grad-CAM."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from nibabel.filebasedimages import ImageFileError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mri_volumes import load_mri_pair, load_split_records
from src.models.chatbot_responses import (
    ModelResult,
    ROIAttribution,
    explain_question,
    requires_deterministic_safety_response,
)
from src.models.live_inference import (
    DEFAULT_CHECKPOINT,
    DemoClassifier,
    compute_guided_gradcam_for_result,
    compute_layercam_for_result,
    compute_occlusion_for_result,
    create_gradcam_figure,
    estimate_mc_dropout_for_result,
    infer_with_gradcam,
    load_aligned_segmentation,
    load_demo_classifier,
    load_test_mri_paths as find_test_mri_paths,
    load_uploaded_mri_pair,
    load_uploaded_segmentation,
    preprocess_mri_for_model,
    structure_centered_slices,
)


ARTIFACT_DIR = PROJECT_ROOT / "presentacion/figuras/gradcam"
REPORT_PATH = ARTIFACT_DIR / "gradcam_validation_examples.json"


@st.cache_data(show_spinner=False)
def load_saved_examples() -> list[dict]:
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(f"Saved Validation report not found: {REPORT_PATH}")
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    if report.get("split") != "validation":
        raise ValueError("The demo may load Validation artifacts only.")
    if report.get("threshold") != 0.42147454619407654:
        raise ValueError("Saved artifacts do not use the frozen Validation threshold.")

    examples = report.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("The saved report contains no Validation examples.")
    for example in examples:
        score = float(example["sigmoid_score_cdr_gt_0"])
        threshold = float(example["decision_threshold"])
        predicted_label = int(example["predicted_label"])
        if (
            not math.isfinite(score)
            or not math.isfinite(threshold)
            or not 0 <= score <= 1
            or not 0 <= threshold <= 1
            or predicted_label != int(score >= threshold)
        ):
            raise ValueError("Saved model result is invalid or inconsistent.")
        figure_relative = Path(example["layers"]["layer3"]["figure"])
        figure_path = (ARTIFACT_DIR / figure_relative).resolve()
        if ARTIFACT_DIR.resolve() not in figure_path.parents or not figure_path.is_file():
            raise ValueError("Saved layer3 figure is missing or outside the artifact directory.")
    return examples


@st.cache_data(show_spinner=False)
def load_test_paths() -> list[str]:
    return [str(path) for path in find_test_mri_paths()]


@st.cache_resource(show_spinner="Loading the frozen 3D model...")
def load_live_classifier() -> DemoClassifier:
    return load_demo_classifier(DEFAULT_CHECKPOINT)


@st.cache_data(show_spinner="Computing Validation score reference...")
def load_validation_score_reference() -> tuple[list[int], list[float]]:
    classifier = load_live_classifier()
    records = load_split_records("validation")
    labels = []
    scores = []
    with torch.no_grad():
        for record in records:
            mri = load_mri_pair(PROJECT_ROOT / record.source_image_path)
            volume, _ = preprocess_mri_for_model(
                mri,
                classifier.preprocessing,
                classifier.input_size,
            )
            logit = classifier.model(volume.to(classifier.device)).reshape(-1)[0]
            labels.append(int(record.binary_label))
            scores.append(float(torch.sigmoid(logit).cpu()))
    if not scores:
        raise ValueError("The Validation split contains no scores for reference.")
    return labels, scores


def create_roi_summary_figure(attributions: tuple[ROIAttribution, ...]):
    ordered = sorted(attributions, key=lambda item: item.cam_mass_fraction)
    names = [item.structure for item in ordered]
    mass_share = [item.cam_mass_fraction * 100 for item in ordered]
    volume_share = [item.brain_volume_fraction * 100 for item in ordered]
    y = np.arange(len(ordered))
    height = 0.38
    figure, axis = plt.subplots(figsize=(9, max(3.2, 0.42 * len(ordered))))
    axis.barh(y - height / 2, mass_share, height, label="Share of Grad-CAM mass", color="#337FA3")
    axis.barh(y + height / 2, volume_share, height, label="Share of brain-mask voxels", color="#E8874A")
    axis.set_yticks(y, names)
    axis.set_xlabel("Share (%)")
    axis.set_title("Regional saliency mass vs. region size")
    axis.legend(frameon=False, loc="lower right")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", color="#E6EBF1", linewidth=0.8)
    axis.set_axisbelow(True)
    figure.tight_layout()
    return figure


def create_validation_score_figure(
    labels: list[int],
    scores: list[float],
    current_score: float,
    threshold: float,
):
    figure, axis = plt.subplots(figsize=(8, 4))
    rng = np.random.default_rng(42)
    for x, label, name, fill in (
        (0, 0, "Validation CDR 0", "#337FA3"),
        (1, 1, "Validation CDR > 0", "#E8874A"),
    ):
        values = np.asarray(
            [score for item_label, score in zip(labels, scores, strict=True) if item_label == label]
        )
        if values.size:
            axis.boxplot(
                values,
                positions=[x],
                widths=0.36,
                patch_artist=True,
                showfliers=False,
                boxprops={"facecolor": fill, "alpha": 0.25, "edgecolor": fill},
                medianprops={"color": fill, "linewidth": 2},
                whiskerprops={"color": fill},
                capprops={"color": fill},
            )
            jitter = rng.uniform(-0.09, 0.09, size=values.size)
            axis.scatter(x + jitter, values, s=22, alpha=0.8, color=fill, label=name)
    axis.axhline(threshold, color="#64758A", linestyle="--", linewidth=1.2, label="Frozen threshold")
    axis.axhline(current_score, color="#7856A8", linewidth=1.8, label="Current scan")
    axis.set_xticks((0, 1), ("CDR 0", "CDR > 0"))
    axis.set_xlim(-0.45, 1.45)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Raw sigmoid score (not calibrated)")
    axis.set_title(f"Validation score context (n={len(scores)})")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#E6EBF1", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, fontsize=8, loc="best")
    figure.tight_layout()
    return figure


def create_mc_dropout_figure(scores: np.ndarray, threshold: float):
    figure, axis = plt.subplots(figsize=(7, 3.5))
    axis.hist(scores, bins=min(12, max(5, len(scores) // 4)), color="#337FA3", alpha=0.75)
    axis.axvline(threshold, color="#E8874A", linestyle="--", linewidth=1.5, label="Frozen threshold")
    axis.axvline(float(scores.mean()), color="#14243A", linewidth=1.5, label="Sample mean")
    axis.set_xlim(0, 1)
    axis.set_xlabel("Raw sigmoid score across dropout samples")
    axis.set_ylabel("Count")
    axis.set_title(f"MC Dropout score variability (n={len(scores)})")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.tight_layout()
    return figure


def render_chat(result: ModelResult, history_key: str, reset_token: str) -> None:
    token_key = f"{history_key}_token"
    if st.session_state.get(token_key) != reset_token:
        st.session_state[token_key] = reset_token
        st.session_state[history_key] = []
        st.session_state[f"{history_key}_question"] = ""
        st.session_state[f"{history_key}_fallback_notice"] = None

    st.subheader("Ask about this model output")
    st.write(
        "The 3D ResNet18 processes the MRI and Grad-CAM is computed locally. "
        "The chatbot receives the validated result, an optional aggregated "
        "regional saliency summary, curated project notes, and your text—not "
        "the MRI, segmentation volume, participant ID, or reference label."
    )
    response_mode = st.radio(
        "Response mode",
        ("Deterministic (default)", "Local LLM (Ollama)"),
        key=f"{history_key}_mode",
        help=(
            "The local LLM may receive an aggregated regional Grad-CAM summary, "
            "but never receives the MRI, segmentation volume, or participant ID."
        ),
    )
    llm_model_name = "qwen2.5:3b"
    if response_mode == "Local LLM (Ollama)":
        llm_model_name = st.text_input(
            "Installed Ollama model",
            value="qwen2.5:3b",
            key=f"{history_key}_model",
            help="The model must already be installed in your local Ollama instance.",
        )
        st.caption(
            "Ollama must be running on this computer at 127.0.0.1:11434. "
            "Clinical/diagnostic questions always use a fixed safety response. "
            "Qwen selects exact quotes from curated sources; abstentions show "
            "those excerpts only, and invalid output uses the deterministic "
            "fallback. Source quotations are currently in English."
        )

    fallback_notice_key = f"{history_key}_fallback_notice"
    if st.session_state.get(fallback_notice_key):
        st.warning(st.session_state[fallback_notice_key])
    for role, message in st.session_state[history_key]:
        with st.chat_message(role):
            st.write(message)

    question = st.text_area(
        "Question or text to discuss",
        key=f"{history_key}_question",
        max_chars=2000,
        placeholder="For example: Why did the model assign this class?",
        help=(
            "Ask a question or paste a short note and say what you want explained. "
            "Local LLM mode returns verified quotations from relevant sources."
        ),
    )
    if st.button("Ask about this result", key=f"{history_key}_submit"):
        if not question.strip():
            st.warning("Enter a question or text first.")
            return
        if response_mode == "Deterministic (default)":
            answer = explain_question(question, result)
        elif requires_deterministic_safety_response(question):
            answer = explain_question(question, result)
        else:
            try:
                from src.models.chatbot_llm import answer_with_local_llm

                grounded_answer = answer_with_local_llm(
                    question,
                    result,
                    model_name=llm_model_name,
                )
                answer = grounded_answer.answer
                st.session_state[fallback_notice_key] = (
                    "Qwen abstained on a direct answer; showing the retrieved "
                    "source excerpts instead."
                    if grounded_answer.abstained
                    else None
                )
            except (RuntimeError, ValueError) as exc:
                answer = explain_question(question, result)
                st.session_state[fallback_notice_key] = (
                    f"Local LLM could not provide validated evidence ({exc}). "
                    "Showing the deterministic fallback."
                )
        st.session_state[history_key].extend(
            [("user", question), ("assistant", answer)]
        )
        st.rerun()


def render_additional_attributions(
    prediction,
    source_key: str,
    outline_structures: tuple[str, ...],
    slice_target: str | None,
) -> None:
    st.subheader("Compare additional 3D explanations")
    methods = (
        "LayerCAM",
        "Guided Grad-CAM",
        "Occlusion sensitivity (slow)",
    )
    method = st.selectbox(
        "Additional explanation method",
        methods,
        key="live_additional_method",
    )
    target_layer = st.selectbox(
        "Attribution layer",
        ("layer2", "layer3"),
        key="live_additional_layer",
        help="layer2 has a 16³ feature map; layer3 has an 8³ feature map.",
    )
    stored_key = "live_additional_attribution"
    if st.button("Compute selected explanation", key="live_compute_explanation"):
        classifier = load_live_classifier()
        try:
            if method == "LayerCAM":
                with st.spinner("Computing 3D LayerCAM..."):
                    attribution, feature_shape = compute_layercam_for_result(
                        classifier, prediction, target_layer
                    )
                signed = False
                method_label = f"LayerCAM ({target_layer}, {feature_shape[0]}³)"
                details = ""
            elif method == "Guided Grad-CAM":
                with st.spinner("Computing 3D Guided Grad-CAM..."):
                    attribution, feature_shape = compute_guided_gradcam_for_result(
                        classifier, prediction, target_layer
                    )
                signed = False
                method_label = f"Guided Grad-CAM ({target_layer}, {feature_shape[0]}³)"
                details = ""
            else:
                progress = st.progress(0, text="Occluding 8³ blocks on the 64³ model input...")
                try:
                    attribution, baseline_score, window_count = compute_occlusion_for_result(
                        classifier,
                        prediction,
                        patch_size=8,
                        stride=8,
                        batch_size=2,
                        progress_callback=lambda done, total: progress.progress(
                            done / total,
                            text=f"Evaluating 3D occlusion windows: {done}/{total}",
                        ),
                    )
                finally:
                    progress.empty()
                signed = True
                method_label = "3D occlusion sensitivity (8³ blocks)"
                details = (
                    f"Evaluated {window_count} windows; unoccluded raw sigmoid "
                    f"score {baseline_score:.4f}. Positive values indicate a "
                    "score decrease when a block is replaced by zero."
                )
            st.session_state[stored_key] = (
                source_key,
                attribution,
                method_label,
                signed,
                details,
            )
        except (RuntimeError, ValueError) as exc:
            st.error(f"Could not compute {method}: {exc}")

    stored = st.session_state.get(stored_key)
    if stored is not None and stored[0] == source_key:
        _, attribution, method_label, signed, details = stored
        figure = create_gradcam_figure(
            prediction,
            outline_structures,
            slice_target=slice_target,
            attribution_map=attribution,
            method_name=method_label,
            signed_map=signed,
        )
        st.pyplot(figure, width="stretch")
        plt.close(figure)
        if details:
            st.caption(details)
        if method_label.startswith("Guided Grad-CAM"):
            st.caption(
                "Guided backpropagation can make fine edges look sharper, but "
                "sharpness alone does not establish attribution fidelity."
            )


def render_mc_dropout(prediction, source_key: str) -> None:
    st.subheader("Raw-score variability (MC Dropout)")
    if st.button("Sample dropout variability (50 runs)", key="live_mc_dropout"):
        try:
            with st.spinner("Sampling the model's dropout layer 50 times..."):
                samples = estimate_mc_dropout_for_result(
                    load_live_classifier(),
                    prediction,
                    samples=50,
                )
            st.session_state["live_mc_dropout_result"] = (source_key, samples)
        except (RuntimeError, ValueError) as exc:
            st.error(f"Could not estimate MC Dropout variability: {exc}")
    stored = st.session_state.get("live_mc_dropout_result")
    if stored is None or stored[0] != source_key:
        return
    _, samples = stored
    lower, upper = np.quantile(samples, (0.05, 0.95))
    threshold = prediction.model_result.threshold
    crossed = int(np.count_nonzero(samples >= threshold))
    columns = st.columns(3)
    columns[0].metric("Sample mean", f"{samples.mean():.3f}")
    columns[1].metric("Sample SD", f"{samples.std():.3f}")
    columns[2].metric("Samples above threshold", f"{crossed}/{len(samples)}")
    figure = create_mc_dropout_figure(samples, threshold)
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    st.caption(
        f"Empirical 5th–95th percentile range: {lower:.3f}–{upper:.3f}. "
        "This is score variation across dropout samples, not a confidence "
        "interval or calibrated probability."
    )


def render_validation_score_context(prediction, source_key: str) -> None:
    st.subheader("Internal cohort score context")
    if st.button("Compare with Validation scores", key="live_validation_context"):
        try:
            labels, scores = load_validation_score_reference()
            st.session_state["live_validation_score_context"] = (
                source_key,
                labels,
                scores,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Could not compute the Validation reference: {exc}")
    stored = st.session_state.get("live_validation_score_context")
    if stored is None or stored[0] != source_key:
        return
    _, labels, scores = stored
    figure = create_validation_score_figure(
        labels,
        scores,
        prediction.model_result.score_cdr_gt_0,
        prediction.model_result.threshold,
    )
    st.pyplot(figure, width="stretch")
    plt.close(figure)
    st.caption(
        "Reference scores come from the 34-person Validation split, which was "
        "used for checkpoint/threshold selection. This is cohort context, not "
        "a population percentile or an independent validation."
    )


def render_saved_validation_demo() -> None:
    try:
        examples = load_saved_examples()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Could not load the saved demo artifacts: {exc}")
        st.info(
            "The local outputs/gradcam/final_seed44 artifacts must be present. "
            "This demo does not need the MRI dataset or model checkpoint."
        )
        return

    example_by_id = {example["participant_id"]: example for example in examples}
    selected_id = st.sidebar.selectbox(
        "Validation example",
        list(example_by_id),
        format_func=lambda participant_id: (
            f"{participant_id} — "
            f"true CDR {'> 0' if example_by_id[participant_id]['true_label'] else '0'}"
        ),
    )
    example = example_by_id[selected_id]
    predicted_label = int(example["predicted_label"])
    true_label = int(example["true_label"])
    predicted_class = "CDR > 0" if predicted_label else "CDR 0"
    true_class = "CDR > 0" if true_label else "CDR 0"
    outcome = "correct" if predicted_label == true_label else "incorrect"

    image_column, result_column = st.columns([1.3, 1])
    with image_column:
        figure_path = ARTIFACT_DIR / example["layers"]["layer3"]["figure"]
        st.image(str(figure_path), width="stretch")
        st.caption(
            "The saved figure shows axial, coronal, and sagittal views. "
            "Axial + layer3 is the preferred presentation view, but this "
            "precomputed artifact does not support slice navigation."
        )
        st.caption(
            "Grad-CAM is exploratory saliency, not a lesion map, causal "
            "explanation, or verified affected anatomy."
        )

    with result_column:
        st.subheader(f"Example {selected_id} (Validation)")
        st.metric("Model prediction", predicted_class)
        st.write(
            "Raw sigmoid score for CDR > 0: "
            f"**{float(example['sigmoid_score_cdr_gt_0']):.4f}**"
        )
        st.write(
            f"Frozen decision threshold: **{float(example['decision_threshold']):.4f}**"
        )
        st.write(f"Reference label: **{true_class}** ({outcome})")
        st.caption(
            "The reference label is shown only to contextualize this Validation "
            "example; it is not used to generate the explanation."
        )

    result = ModelResult(
        predicted_label=predicted_label,
        score_cdr_gt_0=float(example["sigmoid_score_cdr_gt_0"]),
        threshold=float(example["decision_threshold"]),
        gradcam_layer="layer3",
    )
    render_chat(result, "saved_chat", selected_id)


def render_live_mri_demo() -> None:
    st.subheader("Run a 3D prediction on an MRI")
    st.write(
        "The frozen ResNet18 applies the saved Train-fitted zscore_clip "
        "preprocessing, computes a prediction and generates a layer3 Grad-CAM."
    )
    st.warning(
        "Test is a held-out split already used for final evaluation. This demo "
        "is for inference only: do not use its outputs to tune the model, "
        "threshold, or report new performance metrics."
    )
    source_mode = st.radio(
        "MRI source",
        ("Prepared Test subject", "Upload T1 volume and brain mask"),
        key="live_source_mode",
    )

    mri_path: Path | None = None
    uploaded_mri = None
    uploaded_mask = None
    uploaded_segmentation = None
    source_key: str | None = None
    source_description: str | None = None
    if source_mode == "Prepared Test subject":
        try:
            test_paths = load_test_paths()
        except (OSError, ValueError) as exc:
            st.error(f"Could not load prepared Test MRI volumes: {exc}")
            return
        selected_index = st.selectbox(
            "Held-out Test example",
            range(len(test_paths)),
            format_func=lambda index: (
                f"Test subject #{index + 1} — "
                f"demo/subjects/subject_{index + 1:03d}"
            ),
            key="live_test_index",
        )
        source_key = f"test-{selected_index}"
        subject_directory = f"demo/subjects/subject_{selected_index + 1:03d}"
        source_description = (
            f"Held-out Test subject #{selected_index + 1} — {subject_directory}"
        )
        mri_path = Path(test_paths[selected_index])
        st.caption(
            "Reference labels and participant IDs are not shown or sent to the "
            f"chatbot. The matching brain mask is loaded locally. Open "
            f"`{subject_directory}` to show this subject's MRI files."
        )
    else:
        uploaded_mri = st.file_uploader(
            "3D T1 MRI (.mgz, .nii, .nii.gz)",
            type=["mgz", "nii", "gz"],
            key="live_uploaded_mri",
        )
        uploaded_mask = st.file_uploader(
            "Matching brain mask (.mgz, .nii, .nii.gz)",
            type=["mgz", "nii", "gz"],
            key="live_uploaded_mask",
        )
        uploaded_segmentation = st.file_uploader(
            "Optional FreeSurfer aseg/aparc+aseg segmentation (.mgz, .nii, .nii.gz)",
            type=["mgz", "nii", "gz"],
            key="live_uploaded_segmentation",
        )
        st.caption(
            "Upload a preprocessed T1 volume and its aligned brain mask on the "
            "same voxel grid. An aligned aseg or aparc+aseg volume is optional. Temporary disk "
            "copies are deleted after inference; Streamlit keeps uploaded bytes "
            "in this local session until it ends. Test membership is not verified."
        )
        if uploaded_mri is not None and uploaded_mask is not None:
            upload_digest = hashlib.sha256()
            upload_digest.update(uploaded_mri.getvalue())
            upload_digest.update(b"\0")
            upload_digest.update(uploaded_mask.getvalue())
            if uploaded_segmentation is not None:
                upload_digest.update(b"\0")
                upload_digest.update(uploaded_segmentation.getvalue())
            source_key = f"upload-{upload_digest.hexdigest()}"
            source_description = (
                "Uploaded MRI pair (Test membership unverified)"
                if uploaded_segmentation is None
                else "Uploaded MRI and segmentation (Test membership unverified)"
            )

    if source_key is None or source_description is None:
        st.info("Select a prepared Test subject or upload both MRI files.")
        return

    if st.button("Run 3D prediction and Grad-CAM", key="live_run_inference"):
        try:
            with st.spinner("Running the 3D model and computing Grad-CAM..."):
                classifier = load_live_classifier()
                if mri_path is not None:
                    mri = load_mri_pair(mri_path)
                    parcellation_path = mri_path.with_name("aparc+aseg.mgz")
                    segmentation_path = (
                        parcellation_path
                        if parcellation_path.is_file()
                        else mri_path.with_name("aseg.mgz")
                    )
                    segmentation = load_aligned_segmentation(
                        segmentation_path, mri
                    )
                else:
                    if uploaded_mri is None or uploaded_mask is None:
                        raise ValueError("Both the T1 volume and brain mask are required.")
                    mri = load_uploaded_mri_pair(
                        uploaded_mri.name,
                        uploaded_mri.getvalue(),
                        uploaded_mask.name,
                        uploaded_mask.getvalue(),
                    )
                    segmentation = (
                        load_uploaded_segmentation(
                            uploaded_segmentation.name,
                            uploaded_segmentation.getvalue(),
                            mri,
                        )
                        if uploaded_segmentation is not None
                        else None
                    )
                prediction = infer_with_gradcam(
                    classifier,
                    mri,
                    segmentation=segmentation,
                )
            st.session_state["live_prediction"] = prediction
            st.session_state["live_source_key"] = source_key
            st.session_state["live_source_description"] = source_description
            st.session_state["live_run_number"] = (
                st.session_state.get("live_run_number", 0) + 1
            )
        except (ImageFileError, OSError, ValueError, RuntimeError) as exc:
            st.error(f"Could not process this 3D MRI: {exc}")
            return

    prediction = st.session_state.get("live_prediction")
    if prediction is None:
        return
    if st.session_state.get("live_source_key") != source_key:
        st.info("Run inference again to analyze the currently selected MRI.")
        return

    result = prediction.model_result
    predicted_class = "CDR > 0" if result.predicted_label else "CDR 0"
    if prediction.segmentation is not None:
        outline_structures = tuple(
            st.multiselect(
                "Anatomical boundaries to overlay",
                (
                    "Hippocampus",
                    "Amygdala",
                    "Lateral ventricles",
                    "Entorhinal cortex",
                ),
                default=("Hippocampus", "Amygdala"),
                key="live_segmentation_outlines",
            )
        )
        slice_options = ("Brain center", *outline_structures)
        default_target = (
            "Amygdala"
            if "Amygdala" in outline_structures
            else outline_structures[0]
            if outline_structures
            else "Brain center"
        )
        slice_target = st.selectbox(
            "Center slices on",
            slice_options,
            index=slice_options.index(default_target),
            key="live_segmentation_slice_target",
        )
        slice_target_structure = (
            None if slice_target == "Brain center" else slice_target
        )
        if slice_target_structure is not None:
            target_slices = structure_centered_slices(
                prediction.segmentation, slice_target_structure
            )
            if target_slices is None:
                st.warning(
                    f"No {slice_target_structure.lower()} labels were found; "
                    "showing central brain slices instead."
                )
                slice_target_structure = None
            else:
                st.caption(
                    f"Each view is centered on the slice with the largest "
                    f"{slice_target_structure.lower()} cross-section."
                )
    else:
        outline_structures = ()
        slice_target_structure = None
    figure = create_gradcam_figure(
        prediction,
        outline_structures,
        slice_target=slice_target_structure,
    )
    st.pyplot(figure, width="stretch")
    import matplotlib.pyplot as plt

    plt.close(figure)
    prediction_column, method_column = st.columns(2)
    with prediction_column:
        st.metric("Model prediction", predicted_class)
        st.write(f"Raw sigmoid score for CDR > 0: **{result.score_cdr_gt_0:.4f}**")
        st.write(f"Frozen Validation threshold: **{result.threshold:.4f}**")
    with method_column:
        st.write(f"Input: **{st.session_state['live_source_description']}**")
        st.write(
            "Model: **3D ResNet18** | preprocessing: **zscore_clip** | "
            f"Grad-CAM: **{result.gradcam_layer}** "
            f"({prediction.feature_map_shape[0]}³ feature map)"
        )
        st.caption(
            "The score is not calibrated. Grad-CAM is exploratory saliency and "
            "does not identify a lesion or establish affected anatomy."
        )
    if result.roi_attributions:
        st.subheader("Exploratory regional Grad-CAM summary")
        st.dataframe(
            [
                {
                    "Structure": attribution.structure,
                    "Voxels in segmentation": attribution.voxel_count,
                    "Mean normalized Grad-CAM": round(
                        attribution.mean_normalized_gradcam, 4
                    ),
                    "Grad-CAM mass (%)": round(
                        attribution.cam_mass_fraction * 100, 2
                    ),
                    "Brain volume (%)": round(
                        attribution.brain_volume_fraction * 100, 2
                    ),
                    "Saliency enrichment": round(
                        attribution.saliency_enrichment, 2
                    ),
                }
                for attribution in result.roi_attributions
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Grad-CAM mass share is compared with each region's share of the "
            "brain mask; enrichment is their ratio. Maps are upsampled for "
            "display, so these are descriptive summaries, not evidence of "
            "abnormality, causal importance, or segmentation quality."
        )
        roi_figure = create_roi_summary_figure(result.roi_attributions)
        st.pyplot(roi_figure, width="stretch")
        plt.close(roi_figure)
    render_additional_attributions(
        prediction,
        source_key,
        outline_structures,
        slice_target_structure,
    )
    render_mc_dropout(prediction, source_key)
    render_validation_score_context(prediction, source_key)
    render_chat(
        result,
        "live_chat",
        str(st.session_state["live_run_number"]),
    )


def main() -> None:
    st.set_page_config(page_title="CDR Research Demo", layout="wide")
    st.title("3D MRI research prototype")
    st.caption(
        "Frozen 3D ResNet18 | Local inference and explanation | "
        "Research use only, not a diagnostic tool"
    )
    st.warning(
        "CDR > 0 is not a confirmed Alzheimer diagnosis. Scores are raw "
        "sigmoid outputs, not calibrated clinical probabilities."
    )
    demo_mode = st.radio(
        "Demo workflow",
        ("Saved Validation examples", "Live 3D MRI inference"),
        horizontal=True,
    )
    if demo_mode == "Saved Validation examples":
        render_saved_validation_demo()
    else:
        render_live_mri_demo()


if __name__ == "__main__":
    main()
