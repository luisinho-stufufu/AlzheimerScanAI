"""Local Streamlit demo grounded in saved Validation predictions and Grad-CAM."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.chatbot_responses import ModelResult, explain_question
from src.models.chatbot_responses import requires_deterministic_safety_response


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


def main() -> None:
    st.set_page_config(page_title="CDR Research Demo", layout="wide")
    st.title("3D MRI research prototype")
    st.caption(
        "Saved Validation examples | Frozen ResNet18 | "
        "Research use only, not a diagnostic tool"
    )
    st.warning(
        "CDR > 0 is not a confirmed Alzheimer diagnosis. Scores are raw "
        "sigmoid outputs, not calibrated clinical probabilities."
    )

    try:
        examples = load_saved_examples()
    except Exception as exc:
        st.error(f"Could not load the saved demo artifacts: {exc}")
        st.info(
            "The local outputs/gradcam/final_seed44 artifacts must be present. "
            "This demo does not need the MRI dataset or model checkpoint."
        )
        st.stop()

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

    st.subheader("Ask about this model output")
    st.write(
        "Choose deterministic answers or an optional local LLM grounded in the "
        "validated model result and curated project notes. Neither mode receives "
        "the MRI or participant identifier."
    )
    response_mode = st.radio(
        "Response mode",
        ("Deterministic (default)", "Local LLM (Ollama)"),
        help=(
            "The local LLM is optional and receives only validated model fields "
            "plus curated project notes. It never receives MRI or participant IDs."
        ),
    )
    llm_model_name = "qwen2.5:3b"
    if response_mode == "Local LLM (Ollama)":
        llm_model_name = st.text_input(
            "Installed Ollama model",
            value="qwen2.5:3b",
            help="The model must already be installed in your local Ollama instance.",
        )
        st.caption(
            "Ollama must be running on this computer at 127.0.0.1:11434. "
            "Clinical/diagnostic questions always use a fixed safety response."
        )
    result = ModelResult(
        predicted_label=predicted_label,
        score_cdr_gt_0=float(example["sigmoid_score_cdr_gt_0"]),
        threshold=float(example["decision_threshold"]),
        gradcam_layer="layer3",
    )
    if st.session_state.get("selected_id") != selected_id:
        st.session_state["selected_id"] = selected_id
        st.session_state["chat_history"] = []
        st.session_state["llm_fallback_notice"] = None

    if st.session_state.get("llm_fallback_notice"):
        st.warning(st.session_state["llm_fallback_notice"])
    for role, message in st.session_state.get("chat_history", []):
        with st.chat_message(role):
            st.write(message)

    question = st.chat_input("For example: Why did the model assign this class?")
    if question:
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
                st.session_state["llm_fallback_notice"] = None
            except (RuntimeError, ValueError) as exc:
                answer = explain_question(question, result)
                st.session_state["llm_fallback_notice"] = (
                    f"Local LLM unavailable or response rejected ({exc}). "
                    "Showing the deterministic fallback."
                )
        st.session_state["chat_history"].extend(
            [("user", question), ("assistant", answer)]
        )
        st.rerun()


if __name__ == "__main__":
    main()
