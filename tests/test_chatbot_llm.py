import io
import json
import unittest
import urllib.request
from unittest.mock import patch

from src.models.chatbot_knowledge import retrieve_knowledge
from src.models.chatbot_llm import (
    OLLAMA_CHAT_URL,
    answer_with_local_llm,
    validate_model_name,
)
from src.models.chatbot_responses import ModelResult, ROIAttribution


class FakeHTTPResponse:
    def __init__(self, content: dict) -> None:
        self.payload = io.BytesIO(json.dumps(content).encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return self.payload.read()


class ChatbotLLMTests(unittest.TestCase):
    def setUp(self) -> None:
        self.result = ModelResult(1, 0.9597, 0.4215)

    def ollama_response(self, citations: list[str] | None = None) -> dict:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "answer": (
                            "The model assigned CDR > 0 because the raw score "
                            "exceeded the threshold. This is not a diagnosis."
                        ),
                        "citations": citations or ["model_decision"],
                    }
                )
            }
        }

    def test_retrieval_returns_only_curated_relevant_sources(self) -> None:
        sources = retrieve_knowledge("What does Grad-CAM mean?")
        self.assertTrue(sources)
        self.assertIn("gradcam_limits", {source.source_id for source in sources})
        self.assertLessEqual(len(sources), 3)

    def test_accepts_safe_model_name_and_rejects_shell_like_values(self) -> None:
        self.assertEqual(validate_model_name("qwen2.5:3b"), "qwen2.5:3b")
        for unsafe in ("../model", "model; rm -rf /", ""):
            with self.subTest(model=unsafe), self.assertRaises(ValueError):
                validate_model_name(unsafe)

    @patch("src.models.chatbot_llm.urllib.request.build_opener")
    def test_uses_local_endpoint_and_omits_participant_identifiers(
        self, build_opener
    ) -> None:
        local_opener = build_opener.return_value
        local_opener.open.return_value = FakeHTTPResponse(self.ollama_response())
        response = answer_with_local_llm(
            "Why did the model assign this class?",
            self.result,
        )

        request = local_opener.open.call_args.args[0]
        body = json.loads(request.data)
        user_content = body["messages"][1]["content"]
        self.assertEqual(request.full_url, OLLAMA_CHAT_URL)
        self.assertIn("127.0.0.1", request.full_url)
        build_opener.assert_called_once()
        self.assertIsInstance(build_opener.call_args.args[0], urllib.request.ProxyHandler)
        self.assertNotIn("participant_id", user_content)
        self.assertNotIn("OAS1_", user_content)
        self.assertEqual(response.citations, ("model_decision",))
        self.assertIn(
            "[docs/experiments/004_final_evaluation_2026-11-21.md]",
            response.answer,
        )
        self.assertEqual(response.model, "qwen2.5:3b")

    @patch("src.models.chatbot_llm.urllib.request.build_opener")
    def test_rejects_untrusted_citation_ids(self, build_opener) -> None:
        build_opener.return_value.open.return_value = FakeHTTPResponse(
            self.ollama_response(["made_up_source"])
        )
        with self.assertRaisesRegex(ValueError, "unsupported citations"):
            answer_with_local_llm("Why this class?", self.result)

    @patch("src.models.chatbot_llm.urllib.request.build_opener")
    def test_rejects_malformed_json_output(self, build_opener) -> None:
        build_opener.return_value.open.return_value = FakeHTTPResponse(
            {"message": {"content": "not-json"}}
        )
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            answer_with_local_llm("Why this class?", self.result)

    @patch("src.models.chatbot_llm.urllib.request.build_opener")
    def test_sends_only_aggregated_roi_attribution_to_the_local_llm(
        self, build_opener
    ) -> None:
        build_opener.return_value.open.return_value = FakeHTTPResponse(
            self.ollama_response(["gradcam_limits"])
        )
        result = ModelResult(
            1,
            0.9597,
            0.4215,
            roi_attributions=(
                ROIAttribution("Hippocampus", 1200, 0.28),
            ),
        )

        answer_with_local_llm("Summarize hippocampus attribution", result)

        request = build_opener.return_value.open.call_args.args[0]
        body = json.loads(request.data)
        user_content = body["messages"][1]["content"]
        self.assertIn("regional_gradcam_summary", user_content)
        self.assertIn("Hippocampus", user_content)
        self.assertNotIn("OAS1_", user_content)

    def test_rejects_inconsistent_model_result_before_request(self) -> None:
        with patch("src.models.chatbot_llm.urllib.request.build_opener") as build_opener:
            with self.assertRaisesRegex(ValueError, "does not match"):
                answer_with_local_llm(
                    "Why this class?",
                    ModelResult(0, 0.9, 0.4),
                )
            build_opener.assert_not_called()


if __name__ == "__main__":
    unittest.main()
