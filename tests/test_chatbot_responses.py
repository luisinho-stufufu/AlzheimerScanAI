import unittest

from src.models.chatbot_responses import ModelResult, explain_question


class ChatbotResponseTests(unittest.TestCase):
    def test_explains_positive_prediction_from_score_and_threshold(self) -> None:
        answer = explain_question(
            "Why did the model classify it as CDR greater than zero?",
            ModelResult(1, 0.9597, 0.4215),
        )
        self.assertIn("CDR > 0", answer)
        self.assertIn("0.9597", answer)
        self.assertIn("0.4215", answer)
        self.assertIn("not calibrated", answer)

    def test_does_not_make_diagnostic_claims(self) -> None:
        answer = explain_question(
            "Does this mean Alzheimer disease?",
            ModelResult(1, 0.9597, 0.4215),
        )
        self.assertIn("cannot determine a diagnosis", answer)
        self.assertIn("does not confirm Alzheimer", answer)

    def test_explains_gradcam_as_exploratory_saliency(self) -> None:
        answer = explain_question(
            "What does the Grad-CAM map mean?",
            ModelResult(0, 0.1271, 0.4215),
        )
        self.assertIn("layer3", answer)
        self.assertIn("saliency", answer)
        self.assertIn("does not identify a lesion", answer)

    def test_rejects_prediction_inconsistent_with_threshold(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match"):
            explain_question("Why?", ModelResult(0, 0.8, 0.4))

    def test_unknown_questions_receive_a_bounded_answer(self) -> None:
        answer = explain_question(
            "What symptoms does the person have?",
            ModelResult(0, 0.1271, 0.4215),
        )
        self.assertIn("cannot determine", answer)


if __name__ == "__main__":
    unittest.main()
