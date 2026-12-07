"""
Tests for AnalysisResult. Run from the project folder with:
    python -m unittest test_analysis_result -v
"""
import unittest

from analysis_result import AnalysisResult


class TestAnalysisResult(unittest.TestCase):
    def test_safe_email_needs_no_explanation(self):
        result = AnalysisResult("safe", 91)
        self.assertEqual(result.explanation_status, "not_needed")
        self.assertIsNone(result.get_explanation())
        self.assertFalse(result.get_result()["explanation_available"])

    def test_phishing_with_explanation(self):
        result = AnalysisResult("phishing", 12, explanation="The link goes to a fake domain.")
        self.assertEqual(result.explanation_status, "available")
        self.assertEqual(result.get_explanation(), "The link goes to a fake domain.")
        self.assertTrue(result.get_result()["explanation_available"])

    def test_phishing_when_llm_unavailable(self):
        result = AnalysisResult("phishing", 12, explanation=None)
        self.assertEqual(result.explanation_status, "unavailable")
        self.assertIsNone(result.get_explanation())
        # the score and classification are still there for the fallback message
        self.assertEqual(result.get_score(), 12)
        self.assertEqual(result.get_result()["classification"], "phishing")

    def test_blank_explanation_counts_as_unavailable(self):
        self.assertEqual(AnalysisResult("phishing", 5, explanation="   ").explanation_status, "unavailable")

    def test_explicit_status_overrides(self):
        # e.g. the LLM returned text, but it was an error message rather than an explanation
        result = AnalysisResult("phishing", 5, explanation="Error 503", explanation_status="unavailable")
        self.assertIsNone(result.get_explanation())

    def test_score_is_rounded(self):
        self.assertEqual(AnalysisResult("safe", 87.6).get_score(), 88)
        self.assertEqual(AnalysisResult("safe", "50").get_score(), 50)

    def test_invalid_values_rejected(self):
        with self.assertRaises(ValueError):
            AnalysisResult("maybe", 50)
        with self.assertRaises(ValueError):
            AnalysisResult("safe", 101)
        with self.assertRaises(ValueError):
            AnalysisResult("safe", -1)
        with self.assertRaises(ValueError):
            AnalysisResult("safe", "abc")
        with self.assertRaises(ValueError):
            AnalysisResult("safe", 50, explanation_status="pending")

    def test_get_result_has_every_field(self):
        result = AnalysisResult("safe", 80, result_id=7)
        self.assertEqual(result.get_result(), {
            "result_id": 7,
            "classification": "safe",
            "safety_score": 80,
            "explanation": None,
            "explanation_status": "not_needed",
            "explanation_available": False,
        })


if __name__ == "__main__":
    unittest.main()
