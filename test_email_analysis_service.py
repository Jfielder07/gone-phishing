"""
Tests for EmailAnalysisService. Run from the project folder with:
    python -m unittest test_email_analysis_service -v

The real EmailValidator and Email are used. The detector, explainer and database
are stand-ins, so the tests need no trained model, no Gemini key and no database,
and can make each part succeed or fail on purpose.
"""
import threading
import time
import unittest
from pathlib import Path

from database_manager import DatabaseError
from email_analysis_service import AnalysisUnavailableError, EmailAnalysisService
from eml_validator import EmailValidationError, EmailValidator

HERE = Path(__file__).parent
PHISHING_BYTES = (HERE / "sample_phishing.eml").read_bytes()


class FakeDetector:
    def __init__(self, classification="phishing", score=8):
        self.classification, self.score, self.calls = classification, score, 0

    def analyze_email(self, email):
        self.calls += 1
        return {"classification": self.classification, "safety_score": self.score,
                "phishing_probability": 1 - self.score / 100,
                "findings": {"signals": ["Uses urgent wording."], "suspicious_terms": ["verify"], "links": []}}


class FakeExplainer:
    def __init__(self, reply="Looks like a fake PayPal login page.", error=None):
        self.reply, self.error, self.calls = reply, error, 0

    def generate_explanation(self, email, outcome):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


class FakeDatabase:
    def __init__(self, configured=True, error=None):
        self.configured, self.error, self.saved = configured, error, []

    def is_configured(self):
        return self.configured

    def save_email(self, email):
        if self.error:
            raise self.error
        email.email_id = len(self.saved) + 1
        return email.email_id

    def save_result(self, result, email_id):
        result.result_id = email_id
        self.saved.append((email_id, result.classification))
        return result.result_id


def make_service(detector=None, explainer=None, database=None):
    return EmailAnalysisService(detector=detector or FakeDetector(), explainer=explainer or FakeExplainer(),
                                database=database or FakeDatabase())


class TestEmailAnalysisService(unittest.TestCase):
    def test_phishing_with_explanation(self):
        service = make_service()
        outcome = service.process_email("sample_phishing.eml", PHISHING_BYTES)
        result = outcome.result.get_result()
        self.assertEqual(result["classification"], "phishing")
        self.assertEqual(result["safety_score"], 8)
        self.assertEqual(result["explanation_status"], "available")
        self.assertIn("PayPal", result["explanation"])
        self.assertTrue(outcome.saved)
        self.assertEqual(outcome.email.email_id, 1)
        self.assertEqual(result["result_id"], 1)
        self.assertEqual(outcome.findings["signals"], ["Uses urgent wording."])

    def test_safe_email_does_not_call_gemini(self):
        explainer = FakeExplainer()
        service = make_service(detector=FakeDetector("safe", 91), explainer=explainer)
        result = service.process_email("ok.eml", PHISHING_BYTES).result.get_result()
        self.assertEqual(result["classification"], "safe")
        self.assertEqual(result["explanation_status"], "not_needed")
        self.assertEqual(explainer.calls, 0)

    def test_gemini_unavailable_still_gives_ml_result(self):
        service = make_service(explainer=FakeExplainer(reply=None))  # AIExplainer returns None on failure
        result = service.process_email("p.eml", PHISHING_BYTES).result.get_result()
        self.assertEqual(result["classification"], "phishing")
        self.assertEqual(result["safety_score"], 8)
        self.assertEqual(result["explanation_status"], "unavailable")
        self.assertFalse(result["explanation_available"])

    def test_unexpected_explainer_crash_still_gives_ml_result(self):
        service = make_service(explainer=FakeExplainer(error=RuntimeError("something odd")))
        with self.assertLogs("gone_phishing", "ERROR"):
            result = service.process_email("p.eml", PHISHING_BYTES).result.get_result()
        self.assertEqual(result["explanation_status"], "unavailable")

    def test_invalid_files_are_rejected_before_analysis(self):
        detector, database = FakeDetector(), FakeDatabase()
        service = make_service(detector=detector, database=database)
        for filename, content, message in ((None, b"", EmailValidator.NO_FILE_MESSAGE),
                                           ("notes.txt", PHISHING_BYTES, EmailValidator.WRONG_TYPE_MESSAGE),
                                           ("x.eml", b"just text", EmailValidator.BAD_FORMAT_MESSAGE)):
            with self.assertRaises(EmailValidationError) as ctx:
                service.process_email(filename, content)
            self.assertEqual(str(ctx.exception), message)
        self.assertEqual(detector.calls, 0)
        self.assertEqual(database.saved, [])

    def test_no_database_configured(self):
        service = make_service(database=FakeDatabase(configured=False))
        outcome = service.process_email("p.eml", PHISHING_BYTES)
        self.assertFalse(outcome.saved)
        self.assertIsNone(outcome.result.result_id)
        self.assertEqual(outcome.result.classification, "phishing")

    def test_database_failure_still_gives_result(self):
        service = make_service(database=FakeDatabase(error=DatabaseError("connection refused")))
        with self.assertLogs("gone_phishing", "ERROR"):
            outcome = service.process_email("p.eml", PHISHING_BYTES)
        self.assertFalse(outcome.saved)
        self.assertEqual(outcome.result.get_result()["explanation_status"], "available")

    def test_missing_model(self):
        service = make_service()
        service.detector = None  # what happens when the model file couldn't be loaded
        with self.assertRaises(AnalysisUnavailableError):
            service.process_email("p.eml", PHISHING_BYTES)

    def test_slow_gemini_does_not_block_other_analyses(self):
        class SlowExplainer(FakeExplainer):
            def generate_explanation(self, email, outcome):
                time.sleep(0.5)
                return "slow but fine"

        service = make_service(explainer=SlowExplainer())
        start = time.monotonic()
        threads = [threading.Thread(target=service.process_email, args=("p.eml", PHISHING_BYTES))
                   for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # 4 analyses x 0.5 s of "Gemini" each: about 0.5 s together, not 2 s one after another
        self.assertLess(time.monotonic() - start, 1.5)
        self.assertEqual(len(service.database.saved), 4)


if __name__ == "__main__":
    unittest.main()
