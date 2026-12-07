"""
Tests for PhishingDetector. Run from the project folder with:
    python -m unittest test_phishing_detector -v

Most tests train a tiny throwaway model, so they don't depend on your real model.
The last group runs your real ml/models/phishing_model.joblib if it exists.
"""
import tempfile
import unittest
from pathlib import Path

import joblib
import sklearn

from email_model import Email
from ml.pipeline import build_pipeline
from phishing_detector import DEFAULT_MODEL_PATH, ModelNotAvailableError, PhishingDetector

HERE = Path(__file__).parent

PHISHING_TEXTS = [
    "Urgent: your account is suspended. Verify your password now at http://192.168.4.20/login",
    "Security alert! Unusual activity. Click here to confirm your bank account within 24 hours",
    "You won the lottery prize!!! Send your account number and password to claim it",
    "Action required: your mailbox will expire. Log in here http://bit.ly/fix-mailbox immediately",
] * 6
SAFE_TEXTS = [
    "Hi team, notes from today's meeting are attached. See you Thursday.",
    "Reminder: the project review moved to 3pm in room 204. Thanks, Sam",
    "Your grade for Quiz 3 has been posted in the course page.",
    "Lunch on Friday? The new place on Main Street looks good.",
] * 6


def make_email(subject, body, extra_headers=""):
    raw = (f"From: someone@example.com\r\nTo: josh@example.com\r\nSubject: {subject}\r\n"
           f"{extra_headers}\r\n{body}\r\n").encode()
    return Email("test.eml", raw)


class TestPhishingDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Train a tiny model and save it the same way the training scripts do
        pipeline = build_pipeline("logistic_regression")
        pipeline.fit(PHISHING_TEXTS + SAFE_TEXTS, [1] * len(PHISHING_TEXTS) + [0] * len(SAFE_TEXTS))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model_path = Path(cls.tmp.name) / "model.joblib"
        joblib.dump({"pipeline": pipeline, "threshold": 0.5, "sklearn_version": sklearn.__version__,
                     "trained_at": "test"}, cls.model_path)
        cls.detector = PhishingDetector(cls.model_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_loads_model_and_threshold(self):
        detector = PhishingDetector(self.model_path)  # fresh, so no earlier test has used it
        self.assertEqual(detector.threshold, 0.5)
        self.assertIsNone(detector.safety_score)
        self.assertIsNone(detector.classification)

    def test_phishing_email(self):
        email = make_email("Your account is suspended",
                           "Verify your password immediately at http://10.0.0.5/secure. Click here!!!")
        outcome = self.detector.analyze_email(email)
        self.assertEqual(outcome["classification"], "phishing")
        self.assertLess(outcome["safety_score"], 50)
        self.assertEqual(self.detector.classification, "phishing")
        self.assertEqual(self.detector.safety_score, outcome["safety_score"])

    def test_safe_email(self):
        outcome = self.detector.analyze_email(make_email("Meeting notes", "Hi team, notes from the meeting."))
        self.assertEqual(outcome["classification"], "safe")
        self.assertGreaterEqual(outcome["safety_score"], 50)

    def test_calculate_score(self):
        self.assertEqual(self.detector.calculate_score(0.93), 7)
        self.assertEqual(self.detector.calculate_score(0.0), 100)
        self.assertEqual(self.detector.calculate_score(1.0), 0)
        self.assertEqual(self.detector.calculate_score(1.7), 0)  # clamped to 0-100

    def test_predict_phishing_is_a_probability(self):
        p = self.detector.predict_phishing("Verify your account password now")
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)

    def test_threshold_decides_classification(self):
        detector = PhishingDetector(self.model_path)
        detector.threshold = 0.0  # everything counts as phishing
        self.assertEqual(detector.analyze_email(make_email("Lunch", "Lunch Friday?"))["classification"], "phishing")
        detector.threshold = 1.01  # nothing does
        self.assertEqual(detector.analyze_email(make_email("Urgent", "Verify your password!"))["classification"], "safe")

    def test_findings_explain_the_signals(self):
        self.detector.analyze_email(make_email(
            "URGENT ACCOUNT SUSPENDED", "Verify your password at http://192.168.1.9/login or http://bit.ly/x !!!"))
        findings = self.detector.get_findings()
        text = " ".join(findings["signals"])
        self.assertIn("IP address", text)
        self.assertIn("shortened link", text)
        self.assertIn("urgent", text)
        self.assertTrue(findings["suspicious_terms"])  # e.g. 'verify', 'password'
        self.assertIn("http://192.168.1.9/login", findings["links"])

    def test_findings_need_an_email_first(self):
        with self.assertRaises(RuntimeError):
            PhishingDetector(self.model_path).get_findings()

    def test_missing_model_gives_clear_error(self):
        with self.assertRaises(ModelNotAvailableError) as ctx:
            PhishingDetector(Path(self.tmp.name) / "nope.joblib")
        self.assertIn("python -m ml.train_model", str(ctx.exception))

    def test_version_mismatch_gives_clear_error(self):
        path = Path(self.tmp.name) / "old.joblib"
        bundle = joblib.load(self.model_path)
        bundle["sklearn_version"] = "0.0.1"
        joblib.dump(bundle, path)
        with self.assertRaises(ModelNotAvailableError) as ctx:
            PhishingDetector(path)
        self.assertIn("pip install scikit-learn==0.0.1", str(ctx.exception))


@unittest.skipUnless(DEFAULT_MODEL_PATH.exists(), "no trained model in ml/models yet")
class TestRealModel(unittest.TestCase):
    """Smoke test with your actual trained model: it loads and gives sensible output."""

    def test_sample_emails(self):
        detector = PhishingDetector()
        for name in ("sample_phishing.eml", "sample_safe.eml"):
            outcome = detector.analyze_email(Email(name, (HERE / name).read_bytes()))
            self.assertIn(outcome["classification"], ("safe", "phishing"))
            self.assertTrue(0 <= outcome["safety_score"] <= 100)


if __name__ == "__main__":
    unittest.main()
