"""
Tests for DatabaseManager. These talk to a REAL PostgreSQL database, so they
only run when TEST_DATABASE_URL is set. Point it at a separate Neon branch
(e.g. one called "testing"), never at the database the live site uses.

Run from the project folder with:
    python -m unittest test_database_manager -v

With TEST_DATABASE_URL in your .env file, the tests find it automatically.
"""
import os
import unittest

from dotenv import load_dotenv

from analysis_result import AnalysisResult
from database_manager import DatabaseError, DatabaseManager, find_table_problems
from email_model import Email

load_dotenv()
TEST_URL = os.environ.get("TEST_DATABASE_URL")

SAMPLE = (
    b"From: PayPal Security <security@paypa1-alerts.com>\r\n"
    b"To: josh@example.com\r\n"
    b"Subject: Account suspended\r\n\r\n"
    b"Verify now: http://paypa1-alerts.com/login\r\n"
)


@unittest.skipUnless(TEST_URL, "TEST_DATABASE_URL is not set")
class TestDatabaseManager(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseManager(TEST_URL)  # uses DATABASE_SCHEMA from .env, like the app
        self.db.connect()
        self.saved_email_ids = []

    def tearDown(self):
        # Remove the rows these tests created (results are removed with their email)
        if self.saved_email_ids:
            with self.db.connection.cursor() as cur:
                # results first, in case the foreign key doesn't delete them automatically
                cur.execute("DELETE FROM analysis_results WHERE email_id = ANY(%s)", (self.saved_email_ids,))
                cur.execute("DELETE FROM emails WHERE email_id = ANY(%s)", (self.saved_email_ids,))
            self.db.connection.commit()
        self.db.close()

    def save_sample_email(self):
        email = Email("test.eml", SAMPLE)
        email_id = self.db.save_email(email)
        self.saved_email_ids.append(email_id)
        return email, email_id

    def test_connect_is_safe_to_repeat(self):
        first = self.db.connect()
        self.assertIs(self.db.connect(), first)

    def test_save_email_sets_id(self):
        email, email_id = self.save_sample_email()
        self.assertIsInstance(email_id, int)
        self.assertEqual(email.email_id, email_id)

    def test_email_fields_are_stored(self):
        _, email_id = self.save_sample_email()
        with self.db.connection.cursor() as cur:
            cur.execute("SELECT sender, subject, links FROM emails WHERE email_id = %s", (email_id,))
            sender, subject, links = cur.fetchone()
        self.db.connection.rollback()
        self.assertEqual(sender, "PayPal Security <security@paypa1-alerts.com>")
        self.assertEqual(subject, "Account suspended")
        self.assertEqual(links, ["http://paypa1-alerts.com/login"])

    def test_save_and_get_result(self):
        _, email_id = self.save_sample_email()
        result = AnalysisResult("phishing", 12, explanation="The link goes to a fake PayPal domain.")
        result_id = self.db.save_result(result, email_id)

        self.assertEqual(result.result_id, result_id)
        loaded = self.db.get_result(result_id)
        self.assertEqual(loaded.get_result(), result.get_result())

    def test_unavailable_explanation_round_trips(self):
        _, email_id = self.save_sample_email()
        result_id = self.db.save_result(AnalysisResult("phishing", 5), email_id)
        self.assertEqual(self.db.get_result(result_id).explanation_status, "unavailable")

    def test_missing_result_returns_none(self):
        self.assertIsNone(self.db.get_result(999_999_999))

    def test_result_needs_a_real_email(self):
        with self.assertRaises(DatabaseError):
            self.db.save_result(AnalysisResult("safe", 90), 999_999_999)
        # the connection still works after a failed query
        self.assertIsNone(self.db.get_result(999_999_999))

    def test_reconnects_after_connection_drops(self):
        self.db.connection.close()  # simulate Neon closing an idle connection
        _, email_id = self.save_sample_email()
        self.assertIsInstance(email_id, int)


def column(name, data_type, nullable="YES", default=None, identity="NO"):
    return {"column_name": name, "data_type": data_type, "is_nullable": nullable,
            "column_default": default, "is_identity": identity}


GOOD_TABLES = {
    "emails": [column("email_id", "bigint", "NO", identity="YES"), column("filename", "text", "NO"),
               column("sender", "text"), column("subject", "text"), column("body", "text"),
               column("links", "ARRAY"), column("uploaded_at", "timestamp with time zone", "NO", "now()")],
    "analysis_results": [column("result_id", "integer", "NO", "nextval('analysis_results_result_id_seq')"),
                         column("email_id", "bigint", "NO"), column("classification", "character varying"),
                         column("safety_score", "smallint"), column("explanation", "text"),
                         column("explanation_status", "text")],
}


class TestTableCompatibility(unittest.TestCase):
    """Checks find_table_problems() on made-up table descriptions; no database needed."""

    def test_matching_tables(self):
        self.assertEqual(find_table_problems(GOOD_TABLES), [])

    def test_missing_table_and_column(self):
        tables = {"emails": [c for c in GOOD_TABLES["emails"] if c["column_name"] != "links"]}
        problems = find_table_problems(tables)
        self.assertIn("emails has no column links", problems)
        self.assertIn("table analysis_results is missing", problems)

    def test_wrong_type(self):
        tables = {k: list(v) for k, v in GOOD_TABLES.items()}
        tables["emails"] = [column("links", "text") if c["column_name"] == "links" else c for c in tables["emails"]]
        self.assertTrue(any("emails.links is text" in p for p in find_table_problems(tables)))

    def test_id_that_does_not_number_itself(self):
        tables = {k: list(v) for k, v in GOOD_TABLES.items()}
        tables["analysis_results"] = [column("result_id", "integer", "NO") if c["column_name"] == "result_id" else c
                                      for c in tables["analysis_results"]]
        self.assertTrue(any("doesn't number itself" in p for p in find_table_problems(tables)))

    def test_extra_required_column(self):
        tables = {k: list(v) for k, v in GOOD_TABLES.items()}
        tables["emails"] = tables["emails"] + [column("user_id", "integer", "NO")]
        self.assertTrue(any("emails.user_id is required" in p for p in find_table_problems(tables)))


class TestWithoutDatabase(unittest.TestCase):
    def test_missing_url_gives_clear_error(self):
        db = DatabaseManager(database_url="")
        db.database_url = None  # ignore any DATABASE_URL on this computer
        self.assertEqual(DatabaseManager("x", schema="gone_phishing").schema, "gone_phishing")
        self.assertFalse(db.is_configured())
        with self.assertRaises(DatabaseError):
            db.connect()


if __name__ == "__main__":
    unittest.main()
