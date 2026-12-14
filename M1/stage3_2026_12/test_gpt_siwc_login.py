"""Offline authorization storage, catalog and error-handling checks."""

import io
import tempfile
import time
import unittest
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from stage3_2026_12 import gpt_siwc_login as login


class TestSIWCLogin(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.session = login.siwc.Session("fake-access", "fake-refresh", "fake-identity-token", "oaiapp_mock",
                                          "a" * 64, "fake-subject", time.time() + 3600)
        self.registration = {"client_id": self.session.client_id, "identity": self.session.identity}

    def test_catalog_checks_visibility_and_preserves_planned_effort(self):
        catalog = {"models": [
            {"slug": "gpt-6-luna", "visibility": "list"},
            {"slug": "gpt-6.1-sol", "visibility": "hidden"},
            {"slug": "gpt-6.2-sol", "visibility": "list"},
            {"slug": "unrelated-model", "visibility": "list"},
        ]}
        with patch.object(login.siwc, "get_json", return_value=catalog) as request:
            result = login.catalog_for(self.session)
        request.assert_called_once_with(login.siwc.MODELS, login.TIMEOUT, token=self.session.access)
        self.assertEqual(result["models"], {"gpt-6-luna": {"planned_reasoning_effort": "medium"},
                                            "gpt-6.2-sol": {"planned_reasoning_effort": "low"}})
        self.assertNotIn(self.session.access, str(result))

    def test_no_missing_session_auto_login(self):
        with patch.object(login, "authorize_once") as browser:
            with self.assertRaisesRegex(login.siwc.RunError, "No linked"):
                with login.authorized_session(state=self.root):
                    self.fail("A missing token must stop preflight")
        browser.assert_not_called()

    def test_saved_credentials_are_bound_to_registration_and_stored_privately(self):
        path = self.root / "tokens.json"
        login.siwc.write_private(path, asdict(self.session))
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(login.load_session(path, self.registration).identity, self.session.identity)
        with self.assertRaisesRegex(login.siwc.RunError, "does not match"):
            login.load_session(path, {**self.registration, "identity": "b" * 64})
        path.chmod(0o644)
        with self.assertRaisesRegex(login.siwc.RunError, "owner-only"):
            login.load_session(path, self.registration)

    def test_403_preserves_safe_request_id_and_never_replays_code(self):
        rejected = io.BytesIO(b'{"error":"unclassified-for-test","secret":"fake-sensitive-body"}')
        rejected.status = 403
        rejected.headers = {"content-type": "application/json", "x-request-id": "req_" + "a" * 24}
        with patch.object(login.siwc, "http", return_value=nullcontext(rejected)) as request:
            with self.assertRaisesRegex(login.siwc.RunError, r"HTTP 403.*request ID") as error:
                login.exchange_code({"code": "fake-sensitive-code"}, 10)
        request.assert_called_once()
        self.assertNotIn("fake-sensitive", str(error.exception))


if __name__ == "__main__":
    unittest.main()
