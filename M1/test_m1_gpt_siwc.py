from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.error import HTTPError

import m1_gpt_siwc as client
from m1_run import RunError, json_bytes


LUNA = "gpt-6-luna"
SOL = "gpt-6.1-sol"
CLIENT_ID = "oaiapp_fixture"
FIXTURE_SESSION = client.Session("dummy-access", "dummy-refresh", "dummy-identity", CLIENT_ID,
                                 "fixture-account-binding", "fixture-subject", time.time() + 3600)


def sse(*events):
    return b"".join(b"data: " + json_bytes(event) + b"\r\n\r\n" for event in events)


def completed(model):
    return {"type": "response.completed", "response": {
        "model": model, "status": "completed", "tools": [], "usage": {"input_tokens": 44},
        "output": [{"type": "reasoning", "summary": []}, {"type": "message", "role": "assistant",
                   "content": [{"type": "output_text", "text": '{"verdict":"SUPPORTS"}'}]}],
    }}


class Response(BytesIO):
    status = 200
    headers = {"Content-Type": "text/event-stream; charset=utf-8", "X-Request-Id": "fixture-123"}

    def getheader(self, key, default=None):
        return self.headers.get(key, default)


class OAuthTests(unittest.TestCase):
    def test_dynamic_registration_pkce_state_nonce_and_one_time_callback(self):
        auth = client.Authorization("http://127.0.0.1:1455/auth/callback", "urn:uuid:fixture")
        params = {key: value[0] for key, value in parse_qs(urlsplit(auth.url("Test M1")).query).items()}
        self.assertEqual(params["client_id"], client.DYNAMIC_CLIENT)
        self.assertEqual(params["code_challenge_method"], "S256")
        self.assertEqual(params["nonce"], auth.nonce)
        self.assertNotEqual(params["code_challenge"], auth.verifier)
        self.assertNotIn(auth.verifier, auth.url("Test M1"))
        url = client.CALLBACK + "?" + urlencode({"code": "fixture-code", "state": auth.state,
                                                 "client_id": CLIENT_ID})
        with self.assertRaises(RunError):
            auth.accept(url + "&state=bad")
        with self.assertRaises(RunError):
            auth.accept(url.replace(auth.state, "wrong"))
        exchanged = auth.accept(url)
        self.assertEqual(exchanged["client_id"], CLIENT_ID)
        self.assertEqual(exchanged["redirect_uri"], params["redirect_uri"])
        self.assertEqual(exchanged["code_verifier"], auth.verifier)
        with self.assertRaises(RunError):
            auth.accept(url)
        another = client.Authorization(params["redirect_uri"], "urn:uuid:fixture", CLIENT_ID)
        self.assertNotIn("agent_name_hint", another.url("Test M1"))
        with self.assertRaises(RunError):
            another.accept(client.CALLBACK + "?" + urlencode({
                "state": another.state, "client_id": "oaiapp_different", "code": "fixture-code",
            }))

    def test_loopback_dispatch_and_logging_do_not_echo_code(self):
        with client.Listener(("127.0.0.1", 0), client.CallbackHandler) as server:
            server.timeout = 5
            auth = client.Authorization(f"http://127.0.0.1:{server.server_port}/auth/callback", "urn:uuid:fixture")
            server.authorization, server.exchange, server.failure = auth, None, None
            stderr = StringIO()
            with redirect_stderr(stderr):
                handler = threading.Thread(target=server.handle_request)
                handler.start()
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                conn.request("GET", client.CALLBACK + "?" + urlencode(
                    {"state": auth.state, "code": "fixture-nonpublic", "client_id": CLIENT_ID},
                ))
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertNotIn(b"fixture-nonpublic", response.read())
                conn.close()
                handler.join(5)
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(server.exchange["code"], "fixture-nonpublic")

    def test_verified_tokens_signature_claims_nonce_and_scopes(self):
        jwt, rsa = client.jwt_module()
        signer = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        key = jwt.algorithms.RSAAlgorithm.to_jwk(signer.public_key(), as_dict=True)
        key.update(kid="fixture-key", use="sig", alg="RS256")
        now = int(time.time())

        def sign(aud, updates=None):
            claims = {"iss": client.ISSUER, "aud": aud, "sub": "fixture-account",
                      "exp": now + 5000, "iat": now, "nonce": "fixture-nonce"}
            return jwt.encode({**claims, **(updates or {})}, signer, algorithm="RS256",
                              headers={"kid": "fixture-key"})

        token = {"token_type": "Bearer", "access_token": sign(client.RESOURCE, {
                 "client_id": CLIENT_ID, "scope": client.SCOPES}),
                 "id_token": sign(CLIENT_ID), "refresh_token": "fixture-refresh",
                 "scope": client.SCOPES, "expires_in": 4000}
        session = client.validate_tokens(token, {"keys": [key]}, CLIENT_ID, nonce="fixture-nonce")
        self.assertEqual(session.client_id, CLIENT_ID)
        for override in ({"scope": "openid offline_access"}, {"id_token": sign("oaiapp_other")},
                         {"id_token": sign(CLIENT_ID, {"nonce": "wrong"})},
                         {"id_token": sign(CLIENT_ID, {"exp": now - 1})}):
            with self.subTest(fields=list(override)), self.assertRaises(RunError):
                client.validate_tokens({**token, **override}, {"keys": [key]}, CLIENT_ID, nonce="fixture-nonce")
        unrelated = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        wrong_key = jwt.algorithms.RSAAlgorithm.to_jwk(unrelated.public_key(), as_dict=True)
        wrong_key["kid"] = key["kid"]
        with self.assertRaises(RunError):
            client.validate_tokens(token, {"keys": [wrong_key]}, CLIENT_ID, nonce="fixture-nonce")

    def test_http_admission_does_not_follow_redirects(self):
        from contextlib import nullcontext
        redirect = Response()
        redirect.status = 302
        with patch.object(client, "http", return_value=nullcontext(redirect)) as send, self.assertRaises(RunError):
            client.get_json(client.TOKEN, 1, form={"grant_type": "authorization_code"})
        self.assertEqual(send.call_count, 1)

    def test_json_error_stage_and_whitelisted_code_only(self):
        from contextlib import nullcontext
        cases = (
            (client.TOKEN, "OAuth token exchange", b'{"error":"invalid_grant","code":"private"}',
             {"Content-Type": "application/json"}, "invalid_grant"),
            (client.JWKS, "JWKS fetch", b'private body', {"CF-Mitigated": "challenge"}, "edge challenge"),
            (client.MODELS, "subscription model catalog", b'{"error":{"code":"private"}}',
             {"Content-Type": "application/problem+json"}, "JSON error response"),
        )
        for url, stage, body, headers, category in cases:
            response = Response(body)
            response.status, response.headers = 403, headers
            transport = "public_jwks" if url == client.JWKS else "http"
            with self.subTest(stage=stage), patch.object(client, transport, return_value=nullcontext(response)):
                with self.assertRaises(RunError) as failure:
                    client.get_json(url, 1)
                self.assertIn(stage, str(failure.exception))
                self.assertIn(f"403 ({category})", str(failure.exception))
                self.assertNotIn("private", str(failure.exception))

    def test_public_jwks_preflight_precedes_and_can_block_browser(self):
        with patch.object(client, "get_json", return_value={"keys": []}) as get, (
            patch.object(client, "browser_authorize")
        ) as launch, self.assertRaises(RunError):
            client.open_session(SimpleNamespace(timeout=1, app_name="Fixture only"), {"host_id": "fixture"})
        get.assert_called_once_with(client.JWKS, 1)
        launch.assert_not_called()

    def test_public_jwks_uses_no_credentials_and_disallows_redirects(self):
        response = Response(b'{"keys":[{"kty":"RSA"}]}')
        with patch.object(client, "build_opener") as make:
            opener = make.return_value
            opener.open.return_value = response
            self.assertEqual(client.get_json(client.JWKS, 1)["keys"], [{"kty": "RSA"}])
        request = opener.open.call_args.args[0]
        self.assertEqual(request.full_url, client.JWKS)
        self.assertEqual(request.get_method(), "GET")
        self.assertIsNone(request.get_header("Authorization"))
        self.assertIsNone(request.data)
        self.assertIsNone(make.call_args.args[0].redirect_request(None, None, 302, "", {}, "https://example.invalid"))
        failure = HTTPError(client.JWKS, 403, "Forbidden", {"Content-Type": "text/html"}, BytesIO(b"private"))
        with patch.object(client, "build_opener") as make:
            make.return_value.open.side_effect = failure
            with self.assertRaisesRegex(RunError, r"JWKS fetch rejected with HTTP 403 \(HTML error response\)"):
                client.get_json(client.JWKS, 1)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.registration = self.root / "registration.json"
        self.args = ["run", "--registration", str(self.registration), "--app-name", "Fixture only",
                     "--included-plan-only"]
        for model in (LUNA, SOL):
            plan = {"request_id": "fixture-" + model, "model": model, "block": "exploratory_secondary",
                    "messages": [{"role": "system", "content": "Exact instructions.\n"},
                                 {"role": "user", "content": "One case.\n"}], "params": {},
                    "gold": "SUPPORTS"}
            plan_path = self.root / (model + ".plan")
            plan_path.write_bytes(json_bytes(plan) + b"\n")
            self.args.extend(("--job", str(plan_path), str(self.root / (model + ".journal"))))

    def run_args(self, *extra):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            return client.main([*self.args, *extra])

    def journal(self, model):
        return [json.loads(line) for line in (self.root / (model + ".journal")).read_bytes().splitlines()]

    def test_authorize_only_never_dispatches_a_model(self):
        output = StringIO()
        with redirect_stdout(output), patch.object(client, "open_session", return_value=FIXTURE_SESSION), (
            patch.object(client, "get_json", return_value={"models": [{"slug": LUNA, "visibility": "list"}]})
        ) as catalog, patch.object(client, "perform") as dispatch:
            self.assertEqual(client.main(["authorize", "--registration", str(self.registration),
                                          "--app-name", "Fixture only"]), 0)
            self.assertEqual(catalog.call_args.args[0], client.MODELS)
            dispatch.assert_not_called()
        self.assertEqual(json.loads(output.getvalue()), {"attempted": 0,
                                                        "models": {LUNA: "eligible", SOL: "not_listed"}})

    def test_single_case_request_omits_tools_and_preserves_raw_sse(self):
        from contextlib import nullcontext
        raw = sse(completed(LUNA))
        with patch.object(client, "http", return_value=nullcontext(Response(raw))) as send:
            plan = {"model": LUNA, "messages": [{"role": "system", "content": "a\n"},
                                               {"role": "user", "content": "b\n"}]}
            request = client.response_request(plan)
            self.assertEqual(set(request), {"model", "input", "instructions", "store", "stream"})
            result = client.perform(request, FIXTURE_SESSION, 1)
            self.assertEqual(send.call_args.args[0], client.RESPONSES)
            self.assertEqual(send.call_args.args[4], json_bytes(request))
            self.assertEqual(result["response_stream"]["text"].encode(), raw)
            self.assertEqual(result["model_reply"], '{"verdict":"SUPPORTS"}')
        raw = sse({"type": "response.output_item.added", "item": {"type": "web_search_call"}}, completed(LUNA))
        self.assertEqual(client.inspect_response(200, raw, LUNA)[0], "tool_output")
        self.assertEqual(client.inspect_response(200, sse(completed(SOL)), LUNA)[0], "model_mismatch")
        self.assertEqual(client.inspect_response(200, b"data: incomplete", LUNA)[0], "invalid_sse")
        failure = {"type": "response.failed", "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded"}}}
        self.assertEqual(client.inspect_response(200, sse(failure), LUNA)[0], "quota_stop")

    def test_credential_echo_quarantines_raw_bytes(self):
        from contextlib import nullcontext
        raw = b'data: {"type":"error","message":"dummy-\\u0061ccess"}\n\n'
        with patch.object(client, "http", return_value=nullcontext(Response(raw))):
            self.assertEqual(client.perform({"model": LUNA}, FIXTURE_SESSION, 1)["outcome"], "credential_echo")

    def test_catalog_skips_only_missing_model_and_scores_eligible_results(self):
        with patch.object(client, "open_session", return_value=FIXTURE_SESSION), (
            patch.object(client, "get_json", return_value={"models": [{"slug": SOL, "visibility": "list"}]})
        ), patch.object(client, "perform", return_value={"http_status": 200, "outcome": "success",
                            "model_reply": '{"verdict":"SUPPORTS"}', "returned_model": SOL}) as perform:
            self.assertEqual(self.run_args(), 0)
            self.assertFalse((self.root / (LUNA + ".journal")).exists())
            self.assertEqual(perform.call_count, 1)
            self.assertEqual(self.run_args(), 0)
            self.assertEqual(perform.call_count, 1)
        status = [json.loads(row) for row in client.catalog_path(self.registration).read_bytes().splitlines()]
        self.assertEqual(status[0]["models"], {LUNA: "not_listed", SOL: "eligible"})
        rows = list(client.score_rows((self.root / (SOL + ".plan")).read_bytes(),
                                      (self.root / (SOL + ".journal")).read_bytes()))
        self.assertEqual(rows[0]["verdict"], "SUPPORTS")
        self.assertEqual(rows[0]["channel"], "openai-siwc-responses")

    def test_quota_stops_and_resumes_without_removing_attempt_history(self):
        with patch.object(client, "open_session", return_value=FIXTURE_SESSION), (
            patch.object(client, "model_status", return_value={LUNA: "eligible", SOL: "eligible"})
        ), patch.object(client, "perform", side_effect=[
            {"http_status": 429, "outcome": "quota_stop"},
            {"http_status": 200, "outcome": "success"},
            {"http_status": 200, "outcome": "success"},
        ]) as perform:
            self.assertEqual(self.run_args(), 1)
            self.assertEqual(perform.call_count, 1)
            self.assertEqual(self.run_args(), 1)
            self.assertEqual(perform.call_count, 1)
            self.assertEqual(self.run_args("--resume-stopped"), 0)
            self.assertEqual(perform.call_count, 3)
        self.assertEqual([(row["attempt"], row["terminal"]) for row in self.journal(LUNA)
                          if row["event"] == "attempt_finished"], [(1, False), (2, True)])
        self.assertEqual(self.journal(SOL)[-1]["attempt"], 1)
        for path in self.root.iterdir():
            self.assertNotIn(b"dummy-access", path.read_bytes())


if __name__ == "__main__":
    unittest.main()
