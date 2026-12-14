"""Sign in with ChatGPT and run a distinct, tool-free exploratory GPT matrix.

Only the live run command starts a browser or opens external connections. Use
the same Python environment for run and tests: install PyJWT[crypto]>=2.10.1,<3.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import fcntl
from hashlib import sha256 as hasher
import hmac
from http.client import HTTPSConnection, HTTPException, IncompleteRead
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import os
import re
import secrets
import stat
import sys
import tempfile
import time
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import UUID, uuid4
import webbrowser

from m1_run import Journal, RunError, json_bytes, parse_plan, positive, sha256, strict_loads, utc_now
from m1_secondary import raw_stream, score_rows


ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
AUTHORIZE = ISSUER + "/api/accounts/authorize"
TOKEN = ISSUER + "/api/accounts/oauth/token"
JWKS = ISSUER + "/.well-known/jwks.json"
MODELS = RESOURCE + "/models"
RESPONSES = RESOURCE + "/responses"
HOSTS = {TOKEN, JWKS, MODELS, RESPONSES}
USER_AGENT = "M1-SIWC/1.0 (local research client)"
PUBLIC_ERROR_CODES = {
    "invalid_request", "invalid_client", "invalid_grant", "invalid_scope", "invalid_target",
    "unauthorized_client", "unsupported_grant_type", "access_denied", "server_error",
    "temporarily_unavailable", "invalid_refresh_token", "token_expired", "refresh_token_expired",
    "refresh_token_invalidated", "refresh_token_reused", "subscription_sharing_invalid_user",
    "subscription_sharing_user_not_eligible", "subscription_sharing_usage_limit_exceeded",
    "subscription_sharing_usage_unavailable", "chatpass_v2_scope_not_authorized",
    "chatpass_v2_invalid_authorization_context",
}
ALLOWED_MODELS = {"gpt-6-luna", "gpt-6.1-sol"}
CALLBACK = "/auth/callback"
DYNAMIC_CLIENT = "dynamic_agent_client"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
REQUIRED_SCOPES = {"openid", "offline_access", "resource.invoke", "chatgpt.tokens.use.direct"}
QUOTA_CODES = {"subscription_sharing_usage_limit_exceeded", "subscription_sharing_usage_unavailable",
               "insufficient_quota", "rate_limit_exceeded"}
HARD_STOPS = {"auth_rejected", "quota_stop", "transport_failure", "invalid_sse", "tool_output",
              "credential_echo", "model_mismatch", "provider_unavailable", "provider_rejected"}
CLIENT_ID_PATTERN = re.compile(r"oaiapp_[A-Za-z0-9_-]{3,180}")
TOKEN_PATTERN = re.compile(rb"\b(?:eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}|sk-[a-zA-Z0-9_-]{20,})")


def fail(message):
    raise RunError(message)


@dataclass(repr=False)
class Authorization:
    redirect: str
    host_id: str
    client_id: str | None = None
    state: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    nonce: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    verifier: str = field(default_factory=lambda: secrets.token_urlsafe(64))
    expires: float = field(default_factory=lambda: time.monotonic() + 600)

    def url(self, app_name):
        self.challenge = base64.urlsafe_b64encode(hasher(self.verifier.encode("ascii")).digest()).rstrip(b"=").decode()
        params = {
            "client_id": self.client_id or DYNAMIC_CLIENT, "ext_agent_host_id": self.host_id,
            "response_type": "code", "redirect_uri": self.redirect, "scope": SCOPES, "resource": RESOURCE,
            "state": self.state, "nonce": self.nonce,
            "code_challenge_method": "S256", "code_challenge": self.challenge,
        }
        if self.client_id is None:
            params["agent_name_hint"] = app_name
        return AUTHORIZE + "?" + urlencode(params)

    def accept(self, target):
        parsed = urlsplit(target)
        if parsed.path != CALLBACK or parsed.netloc or parsed.scheme or parsed.fragment:
            fail("Invalid loopback callback path")
        try:
            query = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=24)
        except ValueError:
            fail("Invalid loopback callback parameters")
        if any(len(values) != 1 for values in query.values()):
            fail("Duplicate callback parameter")
        params = {key: values[0] for key, values in query.items()}
        if time.monotonic() >= self.expires or not hmac.compare_digest(
            params.get("state", "").encode(), self.state.encode()
        ):
            fail("OAuth callback state is invalid or expired")
        # Consume only calls with a matching state. A refusal is terminal.
        self.expires = 0
        if "error" in params:
            fail("ChatGPT authorization was declined or failed")
        issued = params.get("client_id", self.client_id)
        if not CLIENT_ID_PATTERN.fullmatch(issued or "") or self.client_id not in (None, issued):
            fail("Unexpected OAuth client identifier")
        code = params.get("code", "")
        if not code or not code.isascii() or any(char.isspace() for char in code) or len(code) > 4096:
            fail("Missing or invalid authorization code")
        return {"grant_type": "authorization_code", "code": code, "client_id": issued, "resource": RESOURCE,
                "redirect_uri": self.redirect, "code_verifier": self.verifier}


class Listener(HTTPServer):
    def get_request(self):
        request, address = super().get_request()
        request.settimeout(3)
        return request, address

    def handle_error(self, request, client_address):
        # HTTP handler errors can otherwise reveal the callback URL/code.
        pass


class CallbackHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_error(self, code, message=None, explain=None):
        self.reply(code, b"Invalid or unavailable callback.")

    def reply(self, status, body):
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        server = self.server
        valid_host = f"127.0.0.1:{server.server_port}"
        if self.client_address[0] != "127.0.0.1" or self.headers.get_all("Host") != [valid_host]:
            self.reply(400, b"Invalid loopback destination.")
            return
        try:
            server.exchange = server.authorization.accept(self.path)
        except (RunError, ValueError) as error:
            if server.authorization.expires == 0:
                server.failure = error if isinstance(error, RunError) else RunError("Invalid OAuth callback")
            self.reply(400, b"Authorization was not accepted. Return to the application.")
            return
        self.reply(200, b"Callback received. Return to the application to finish validation.")


def browser_authorize(app_name, registration):
    with Listener(("127.0.0.1", 0), CallbackHandler) as server:
        redirect = f"http://127.0.0.1:{server.server_port}{CALLBACK}"
        auth = Authorization(redirect, registration["host_id"], registration.get("client_id"))
        server.authorization, server.exchange, server.failure = auth, None, None
        if not webbrowser.open(auth.url(app_name)):
            fail("Could not open Continue with ChatGPT in the system browser")
        while server.exchange is None and server.failure is None and time.monotonic() < auth.expires:
            server.timeout = min(0.5, max(0, auth.expires - time.monotonic()))
            server.handle_request()
        if server.failure:
            raise server.failure
        if server.exchange is None:
            fail("ChatGPT sign-in expired")
        return auth, server.exchange


@contextmanager
def http(url, method, timeout, headers=None, body=None):
    if url not in HOSTS:
        fail("Unexpected OpenAI service endpoint")
    parsed = urlsplit(url)
    conn = HTTPSConnection(parsed.hostname, timeout=timeout)
    try:
        conn.request(method, parsed.path, headers={"User-Agent": USER_AGENT, **(headers or {})}, body=body)
        yield conn.getresponse()
    finally:
        conn.close()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@contextmanager
def public_jwks(timeout):
    # Public OIDC signing keys only. No authorization header, cookies or body.
    request = Request(JWKS, method="GET", headers={"Accept": "application/json", "User-Agent": "M1 Research"})
    opener = build_opener(NoRedirect())
    try:
        response = opener.open(request, timeout=timeout)
    except HTTPError as error:
        response = error
    with response:
        yield response


def response_error_category(response):
    if 300 <= response.status < 400:
        return "unexpected redirect"
    if response.headers.get("CF-Mitigated", "").casefold() == "challenge":
        return "edge challenge"
    media_type = response.headers.get("Content-Type", "").partition(";")[0].strip().casefold()
    if media_type == "text/html":
        return "HTML error response"
    if media_type == "application/json" or media_type.endswith("+json"):
        try:
            body = strict_loads(response.read(8192))
            if isinstance(body, dict):
                error = body.get("error")
                code = error if isinstance(error, str) else provider_code(body)
                if isinstance(code, str) and code in PUBLIC_ERROR_CODES:
                    return code
        except (OSError, HTTPException, ValueError, UnicodeError, RecursionError):
            pass
        return "JSON error response"
    return "unclassified response"


def get_json(url, timeout, *, token=None, form=None, limit=4 * 1024 * 1024):
    stage = {TOKEN: "OpenAI OAuth token exchange", JWKS: "OpenAI JWKS fetch",
             MODELS: "ChatGPT subscription model catalog"}.get(url, "OpenAI JSON request")
    if url == TOKEN and form and form.get("grant_type") == "refresh_token":
        stage = "OpenAI OAuth token refresh"
    headers = {"Accept": "application/json"}
    if token is not None:
        headers["Authorization"] = "Bearer " + token
    if form is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    if url == JWKS and (token is not None or form is not None):
        fail("Public OpenAI JWKS requests cannot carry credentials or a body")
    try:
        request = public_jwks(timeout) if url == JWKS else http(
            url, "POST" if form is not None else "GET", timeout, headers,
            urlencode(form).encode("ascii") if form is not None else None,
        )
        with request as response:
            if response.status != 200:
                fail(f"{stage} rejected with HTTP {response.status} ({response_error_category(response)})")
            raw = response.read(limit + 1)
        if len(raw) > limit:
            fail(f"{stage} exceeded the configured response size")
        value = strict_loads(raw)
    except (OSError, HTTPException, ValueError, UnicodeError) as error:
        fail(f"{stage} could not be validated ({type(error).__name__})")
    if not isinstance(value, dict):
        fail(f"{stage} returned a malformed JSON object")
    return value


def jwt_module():
    try:
        import jwt
        from cryptography.hazmat.primitives.asymmetric import rsa
    except ImportError:
        fail("Install PyJWT[crypto]>=2.10.1,<3 in the runner environment")
    return jwt, rsa


def verify_jwt(raw, audience, jwks):
    jwt, rsa = jwt_module()
    try:
        header = jwt.get_unverified_header(raw)
        if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
            fail("Unexpected OpenAI JWT signing metadata")
        keys = [key for key in jwks["keys"] if key.get("kid") == header["kid"] and key.get("kty") == "RSA"
                and key.get("alg", "RS256") == "RS256" and key.get("use", "sig") == "sig"]
        if len(keys) != 1:
            fail("Expected one published OpenAI signing key")
        key = jwt.PyJWK.from_dict(keys[0], algorithm="RS256").key
        if not isinstance(key, rsa.RSAPublicKey) or key.key_size < 2048:
            fail("Invalid OpenAI RS256 key")
        verified = jwt.decode(raw, key, algorithms=["RS256"], issuer=ISSUER, audience=audience,
                              options={"require": ["iss", "aud", "sub", "exp"]})
        aud = verified["aud"]
        if isinstance(aud, list) and len(aud) > 1 and verified.get("azp") != audience:
            fail("Unexpected authorized party for OpenAI JWT")
        if not isinstance(verified["sub"], str) or not verified["sub"]:
            fail("OpenAI JWT lacks a verified account subject")
        return verified
    except (jwt.PyJWTError, AttributeError, KeyError, TypeError, ValueError):
        fail("OpenAI JWT signature or required claims failed validation")


@dataclass(repr=False)
class Session:
    access: str
    refresh: str
    id_token: str
    client_id: str
    identity: str
    access_subject: str
    expires: float


def token_value(data, key):
    value = data.get(key)
    if not isinstance(value, str) or not value or not value.isascii() or any(c.isspace() for c in value):
        fail("Missing or invalid OAuth token-response field")
    return value


def validate_tokens(data, jwks, client_id, *, nonce=None, previous=None):
    access = token_value(data, "access_token")
    refresh = token_value(data, "refresh_token")
    id_token = previous.id_token if previous and "id_token" not in data else token_value(data, "id_token")
    if not isinstance(data.get("token_type"), str) or data["token_type"].casefold() != "bearer":
        fail("Unexpected OAuth token type")
    granted = data.get("scope")
    if granted is not None and (not isinstance(granted, str) or not REQUIRED_SCOPES <= set(granted.split())):
        fail("Required ChatGPT plan-use OAuth scopes were not granted")
    if granted is None and previous is None:
        fail("Initial OAuth response has no granted scopes")
    if "id_token" in data or previous is None:
        identity_claims = verify_jwt(id_token, client_id, jwks)
        if nonce is not None:
            received = identity_claims.get("nonce")
            if not isinstance(received, str) or not hmac.compare_digest(received.encode(), nonce.encode()):
                fail("OpenAI ID token nonce does not match this sign-in")
        identity = sha256(json_bytes([ISSUER, client_id, identity_claims["sub"]]))
    else:
        identity = previous.identity
    claims = verify_jwt(access, RESOURCE, jwks)
    scope = claims.get("scope")
    if claims.get("client_id") != client_id or not isinstance(scope, str) or not REQUIRED_SCOPES <= set(scope.split()):
        fail("Signed access token does not authorize this ChatGPT plan client")
    if previous and (identity != previous.identity or claims["sub"] != previous.access_subject):
        fail("Renewed OAuth account identity has changed")
    expires_in = data.get("expires_in")
    if type(expires_in) is not int or expires_in <= 0 or type(claims["exp"]) is not int:
        fail("OpenAI OAuth token lifetime is invalid")
    return Session(access, refresh, id_token, client_id, identity, claims["sub"],
                   min(claims["exp"], time.time() + expires_in))


def write_private(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".siwc-", delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(json_bytes(value) + b"\n")
            output.flush()
            os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def registration_lock(path):
    if path.is_symlink():
        fail("ChatGPT client registration cannot be a symlink")
    lock = path.with_name(path.name + ".lock")
    descriptor = os.open(lock, os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "wb") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fail("This ChatGPT client already has an active runner")
        if not path.exists():
            write_private(path, {"host_id": "urn:uuid:" + str(uuid4())})
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as current:
            info = os.fstat(descriptor)
            if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
                fail("ChatGPT client registration requires an owner-only file")
            data = strict_loads(current.read(16384))
        fields = {"host_id", "client_id", "identity"}
        if not isinstance(data, dict) or set(data) not in ({"host_id"}, fields):
            fail("Malformed public ChatGPT client registration")
        host_id = data.get("host_id", "")
        try:
            canonical = UUID(host_id.removeprefix("urn:uuid:")).urn
        except (AttributeError, ValueError):
            fail("Invalid stable ChatGPT host identifier")
        if canonical != host_id or ("client_id" in data and (
            not CLIENT_ID_PATTERN.fullmatch(data["client_id"]) or not re.fullmatch(r"[a-f0-9]{64}", data["identity"])
        )):
            fail("Invalid saved ChatGPT client registration")
        yield data


def open_session(options, registration):
    jwt_module()
    keys = get_json(JWKS, options.timeout)
    if not isinstance(keys.get("keys"), list) or not any(
        isinstance(key, dict) and key.get("kty") == "RSA" for key in keys["keys"]
    ):
        fail("OpenAI JWKS preflight did not return a published RSA signing key")
    auth, form = browser_authorize(options.app_name, registration)
    data = get_json(TOKEN, options.timeout, form=form)
    session = validate_tokens(data, keys, form["client_id"], nonce=auth.nonce)
    if registration.get("identity", session.identity) != session.identity:
        fail("Signed-in ChatGPT account differs from this saved registration")
    write_private(options.registration, {"host_id": auth.host_id, "identity": session.identity,
                                         "client_id": session.client_id})
    return session


def refresh_if_due(session, timeout):
    if time.time() < session.expires - 60:
        return session
    data = get_json(TOKEN, timeout, form={"grant_type": "refresh_token", "refresh_token": session.refresh,
                                          "client_id": session.client_id, "resource": RESOURCE})
    return validate_tokens(data, get_json(JWKS, timeout), session.client_id, previous=session)


def model_status(session, timeout):
    catalog = get_json(MODELS, timeout, token=session.access)
    rows = catalog.get("models")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        fail("Invalid account-specific ChatGPT model catalog")
    available = {row.get("slug") for row in rows if row.get("visibility") == "list"
                 and isinstance(row.get("slug"), str)}
    return {model: "eligible" if model in available else "not_listed" for model in sorted(ALLOWED_MODELS)}


def catalog_path(registration):
    return registration.with_name(registration.name + ".catalog.jsonl")


def record_catalog(registration, eligibility):
    path = catalog_path(registration)
    record = {"observed_at": utc_now(), "channel": "openai-siwc-responses", "models": eligibility}
    descriptor = os.open(path, os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "ab") as output:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            fail("The catalog audit requires an owner-only regular file")
        output.write(json_bytes(record) + b"\n")
        output.flush()
        os.fsync(output.fileno())


def authorize_catalog(options):
    with registration_lock(options.registration) as registration:
        session = open_session(options, registration)
        eligibility = model_status(session, options.timeout)
        record_catalog(options.registration, eligibility)
    return eligibility


def response_request(plan):
    messages = plan["messages"]
    request = {"model": plan["model"], "input": [{"role": "user", "content": messages[-1]["content"]}],
               "store": False, "stream": True}
    if messages[0]["role"] == "system":
        request["instructions"] = messages[0]["content"]
    return request


def events_from(raw):
    data = []
    for line in raw.split(b"\n") + [b""]:
        line = line.removesuffix(b"\r")
        if not line and data:
            joined = b"\n".join(data)
            if joined != b"[DONE]":
                event = strict_loads(joined)
                if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                    fail("Invalid Responses stream event")
                yield event
            data = []
        elif line.startswith(b"data:"):
            data.append(line[5:].removeprefix(b" "))


def provider_code(value):
    if not isinstance(value, dict):
        return None
    error = value.get("error")
    return error.get("code") if isinstance(error, dict) else value.get("code")


def inspect_response(status, raw, model):
    details = {"model_reply": None, "returned_model": None, "usage": None}
    if status != 200:
        try:
            code = provider_code(strict_loads(raw))
        except (ValueError, UnicodeError):
            code = None
        if status == 429 or (isinstance(code, str) and code in QUOTA_CODES):
            return "quota_stop", details
        if status in (401, 402, 403):
            return "auth_rejected", details
        return ("provider_unavailable" if status >= 500 else "provider_rejected"), details
    try:
        events = list(events_from(raw))
        complete = []
        for event in events:
            kind = event["type"]
            item = event.get("item")
            if "call" in kind or "tool" in kind or (
                kind.startswith("response.output_item.") and (
                    not isinstance(item, dict) or item.get("type") not in ("message", "reasoning")
                )
            ):
                return "tool_output", details
            if kind in ("error", "response.failed", "response.incomplete"):
                code = provider_code(event.get("response", event))
                incomplete = kind == "response.incomplete"
                if isinstance(code, str) and code in QUOTA_CODES:
                    return "quota_stop", details
                return ("incomplete_response" if incomplete else "provider_rejected"), details
            if kind == "response.completed":
                complete.append(event.get("response"))
        if len(complete) != 1 or not isinstance(complete[0], dict):
            return "invalid_sse", details
        response = complete[0]
        if response.get("model") != model:
            return "model_mismatch", details
        details.update(returned_model=model, usage=response.get("usage"))
        output = response["output"]
        if response.get("status") != "completed" or not isinstance(output, list):
            return "invalid_sse", details
        if response.get("tools") or any(item.get("type") not in ("message", "reasoning") for item in output):
            return "tool_output", details
        messages = [item for item in output if item.get("type") == "message"]
        if len(messages) != 1 or messages[0].get("role") != "assistant":
            return "invalid_sse", details
        blocks = messages[0]["content"]
        if not isinstance(blocks, list) or not blocks or any(
            block.get("type") != "output_text" or not isinstance(block.get("text"), str) for block in blocks
        ):
            return "non_text_response", details
        details["model_reply"] = "".join(block["text"] for block in blocks)
        return "success", details
    except (RunError, AttributeError, KeyError, TypeError, ValueError, UnicodeError, RecursionError):
        return "invalid_sse", details


def contains_token(raw, session):
    if TOKEN_PATTERN.search(raw):
        return True
    return any(token.encode("ascii") in raw for token in (session.access, session.refresh, session.id_token))


def response_echo(raw, headers, session):
    if contains_token(raw + json_bytes(headers), session):
        return True
    if b"\\u" not in raw:
        return False
    # JSON can escape an ASCII credential even though its exact wire bytes differ.
    for line in raw.splitlines():
        try:
            value = strict_loads(line.removeprefix(b"data:").strip())
            if contains_token(json_bytes(value), session):
                return True
        except (ValueError, UnicodeError, RecursionError):
            continue
    return False


def perform(request, session, timeout):
    started = time.monotonic()
    raw, status, headers = bytearray(), None, {}
    failure = None
    try:
        with http(RESPONSES, "POST", timeout, {
            "Content-Type": "application/json", "Accept": "text/event-stream",
            "Authorization": "Bearer " + session.access,
        }, json_bytes(request)) as response:
            status = response.status
            for name in ("Content-Type", "X-Request-Id", "Retry-After"):
                if result := response.getheader(name):
                    headers[name] = result
            while line := response.readline(1024 * 1024):
                raw.extend(line)
                if len(raw) > 32 * 1024 * 1024 or time.monotonic() - started > timeout:
                    failure = "transport_failure"
                    break
    except IncompleteRead as error:
        raw.extend(error.partial)
        failure = "transport_failure"
    except (OSError, HTTPException):
        failure = "transport_failure"
    raw = bytes(raw)
    details = {}
    if response_echo(raw, headers, session):
        raw_result, headers, outcome = {"sha256": sha256(raw)}, {}, "credential_echo"
    else:
        raw_result = raw_stream(raw)
        if failure or status is None:
            outcome = "transport_failure"
        elif status == 200 and not headers.get("Content-Type", "").startswith("text/event-stream"):
            outcome = "invalid_sse"
        else:
            outcome, details = inspect_response(status, raw, request["model"])
            if contains_token(json_bytes(details), session):
                raw_result, headers, details, outcome = {"sha256": sha256(raw)}, {}, {}, "credential_echo"
    return {"model_reply": None, "returned_model": None, "usage": None, **details, "outcome": outcome,
            "response_stream": raw_result, "http_status": status, "http_headers": headers,
            "latency_ms": round((time.monotonic() - started) * 1000, 3)}


def read_jobs(pairs, registration_path):
    all_paths = [registration_path.resolve(), catalog_path(registration_path).resolve()]
    models, request_ids, jobs = set(), set(), []
    for plan_name, journal_name in pairs:
        plan_path, journal_path = Path(plan_name), Path(journal_name)
        all_paths.extend([plan_path.resolve(), journal_path.resolve()])
        raw = plan_path.read_bytes()
        plan = parse_plan(raw, require_params=False)
        planned = {payload["model"] for payload, _, _ in plan.values()}
        if len(planned) != 1 or not planned <= ALLOWED_MODELS or models & planned:
            fail("Provide a separate exploratory plan per exact requested GPT model")
        if request_ids & plan.keys():
            fail("Use request IDs that are unique across both exploratory plans")
        models |= planned
        request_ids.update(plan)
        if any(meta.get("block") != "exploratory_secondary" for _, _, meta in plan.values()):
            fail("Input plan must be from the exploratory secondary matrix")
        jobs.append((next(iter(planned)), raw, plan, journal_path))
    if len(all_paths) != len(set(all_paths)) or models != ALLOWED_MODELS:
        fail("Use unique plan, journal and registration paths and include both exact GPT model slugs")
    existing = [p for p in all_paths if p.exists()]
    if len({(p.stat().st_dev, p.stat().st_ino) for p in existing}) != len(existing):
        fail("Plans, journals and client registration cannot share filesystem objects")
    return jobs


def run(options):
    jobs = read_jobs(options.job, options.registration)
    with registration_lock(options.registration) as registration, ExitStack() as stack:
        session = open_session(options, registration)
        eligibility = model_status(session, options.timeout)
        record_catalog(options.registration, eligibility)
        queues = []
        for model, raw, plan, path in jobs:
            if eligibility[model] != "eligible":
                continue
            header = {"event": "run_header", "schema_version": 1, "phase": "exploratory_secondary",
                      "channel": "openai-siwc-responses", "input_sha256": sha256(raw),
                      "account_binding": session.identity}
            journal = stack.enter_context(Journal(path, header, plan))
            if journal.pending and not options.reconcile_unknown:
                fail("An interrupted attempt has an unknown outcome. Reconcile before resuming.")
            if not options.resume_stopped and any(last["outcome"] in HARD_STOPS for last in journal.last.values()):
                fail("A prior provider stop requires reconciliation before resuming")
            for request_id, pending in list(journal.pending.items()):
                journal.write({**pending, "event": "attempt_finished", "request_id": request_id,
                               "outcome": "interrupted_unknown", "terminal": True, "ended_at": utc_now()})
            queues.append(iter([(key, value, journal) for key, value in plan.items()
                                if not journal.last.get(key, {}).get("terminal")]))
        total = 0
        while queues:
            for queue in queues[:]:
                row = next(queue, None)
                if row is None:
                    queues.remove(queue)
                    continue
                request_id, (payload, _, metadata), journal = row
                session = refresh_if_due(session, options.timeout)
                request = response_request(payload)
                raw_request = json_bytes(request)
                if contains_token(raw_request + json_bytes(metadata), session):
                    fail("Request unexpectedly contains an OAuth credential")
                prior = journal.last.get(request_id, {})
                attempt = {"request_id": request_id, "requested_model": payload["model"],
                           "attempt": prior.get("attempt", 0) + 1, "started_at": utc_now()}
                journal.write({**attempt, "event": "attempt_started", "request_payload": request,
                               "request_sha256": sha256(raw_request), "metadata": metadata})
                result = perform(request, session, options.timeout)
                admitted = result["http_status"] == 200
                terminal = not (result["outcome"] == "quota_stop" and not admitted)
                journal.write({**attempt, **result, "event": "attempt_finished", "ended_at": utc_now(),
                               "terminal": terminal})
                total += 1
                if result["outcome"] in HARD_STOPS:
                    fail(f"Stopped the exploratory matrix after {result['outcome']}")
        return total, eligibility


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    live = actions.add_parser("run", help="Continue with ChatGPT and run the separately authorized matrix")
    authorize = actions.add_parser("authorize", help="Continue with ChatGPT and check the two model slugs without inference")
    live.add_argument("--job", action="append", nargs=2, metavar=("PLAN", "JOURNAL"), required=True)
    for command in (live, authorize):
        command.add_argument("--app-name", required=True, help="Name chosen by the user for the new OAuth client")
        command.add_argument("--registration", type=Path, required=True, help="Identifiers only, owner-only file")
        command.add_argument("--timeout", type=positive, default=240 if command is live else 20)
    score = actions.add_parser("score", help="Offline scoring of the preserved tool-free Responses journal")
    score.add_argument("--plan", type=Path, required=True)
    score.add_argument("--journal", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    live.add_argument("--resume-stopped", action="store_true")
    live.add_argument("--reconcile-unknown", action="store_true")
    live.add_argument("--included-plan-only", action="store_true",
                      help="app approval permits included ChatGPT allowance and excludes paid credits")
    options = parser.parse_args(argv)
    try:
        if options.action in ("run", "authorize"):
            if not options.app_name.strip() or any(ord(ch) < 32 for ch in options.app_name):
                fail("Provide a valid user-chosen app name")
            if options.action == "authorize":
                print(json.dumps({"attempted": 0, "models": authorize_catalog(options)}))
            else:
                if not options.included_plan_only:
                    fail("Verify that this app's authorized ChatGPT usage excludes paid credits")
                attempts, eligibility = run(options)
                print(json.dumps({"attempted": attempts, "models": eligibility}))
        else:
            rows = list(score_rows(options.plan.read_bytes(), options.journal.read_bytes()))
            with options.output.open("xb") as output:
                output.write(b"".join(json_bytes(row) + b"\n" for row in rows))
            print(f"Scored {len(rows)} exploratory results")
        return 0
    except (RunError, OSError, HTTPException, ValueError, TypeError, KeyError, UnicodeError) as error:
        print("m1_gpt_siwc:", str(error) if isinstance(error, RunError) else type(error).__name__, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
