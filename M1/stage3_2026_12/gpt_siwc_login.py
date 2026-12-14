"""Authorize the Stage 3 app and read its ChatGPT catalog without inference."""

import argparse
import math
import os
import re
import stat
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlencode

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE.parent))
import m1_gpt_siwc as siwc
from m1_run import json_bytes, strict_loads, utc_now


APP_NAME = "M1 Task B Research"
STATE = Path.home() / ".config" / "m1-task-b"
CHANNEL = "openai-siwc-responses"
EFFORTS = {"gpt-6-luna": "medium", "gpt-6.1-sol": "low", "gpt-6.2-sol": "low"}
TIMEOUT = 20


def private_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        siwc.fail("The authorization state directory must be owner-only")
    if path.resolve().is_relative_to(STAGE):
        siwc.fail("Keep the authorization state outside the experiment directory")


def load_session(path, registration):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(descriptor, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            siwc.fail("The saved authorization must be an owner-only regular file")
        data = strict_loads(source.read(256 * 1024))
    if not isinstance(data, dict) or data.keys() != siwc.Session.__dataclass_fields__.keys():
        siwc.fail("Invalid saved authorization record")
    for field in ("access", "refresh", "id_token", "client_id", "identity", "access_subject"):
        siwc.token_value(data, field)
    if (data["client_id"] != registration.get("client_id") or data["identity"] != registration.get("identity")
            or type(data["expires"]) not in (int, float) or not math.isfinite(data["expires"])):
        siwc.fail("Saved authorization does not match the app registration")
    return siwc.Session(**data)


def catalog_for(session, *, timeout=TIMEOUT):
    raw = siwc.get_json(siwc.MODELS, timeout, token=session.access)
    rows = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        siwc.fail("Invalid account-specific ChatGPT model catalog")
    available = {}
    for item in rows:
        slug = item.get("slug")
        if not isinstance(slug, str) or slug not in EFFORTS or item.get("visibility") != "list":
            continue
        if slug in available:
            siwc.fail("Duplicate model identifier in the account catalog")
        available[slug] = {"planned_reasoning_effort": EFFORTS[slug]}
    return {"app_name": APP_NAME, "channel": CHANNEL, "observed_at": utc_now(),
            "account_binding": session.identity, "models": available}


def exchange_code(form, timeout):
    headers = {"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"}
    try:
        with siwc.http(siwc.TOKEN, "POST", timeout, headers, urlencode(form).encode("ascii")) as response:
            if response.status != 200:
                kind = siwc.response_error_category(response)
                identifier = response.headers.get("x-request-id", "")
                request_id = ""
                if re.fullmatch(r"req_[a-fA-F0-9]{12,64}|[a-fA-F0-9-]{24,64}", identifier):
                    request_id = f", request ID {identifier}"
                siwc.fail(f"OpenAI OAuth token exchange rejected with HTTP {response.status} ({kind}{request_id})")
            result = strict_loads(response.read(128 * 1024))
    except (OSError, HTTPException, ValueError):
        siwc.fail("The OpenAI OAuth token exchange could not be validated")
    if not isinstance(result, dict):
        siwc.fail("Invalid token response from OpenAI")
    return result


def authorize_once(registration_path, registration, timeout):
    siwc.jwt_module()
    keys = siwc.get_json(siwc.JWKS, timeout)
    if not isinstance(keys.get("keys"), list) or not any(
        isinstance(key, dict) and key.get("kty") == "RSA" for key in keys["keys"]
    ):
        siwc.fail("OpenAI JWKS did not include an RSA signing key")
    auth, form = siwc.browser_authorize(APP_NAME, registration)
    session = siwc.validate_tokens(exchange_code(form, timeout), keys, form["client_id"], nonce=auth.nonce)
    if registration.get("identity", session.identity) != session.identity:
        siwc.fail("The signed-in ChatGPT account differs from the saved app registration")
    siwc.write_private(registration_path, {
        "host_id": auth.host_id, "identity": session.identity, "client_id": session.client_id,
    })
    return session


def renew(session, *, state=STATE, timeout=TIMEOUT):
    """Refresh a linked account under the caller's existing registration lock."""
    renewed = siwc.refresh_if_due(session, timeout)
    if renewed is not session:
        siwc.write_private(state / "tokens.json", asdict(renewed))
    return renewed


@contextmanager
def authorized_session(*, state=STATE, open_browser=False, timeout=TIMEOUT):
    if not open_browser and not (state / "tokens.json").is_file():
        siwc.fail("No linked Stage 3 account. Complete the authorization-only step first.")
    private_directory(state)
    registration_path = state / "registration.json"
    with siwc.registration_lock(registration_path) as registration:
        session = load_session(state / "tokens.json", registration)
        if session is None:
            if not open_browser:
                siwc.fail("No linked Stage 3 account. Complete the authorization-only step first.")
            session = authorize_once(registration_path, registration, timeout)
            siwc.write_private(state / "tokens.json", asdict(session))
        if time.time() >= session.expires - 60:
            session = renew(session, state=state, timeout=timeout)
        yield session, catalog_for(session, timeout=timeout)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("authorize", "catalog"))
    args = parser.parse_args(argv)
    try:
        print("Checking authorization and the account model catalog. This command submits no inference.",
              file=sys.stderr, flush=True)
        with authorized_session(open_browser=args.action == "authorize") as (_, catalog):
            siwc.write_private(STAGE / "GPT_SIWC_CATALOG.json", catalog)
        print(json_bytes({"status": "catalog_verified", "attempted": 0,
                          "models": catalog["models"], "observed_at": catalog["observed_at"]}).decode())
        return 0
    except siwc.RunError as error:
        print(f"M1 authorization: {error}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError):
        print("M1 authorization: local state or official service could not be validated.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
