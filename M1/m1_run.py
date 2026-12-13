"""Send one tool-free chat completion per planned row, with a durable attempt journal.

The journal records attempt_started before dispatch and attempt_finished afterward.
Analyze terminal attempt_finished rows and join on request_id. An incomplete
attempt may have been billed. Reconcile before recording it as a failure and
continuing via --reconcile-unknown. Retried transport failures or rate-limited
requests can also have incurred provider charges. The journal reports usage
returned by the provider and does not prove billing for any attempt.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import base64
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import sys
import threading
import time
from urllib.parse import urlsplit


SECRET_ENV = "ZHIXINGYUN_API_KEY"
SHA256 = re.compile(r"[0-9a-f]{64}")
REQUEST_FIELDS = {
    "temperature", "top_p", "max_tokens", "max_completion_tokens", "seed",
    "reasoning_effort", "response_format", "enable_thinking", "thinking",
    "stream", "n", "verbosity", "service_tier",
}
TOOL_FIELDS = {"tools", "tool_choice", "parallel_tool_calls", "functions", "function_call"}
TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
STOP_STATUS = {401, 402, 403}
QUOTA_ERRORS = (
    "insufficient_quota", "quota_exceeded", "billing_hard_limit_reached",
    "insufficient_balance", "insufficient credits", "insufficient balance",
    "insufficient quota", "quota exceeded", "out of quota", "credit balance is too low",
    "余额不足", "额度已用尽", "额度用尽", "账户欠费",
)
REPORTED_HEADERS = ("content-type", "retry-after", "x-request-id", "request-id")


class RunError(Exception):
    """An invalid plan, unverified freeze, or unsafe recovery state."""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def strict_loads(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def invalid_constant(_):
        raise ValueError("non-finite JSON number")

    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid_constant)


def parse_plan(raw, secret=None, *, require_params=True):
    planned = {}
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = strict_loads(line)
        except (ValueError, UnicodeError):
            raise RunError(f"input line {number}: invalid JSON") from None
        if not isinstance(row, dict):
            raise RunError(f"input line {number}: expected a JSON object")
        if row.keys() & TOOL_FIELDS:
            raise RunError(f"input line {number}: tools and functions are prohibited")
        request_id, model = row.get("request_id"), row.get("model")
        messages = row.get("messages")
        params = row.get("params", None if require_params else {})
        if not isinstance(request_id, str) or not request_id.strip() or request_id in planned:
            raise RunError(f"input line {number}: missing or duplicate request_id")
        if not isinstance(model, str) or not model.strip():
            raise RunError(f"input line {number}: missing model")
        if not isinstance(params, dict) or params.keys() - REQUEST_FIELDS:
            raise RunError(f"input line {number}: parameters must use supported tool-free fields")
        if ("stream" in params and params["stream"] is not False) or (
            "n" in params and (type(params["n"]) is not int or params["n"] != 1)
        ):
            raise RunError(f"input line {number}: stream must be false and n must be 1")
        if not isinstance(messages, list) or not messages or not all(
            isinstance(message, dict)
            and message.keys() == {"role", "content"}
            and isinstance(message["content"], str)
            and bool(message["content"].strip())
            for message in messages
        ):
            raise RunError(f"input line {number}: messages require plain text role and content")
        if [message["role"] for message in messages] not in (["user"], ["system", "user"]):
            raise RunError(f"input line {number}: expected one user message and optional leading system message")
        payload = {"model": model, "messages": messages, **params}
        try:
            encoded = json_bytes(payload)
            serialized_row = json_bytes(row)
        except (ValueError, UnicodeError):
            raise RunError(f"input line {number}: non-serializable data") from None
        if secret and secret.encode("utf-8") in serialized_row:
            raise RunError(f"input line {number}: contains the configured credential")
        metadata = {key: value for key, value in row.items() if key not in {"request_id", "model", "messages", "params"}}
        planned[request_id] = (payload, encoded, metadata)
    if not planned:
        raise RunError("empty request plan")
    return planned


def verify_freeze(root, request_path, request_data, manifest_path, expected):
    if not SHA256.fullmatch(expected or ""):
        raise RunError("confirm requires a lowercase SHA-256 via --freeze-sha256")
    manifest_raw = manifest_path.read_bytes()
    if sha256(manifest_raw) != expected:
        raise RunError("freeze manifest SHA-256 mismatch")
    try:
        manifest = strict_loads(manifest_raw)
        files = manifest["files"]
        request_relative = request_path.resolve().relative_to(root).as_posix()
    except (KeyError, TypeError, ValueError, UnicodeError):
        raise RunError("invalid freeze manifest or request path outside project") from None
    if not isinstance(files, dict) or not {"PREREG.md", request_relative} <= files.keys():
        raise RunError("freeze manifest must include PREREG.md and the request plan")
    for relative, expected_file_hash in files.items():
        relative_path = Path(relative)
        if (
            relative_path.is_absolute() or ".." in relative_path.parts
            or not relative_path.parts or relative_path.as_posix() != relative
            or not isinstance(expected_file_hash, str) or not SHA256.fullmatch(expected_file_hash)
        ):
            raise RunError("freeze manifest contains an invalid path or hash")
        path = root.joinpath(relative_path)
        if path.resolve() != path or not path.is_file():
            raise RunError(f"frozen file missing or symlinked: {relative}")
        data = request_data if relative == request_relative else path.read_bytes()
        if sha256(data) != expected_file_hash:
            raise RunError(f"frozen file SHA-256 mismatch: {relative}")
    return {root / relative for relative in files} | {manifest_path.resolve()}


def validate_endpoint(endpoint):
    try:
        parsed = urlsplit(endpoint)
        valid = (
            parsed.scheme == "https" and bool(parsed.hostname)
            and not parsed.username and not parsed.password and "@" not in parsed.netloc
            and not parsed.query and not parsed.fragment and "?" not in endpoint and "#" not in endpoint
            and parsed.path.endswith("/chat/completions")
            and not any(char.isspace() for char in endpoint)
        )
        port = parsed.port
    except ValueError:
        valid, port = False, None
    if not valid or port == 0:
        raise RunError("endpoint must be a verified HTTPS /chat/completions URL without credentials or query")
    return parsed


@dataclass
class Reply:
    status: int | None
    body: bytes | None
    headers: dict
    transport_error: str | None = None
    complete: bool = False


def post(endpoint, request, secret, timeout):
    connection = http.client.HTTPSConnection(endpoint.hostname, endpoint.port, timeout=timeout)
    status, headers = None, {}
    try:
        connection.request(
            "POST", endpoint.path, body=request,
            headers={"Authorization": "Bearer " + secret, "Content-Type": "application/json", "Accept": "application/json"},
        )
        response = connection.getresponse()
        status = response.status
        headers = {header: response.getheader(header) for header in REPORTED_HEADERS if response.getheader(header) is not None}
        return Reply(status, response.read(), headers, complete=True)
    except http.client.IncompleteRead as error:
        return Reply(status, error.partial, headers, type(error).__name__)
    except (OSError, http.client.HTTPException) as error:
        return Reply(status, None, headers, type(error).__name__)
    finally:
        connection.close()


def reply_details(reply, secret):
    body, raw_json = reply.body, None
    result = {
        "http_status": reply.status,
        "http_headers": reply.headers,
        "response_complete": reply.complete,
        "response_text": None,
        "response_base64": None,
        "response_sha256": sha256(body) if body is not None else None,
        "transport_error": reply.transport_error,
        "returned_model": None,
        "usage": None,
    }
    secret_bytes = secret.encode("utf-8")
    echoed = secret_bytes in json_bytes(reply.headers) or (body is not None and secret_bytes in body)
    if body is not None and not echoed:
        try:
            result["response_text"] = body.decode("utf-8")
        except UnicodeError:
            result["response_base64"] = base64.b64encode(body).decode("ascii")
        if result["response_text"] is not None:
            try:
                decoded = strict_loads(result["response_text"])
                echoed = secret_bytes in json_bytes(decoded)
                if isinstance(decoded, dict):
                    raw_json = decoded
            except (ValueError, UnicodeError, RecursionError):
                pass
    if echoed:
        # The digest and byte count remain available for provider reconciliation.
        result.update(http_headers={}, response_text=None, response_base64=None, response_bytes=len(body or b""))
        return result, "credential_echo"
    if raw_json is not None:
        model, usage = raw_json.get("model"), raw_json.get("usage")
        result["returned_model"] = model if isinstance(model, str) else None
        result["usage"] = usage if isinstance(usage, dict) else None
    status = reply.status
    error_value = raw_json.get("error") if raw_json is not None else None
    if error_value is not None:
        error_text = str(error_value).casefold()
    elif status is not None and status >= 400:
        error_text = (result["response_text"] or "").casefold()
    else:
        error_text = ""
    if status in STOP_STATUS or any(marker in error_text for marker in QUOTA_ERRORS):
        return result, "provider_stop"
    if status is not None and 200 <= status < 300:
        return result, "success" if reply.complete else "incomplete_success"
    if reply.transport_error is not None and (
        status is None or status in TRANSIENT_STATUS
    ):
        return result, "retryable_transport"
    if status in TRANSIENT_STATUS:
        return result, "retryable_status"
    return result, "nonretryable_status"


def retry_after_seconds(value):
    if not value:
        return 0.0
    try:
        seconds = float(value)
        return max(0.0, seconds) if math.isfinite(seconds) else 0.0
    except ValueError:
        try:
            stamp = parsedate_to_datetime(value)
            if stamp.tzinfo is not None:
                return max(0.0, (stamp - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            pass
        return 0.0


class Journal:
    def __init__(self, filename, header, plan):
        self.filename = filename
        self.header = header
        self.plan = plan
        self.last = {}
        self.pending = {}
        self.lock = threading.Lock()
        self.file = None

    def __enter__(self):
        descriptor = os.open(self.filename, os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        self.file = os.fdopen(descriptor, "a+b")
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise RunError("journal must be a regular file")
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.load()
        except BlockingIOError:
            self.file.close()
            raise RunError("another process holds the journal lock") from None
        except BaseException:
            self.file.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.file.close()

    def load(self):
        self.file.seek(0)
        for line_number, line in enumerate(self.file, 1):
            if not line.endswith(b"\n"):
                raise RunError(f"journal line {line_number}: incomplete tail, preserve and reconcile before retrying")
            try:
                row = strict_loads(line)
            except (ValueError, UnicodeError):
                raise RunError(f"journal line {line_number}: invalid JSON") from None
            if not isinstance(row, dict):
                raise RunError(f"journal line {line_number}: expected an object")
            if line_number == 1:
                if {key: row.get(key) for key in self.header} != self.header:
                    raise RunError("journal was created with different run settings")
            else:
                self.track(row, line_number)
        if self.file.tell() == 0:
            self.write({**self.header, "created_at": utc_now()})

    def track(self, row, line_number=None):
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or request_id not in self.plan:
            raise RunError(f"invalid journal request_id at line {line_number}")
        last = self.last.get(request_id, {})
        if row.get("event") == "attempt_started":
            if request_id in self.pending or last.get("terminal") or row.get("attempt") != last.get("attempt", 0) + 1:
                raise RunError(f"unexpected journal attempt at line {line_number}")
            self.pending[request_id] = {key: row[key] for key in ("attempt", "started_at", "requested_model")}
        elif row.get("event") == "attempt_finished":
            started = self.pending.get(request_id)
            if started is None or row.get("attempt") != started["attempt"] or type(row.get("terminal")) is not bool:
                raise RunError(f"unmatched journal finish at line {line_number}")
            self.pending.pop(request_id)
            self.last[request_id] = {key: row.get(key) for key in (
                "attempt", "outcome", "terminal", "retry_not_before_unix",
            )}
        else:
            raise RunError(f"invalid journal event at line {line_number}")

    def write(self, row):
        with self.lock:
            self.file.write(json_bytes(row) + b"\n")
            self.file.flush()
            os.fsync(self.file.fileno())
            if row["event"] != "run_header":
                self.track(row)


class Pacer:
    def __init__(self, rps, stopped):
        self.interval = 1 / rps
        self.stopped = stopped
        self.lock = threading.Lock()
        self.next_start = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_start)
            self.next_start = start + self.interval
        return not self.stopped.wait(start - now)


def execute(args, request_plan, endpoint, secret, journal):
    if journal.pending and not args.reconcile_unknown:
        raise RunError(
            f"{len(journal.pending)} started attempt(s) lack a recorded outcome. "
            "Reconcile provider usage before resuming. The journal was preserved."
        )
    for request_id, unfinished in list(journal.pending.items()):
        journal.write({
            **unfinished, "event": "attempt_finished", "request_id": request_id,
            "phase": args.phase, "ended_at": utc_now(), "latency_ms": None,
            "http_status": None, "response_text": None, "returned_model": None,
            "usage": None, "outcome": "interrupted_unknown", "terminal": True,
            "retry_not_before_unix": None,
        })
    blocked = {"provider_stop", "credential_echo"}
    if not args.resume_stopped and any(row.get("outcome") in blocked for row in journal.last.values()):
        raise RunError("journal records a provider or credential stop. Reconcile it before using --resume-stopped")

    stopped = threading.Event()
    pacer = Pacer(args.rps, stopped)
    remaining = [(request_id, journal.last.get(request_id)) for request_id in request_plan
                 if not journal.last.get(request_id, {}).get("terminal", False)]

    def run_request(item):
        request_id, previous = item
        payload, encoded, metadata = request_plan[request_id]
        initial_attempt = previous["attempt"] + 1 if previous else 1
        if previous and previous.get("retry_not_before_unix") is not None:
            if stopped.wait(max(0.0, previous["retry_not_before_unix"] - time.time())):
                return
        for attempt in range(initial_attempt, args.attempts + 1):
            if not pacer.wait() or stopped.is_set():
                return
            started = utc_now()
            base = {
                "request_id": request_id, "attempt": attempt,
                "requested_model": payload["model"], "phase": args.phase,
            }
            try:
                journal.write({
                    **base, "event": "attempt_started", "started_at": started,
                    "request_payload": payload, "request_sha256": sha256(encoded), "metadata": metadata,
                })
                started_tick = time.monotonic()
                reply = post(endpoint, encoded, secret, args.timeout)
                elapsed = round((time.monotonic() - started_tick) * 1000, 3)
                fields, outcome = reply_details(reply, secret)
                should_stop = outcome in blocked
                if should_stop:
                    stopped.set()
                retryable = outcome in {"retryable_transport", "retryable_status"} or (
                    outcome == "provider_stop" and reply.status is not None and reply.status >= 400
                )
                terminal = not retryable or attempt == args.attempts
                delay = min(args.max_backoff, max(random.uniform(0.5, 1.0) * 2 ** min(attempt, 12),
                                                  retry_after_seconds(reply.headers.get("retry-after"))))
                journal.write({
                    **base, **fields, "event": "attempt_finished", "started_at": started,
                    "ended_at": utc_now(), "latency_ms": elapsed, "outcome": outcome,
                    "terminal": terminal,
                    "retry_not_before_unix": time.time() + delay if retryable and not terminal and not should_stop else None,
                })
                if terminal or should_stop or stopped.wait(delay):
                    return
            except BaseException:
                stopped.set()
                raise

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        try:
            list(pool.map(run_request, remaining))
        except BaseException:
            stopped.set()
            raise
    if stopped.is_set():
        raise RunError("provider or credential requested a stop. Review attempt outcomes before resuming")
    final = [row for row in journal.last.values() if row.get("terminal")]
    return {"planned": len(request_plan), "terminal": len(final),
            "successful_http": sum(row["outcome"] == "success" for row in final)}


def positive(value):
    try:
        amount = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive finite number") from None
    if not math.isfinite(amount) or amount <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return amount


def bounded_integer(minimum, maximum):
    def parse(value):
        try:
            number = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer from {minimum} to {maximum}") from None
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"expected an integer from {minimum} to {maximum}")
        return number
    return parse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="immutable JSONL request plan")
    parser.add_argument("--output", type=Path, required=True, help="append-only attempt journal")
    parser.add_argument("--endpoint", required=True, help="verified full HTTPS provider chat completions endpoint")
    parser.add_argument("--phase", choices=("dev", "confirm"), required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--freeze-manifest", type=Path, help="required for confirm, maps relative paths to SHA-256 in files")
    parser.add_argument("--freeze-sha256", help="independently recorded SHA-256 of the freeze manifest")
    parser.add_argument("--workers", type=bounded_integer(1, 64), default=4)
    parser.add_argument("--rps", type=positive, default=2)
    parser.add_argument("--timeout", type=positive, default=180)
    parser.add_argument("--attempts", type=bounded_integer(1, 12), default=3, help="total attempts per planned request")
    parser.add_argument("--max-backoff", type=positive, default=60)
    parser.add_argument("--resume-stopped", action="store_true", help="resume after resolving a previous provider stop")
    parser.add_argument("--reconcile-unknown", action="store_true",
                        help="mark interrupted requests as failures without replay after checking provider usage")
    args = parser.parse_args(argv)

    try:
        secret = os.environ.get(SECRET_ENV, "")
        if not secret or not secret.isascii() or any(char.isspace() for char in secret):
            raise RunError(f"set {SECRET_ENV} in the environment")
        if secret in args.endpoint:
            raise RunError("endpoint contains the configured credential")
        endpoint = validate_endpoint(args.endpoint)
        request_raw = args.input.read_bytes()
        request_path = args.input.resolve()
        protected = {request_path}
        if args.phase == "confirm":
            if args.freeze_manifest is None or args.freeze_sha256 is None:
                raise RunError("confirm requires --freeze-manifest and --freeze-sha256")
            protected |= verify_freeze(args.project_root.resolve(), request_path, request_raw,
                                       args.freeze_manifest, args.freeze_sha256)
        elif args.freeze_manifest is not None or args.freeze_sha256 is not None:
            raise RunError("use --phase confirm with freeze arguments")
        output = args.output
        if output.resolve() in protected or (output.exists() and any(output.samefile(path) for path in protected)):
            raise RunError("journal must not overwrite a plan or frozen file")
        request_plan = parse_plan(request_raw, secret)
        header = {
            "event": "run_header", "schema_version": 1, "endpoint": args.endpoint,
            "input_sha256": sha256(request_raw), "phase": args.phase,
            "freeze_sha256": args.freeze_sha256, "attempts": args.attempts,
        }
        with Journal(output, header, request_plan) as journal:
            print(json.dumps(execute(args, request_plan, endpoint, secret, journal)))
        return 0
    except RunError as error:
        print(f"m1_run: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"m1_run: local I/O error ({type(error).__name__}, errno={error.errno})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
