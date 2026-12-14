"""Run one isolated, metered turn through the desktop Codex App Server."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import queue
import signal
import stat
import subprocess
import tempfile
import threading
import time

from gpt_cli import GateError, clean_env, contains_credential, strict_loads
from gpt_codex_quota import QuotaMeterUnavailable, QuotaStop, WeeklyCutoff, require_dispatch_quota, require_pro_account
from gpt_codex_session import (
    ACCOUNT_EVENTS, TOOLS_OFF, audit_events, check_thread, digest, initialize, isolated_cwd,
    mcp_inventory_request, rpc, thread_result, verify_mcp_inventory, verify_settings, wire_bytes,
)


CODEX_BINARY = Path("/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex")
CONTROL_IDS = {10, 11, 12}


def local_auth_directory():
    return Path.home() / ".codex"


@contextmanager
def isolated_server_home():
    auth = local_auth_directory() / "auth.json"
    attributes = auth.lstat()
    if not stat.S_ISREG(attributes.st_mode) or attributes.st_uid != os.getuid() or attributes.st_mode & 0o077:
        raise GateError("Existing desktop Codex auth must be a private regular file owned by this user")
    base = Path("/private/tmp") if Path("/private/tmp").is_dir() else Path("/tmp")
    with tempfile.TemporaryDirectory(prefix="m1-codex-home-", dir=base) as path:
        home = Path(path).resolve()
        (home / auth.name).symlink_to(auth)
        yield home


def server_command(home):
    if not CODEX_BINARY.is_file():
        raise GateError("Could not find the desktop bundle's Codex executable")
    original_home = json.dumps(str(local_auth_directory().resolve()), ensure_ascii=False)
    link = json.dumps(str(home / "auth.json"), ensure_ascii=False)
    rule = f"(version 1) (allow default) (deny file-write* (subpath {original_home}) (literal {link}))"
    return [
        "/usr/bin/sandbox-exec", "-p", rule, str(CODEX_BINARY), "--no-daemon", "app-server",
        "--listen", "stdio://", "-c", 'forced_login_method="chatgpt"', "-c", 'model_provider="openai"',
        "-c", 'cli_auth_credentials_store="file"',
        "-c", 'web_search="disabled"', "-c", 'history.persistence="none"',
        "-c", "project_doc_max_bytes=0", "-c", "agents.enabled=false",
        *(flag for feature in TOOLS_OFF for flag in ("--disable", feature)),
    ]


def private_file(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


class AppServer:
    def __init__(self, cwd, home, raw, diagnostics, input_log):
        self.events = queue.Queue()
        self.notifications = []
        self.raw = raw
        self.input_log = input_log
        self.reader_error = None
        env = {**clean_env(), "CODEX_HOME": str(home)}
        self.process = subprocess.Popen(
            server_command(home), cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=diagnostics, start_new_session=True,
        )
        self.reader = threading.Thread(target=self.collect, daemon=True)
        self.reader.start()

    def collect(self):
        try:
            for line in self.process.stdout:
                try:
                    event = strict_loads(line)
                    if not isinstance(event, dict) or not line.endswith(b"\n"):
                        raise ValueError("invalid event envelope")
                except (TypeError, ValueError):
                    if not contains_credential(line.decode("utf-8", errors="replace")):
                        self.raw.write(line)
                        self.raw.flush()
                    raise GateError("App Server emitted an invalid or truncated JSON event") from None
                if "method" in event or event.get("id") not in CONTROL_IDS:
                    if contains_credential(event):
                        raise GateError("App Server event may contain a credential and was withheld from the archive")
                    self.raw.write(line)
                    self.raw.flush()
                self.events.put(event)
        except (OSError, ValueError) as error:
            self.reader_error = error
        finally:
            self.events.put(self.reader_error or GateError("App Server closed its event stream"))

    def close(self):
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.reader.join(timeout=5)
        if self.reader.is_alive():
            raise GateError("App Server event reader did not finish")
        self.process.stdin.close()
        self.process.stdout.close()

    def send(self, message):
        data = wire_bytes(message)
        if message.get("id") not in CONTROL_IDS:
            self.input_log.write(data)
            self.input_log.flush()
            os.fsync(self.input_log.fileno())
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def next(self, deadline):
        try:
            event = self.events.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            raise GateError("App Server response deadline elapsed") from None
        if isinstance(event, Exception):
            raise event
        if "method" in event:
            if "id" in event:
                raise GateError(f"App Server requested a tool, approval, or unknown operation: {event['method']}")
            self.notifications.append(event)
        return event

    def call(self, message, timeout=20):
        self.send(message)
        return self.response(message, timeout)

    def response(self, message, timeout):
        deadline = time.monotonic() + timeout
        while True:
            event = self.next(deadline)
            if "method" in event:
                continue
            if event.get("id") != message["id"]:
                raise GateError("App Server response did not match the outstanding request")
            if "error" in event or not isinstance(event.get("result"), dict):
                raise GateError(f"App Server rejected {message['method']} (code {event.get('error', {}).get('code')})")
            return event["result"]

    def finish_turn(self, thread_id, turn_id, timeout):
        deadline = time.monotonic() + timeout
        checked = 0
        while True:
            while checked < len(self.notifications):
                event = self.notifications[checked]
                checked += 1
                if event.get("method") == "turn/completed":
                    params = event["params"]
                    if params.get("threadId") != thread_id or params["turn"].get("id") != turn_id:
                        raise GateError("App Server completed an unexpected thread or turn")
                    return
            event = self.next(deadline)
            if "method" not in event:
                raise GateError("App Server returned an unsolicited RPC response during inference")


def verify_before_turn(events, request, cwd, thread_id, allowed_warning=None):
    seen_thread = False
    for event in events:
        method, params = event["method"], event["params"]
        if method in ACCOUNT_EVENTS:
            if method == "account/updated" and params.get("authMode") not in (None, "chatgpt"):
                raise GateError("unexpected account authentication mode")
        elif method == "remoteControl/status/changed" and params.get("status") == "disabled":
            continue
        elif method == "thread/started":
            if seen_thread or check_thread(params["thread"], cwd) != thread_id:
                raise GateError("pre-turn thread is not the independently attested thread")
            seen_thread = True
        elif method == "thread/status/changed" and params.get("threadId") == thread_id:
            continue
        elif method == "thread/settings/updated" and params.get("threadId") == thread_id:
            verify_settings(params["threadSettings"], request, cwd)
        elif allowed_warning is not None and allowed_warning(event, thread_id):
            allowed_warning = None
        else:
            raise GateError(f"unexpected pre-turn App Server notification: {method}")
    if not seen_thread:
        raise GateError("pre-turn empty thread creation notification has not been observed")


def execute(request, directory, *, timeout=180, auditor=audit_events):
    """Launch and audit one turn; never retry or dispatch another turn here."""
    started = time.monotonic()
    allowed_warning = None
    if auditor is not audit_events:
        from gpt_codex_native_audit import audit_native_events, code_mode_warning

        if auditor is not audit_native_events:
            raise GateError("Unknown supplemental auditor")
        allowed_warning = code_mode_warning
    directory = Path(directory)
    directory.mkdir(mode=0o700, exist_ok=False)
    stdout_path, stderr_path, input_path = (directory / name for name in ("stdout.jsonl", "stderr.log", "input.jsonl"))
    operational = {"turn_requested": False, "quota_before": None, "quota_after": None, "stop_after": True}
    transport_reason = None
    with isolated_cwd() as cwd:
        with private_file(stdout_path) as raw, private_file(stderr_path) as diagnostics, private_file(input_path) as input_log:
            server = None
            try:
                with isolated_server_home() as home:
                    server = AppServer(cwd, home, raw, diagnostics, input_log)
                    try:
                        run_turn(server, cwd, request, operational, stderr_path, timeout, allowed_warning)
                    finally:
                        server.close()
                        if server.reader_error is not None:
                            raise server.reader_error
            except QuotaMeterUnavailable as error:
                operational.update(quota_before=error.snapshot, meter_retry=True)
                transport_reason = str(error)
            except QuotaStop as error:
                operational["quota_before"] = error.snapshot
                transport_reason = str(error)
            except (KeyError, TypeError, ValueError, OSError) as error:
                transport_reason = str(error)
            finally:
                for stream in (raw, diagnostics, input_log):
                    stream.flush()
                    os.fsync(stream.fileno())
        result = auditor(request, cwd, stdout_path.read_bytes(), stderr_path.read_bytes())
        if transport_reason:
            result.update(eligible=False, verdict=None, reason=transport_reason)
        result.update(operational, cwd=str(cwd), input_sha256=digest(input_path.read_bytes()),
                      elapsed_seconds=round(time.monotonic() - started, 6))
        if not result["eligible"]:
            result["stop_after"] = True
        with private_file(directory / "receipt.json") as receipt:
            receipt.write(wire_bytes(result))
            receipt.flush()
            os.fsync(receipt.fileno())
    return result


def run_turn(server, cwd, request, operational, stderr_path, timeout, allowed_warning):
    server.call(initialize())
    server.send(rpc("initialized"))
    account = server.call(rpc("account/read", {"refreshToken": False}, 10))
    require_pro_account(account)
    thread = server.call(request.thread_start(cwd))
    thread_id = thread_result(thread, request, cwd)
    verify_mcp_inventory(server.call(mcp_inventory_request(thread_id)))
    try:
        report = server.call(rpc("account/rateLimits/read", request_id=11))
    except (OSError, GateError) as error:
        raise QuotaMeterUnavailable(f"Weekly Codex meter read failed: {error}") from error
    operational["quota_before"] = require_dispatch_quota(account, report, now=time.time())
    verify_before_turn(server.notifications, request, cwd, thread_id, allowed_warning)
    if stderr_path.stat().st_size:
        raise GateError("App Server emitted diagnostics before the turn; review stderr.log")

    message = request.turn_start(thread_id, cwd)
    operational["turn_requested"] = True
    turn_id = server.call(message, timeout=timeout)["turn"]["id"]
    server.finish_turn(thread_id, turn_id, timeout)
    try:
        report = server.call(rpc("account/rateLimits/read", request_id=12))
        operational["quota_after"] = require_dispatch_quota(account, report, now=time.time())
        operational["stop_after"] = False
    except WeeklyCutoff as error:
        operational.update(quota_after=error.snapshot, stop_after=True, stop_reason=str(error))
    except (QuotaStop, OSError, GateError) as error:
        operational.update(stop_after=False, quota_read_error=str(error))
