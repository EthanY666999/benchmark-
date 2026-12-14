"""Offline request construction and raw-event audit for M1's isolated Codex sessions."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

from gpt_cli import GateError, frozen_plan, objects, strict_verdict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS = {"gpt-6-luna": "medium", "gpt-6.1-terra": "low"}
DISPATCH_GATE = "正式派发暂停，等待 Ethan 指示恢复。"
TOOLS_OFF = (
    "apps", "apps_early_resource_discovery", "plugins", "recommended_plugins", "shell_tool",
    "shell_snapshot", "multi_agent", "multi_agent_v2", "multi_agent_v2_dynamic_tools",
    "code_mode", "code_mode_host", "code_mode_only", "enable_mcp_apps", "memories",
    "request_permissions_tool", "unified_exec", "unified_exec_tty", "computer_use", "browser_use",
    "browser_use_external", "browser_use_full_cdp_access", "in_app_browser",
    "standalone_web_search", "hooks", "skill_search", "tool_suggest", "image_generation", "view_image",
    "fast_mode", "ultrafast_mode",
)
READ_ONLY = {"type": "readOnly", "networkAccess": False}
REPLY_IDS = {1, 2, 3, 4}
ITEM_TYPES = {"userMessage", "agentMessage", "reasoning"}
RAW_TYPES = {"message", "reasoning", "configuration_update", "additional_tools"}
DELTAS = {
    "item/agentMessage/delta", "item/reasoning/summaryTextDelta",
    "item/reasoning/summaryPartAdded", "item/reasoning/textDelta",
}
ACCOUNT_EVENTS = {"account/rateLimits/updated", "account/updated"}
THREAD_EVENTS = {"thread/status/changed"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rpc(method, params=None, request_id=None):
    envelope = {"method": method}
    if params is not None:
        envelope["params"] = params
    if request_id is not None:
        envelope["id"] = request_id
    return envelope


@dataclass(frozen=True)
class SessionRequest:
    request_id: str
    plan_sha256: str
    model: str
    system_text: str
    user_text: str

    @property
    def effort(self):
        return MODELS[self.model]

    @property
    def user_sha256(self):
        return digest(self.user_text.encode("utf-8"))

    def thread_start(self, cwd):
        return rpc("thread/start", {
            "model": self.model,
            "modelProvider": "openai",
            "allowProviderModelFallback": False,
            "cwd": str(check_cwd(cwd)),
            "approvalPolicy": "never",
            "sandbox": "read-only",
            "ephemeral": True,
            "experimentalRawEvents": True,
            "environments": [],
            "dynamicTools": [],
            "baseInstructions": self.system_text,
            "config": {
                "model_reasoning_effort": self.effort,
                "forced_login_method": "chatgpt",
                "web_search": "disabled",
                "agents": {"enabled": False},
                "history": {"persistence": "none"},
                "project_doc_max_bytes": 0,
                "mcp_servers": {},
                "features": dict.fromkeys(TOOLS_OFF, False),
            },
        }, 2)

    def turn_start(self, thread_id, cwd):
        return rpc("turn/start", {
            "threadId": thread_id,
            "cwd": str(check_cwd(cwd)),
            "approvalPolicy": "never",
            "sandboxPolicy": dict(READ_ONLY),
            "environments": [],
            "model": self.model,
            "effort": self.effort,
            "serviceTierForTurn": "default",
            "input": [{"type": "text", "text": self.user_text, "text_elements": []}],
        }, 3)


def initialize():
    return rpc("initialize", {
        "clientInfo": {"name": "m1-isolated-session", "version": "1"},
        "capabilities": {"experimentalApi": True},
    }, 1)


def mcp_inventory_request(thread_id):
    return rpc("mcpServerStatus/list", {"threadId": thread_id, "detail": "toolsAndAuthOnly"}, 4)


def verify_mcp_inventory(result):
    if result.get("data") != [] or result.get("nextCursor") is not None:
        raise GateError("thread-specific MCP inventory is nonempty or incomplete")


def frozen_request(tier, index, model):
    if model not in MODELS:
        raise GateError("unknown experiment model configuration")
    rows, plan_sha256 = frozen_plan(tier)
    if type(index) is not int or not 1 <= index <= len(rows):
        raise GateError("request index outside the frozen tier")
    row = rows[index - 1]
    return SessionRequest(row["request_id"], plan_sha256, model,
                          row["messages"][0]["content"], row["messages"][1]["content"])


def check_cwd(cwd):
    path = Path(cwd).resolve(strict=True)
    if path.is_relative_to(PROJECT_ROOT) or not path.is_dir() or any(path.iterdir()):
        raise GateError("experiment cwd must be a real empty directory outside M1")
    return path


@contextmanager
def isolated_cwd():
    base = Path("/private/tmp") if Path("/private/tmp").is_dir() else Path("/tmp")
    with tempfile.TemporaryDirectory(prefix="m1-codex-row-", dir=base) as cwd:
        yield check_cwd(cwd)


def wire_bytes(message):
    return (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def preserve_raw(directory, stdout, stderr):
    """Create a fresh owner-only record of original App Server stream bytes."""
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=False, exist_ok=False)
    for name, data in (("stdout.jsonl", stdout), ("stderr.log", stderr)):
        path = directory / name
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())


def check_thread(thread, cwd):
    if (not isinstance(thread.get("id"), str) or not thread["id"] or thread.get("ephemeral") is not True
            or thread.get("cwd") != str(cwd) or thread.get("turns") != [] or thread.get("environments") != []
            or thread.get("forkedFromId") is not None or thread.get("path") is not None
            or thread.get("parentThreadId") is not None or thread.get("attachedToThreadId") is not None):
        raise GateError("session is not an independent empty ephemeral thread")
    return thread["id"]


def thread_result(result, request, cwd):
    if (result.get("cwd") != str(cwd) or result.get("model") != request.model
            or result.get("modelProvider") != "openai" or result.get("approvalPolicy") != "never"
            or result.get("reasoningEffort") != request.effort or result.get("sandbox") != READ_ONLY
            or result.get("serviceTier") not in (None, "default")
            or result.get("instructionSources") != []):
        raise GateError("thread/start result does not attest the requested configuration")
    return check_thread(result["thread"], cwd)


def verify_settings(settings, request, cwd):
    if (settings.get("cwd") != str(cwd) or settings.get("approvalPolicy") != "never"
            or settings.get("modelProvider") != "openai" or settings.get("model") != request.model
            or settings.get("effort") != request.effort or settings.get("sandboxPolicy") != READ_ONLY
            or settings.get("serviceTier") not in (None, "default")
            or settings.get("environments") != []):
        raise GateError("thread settings changed or cannot be verified")


def item_check(item):
    if item["type"] not in ITEM_TYPES or not isinstance(item.get("id"), str) or not item["id"]:
        raise GateError(f"tool, read, or unknown normalized item: {item['type']}")


def input_text(content, kind):
    if (not isinstance(content, list) or len(content) != 1 or content[0].get("type") != kind
            or not isinstance(content[0].get("text"), str) or content[0].get("text_elements", []) != []):
        raise GateError("user event does not contain one unannotated plain-text input")
    return content[0]["text"]


def check_input(content, kind, request):
    actual = digest(input_text(content, kind).encode("utf-8"))
    if actual != request.user_sha256:
        raise GateError("frozen user text SHA-256 differs from the original event")
    return actual


def raw_item(item, request):
    if item["type"] not in RAW_TYPES:
        raise GateError(f"tool, read, or unknown raw response item: {item['type']}")
    if item["type"] != "message":
        return None
    if item.get("role") not in {"user", "assistant", "system", "developer"}:
        raise GateError("unknown role in raw response message")
    if item["role"] == "user":
        return check_input(item["content"], "input_text", request)
    return None


def audit_events(request, cwd, stdout, stderr=b""):
    """Fail closed on an incomplete or unexpected isolated App Server event stream."""
    record = {
        "request_id": request.request_id, "plan_sha256": request.plan_sha256,
        "requested_model": request.model, "requested_effort": request.effort,
        "returned_model": None, "expected_user_sha256": request.user_sha256,
        "frozen_system_sha256": digest(request.system_text.encode("utf-8")),
        "stdout_sha256": digest(stdout), "stderr_sha256": digest(stderr),
        "eligible": False, "verdict": None,
    }
    try:
        if stderr.strip():
            raise GateError("unreviewed App Server diagnostics are present in stderr")
        verified = inspect_events(request, Path(cwd), stdout)
        record.update(verified, eligible=True, reason=None)
    except (KeyError, AttributeError, TypeError, ValueError, UnicodeError, RecursionError) as exc:
        record["reason"] = str(exc)
    return record


def inspect_events(request, cwd, stdout):
    if not cwd.is_absolute() or cwd != cwd.resolve() or cwd.is_relative_to(PROJECT_ROOT):
        raise GateError("recorded cwd is not absolute and outside M1")
    replies = {}
    started_thread = None
    turn_id = None
    complete = False
    opened = {}
    closed = set()
    seen_raw_user = False
    user_hash = None
    final = []
    usage = None
    for event in objects(stdout):
        method = event.get("method")
        if method is None:
            response_id = event["id"]
            if (type(response_id) is not int or response_id not in REPLY_IDS or response_id in replies
                    or "error" in event or not isinstance(event.get("result"), dict)):
                raise GateError("unexpected or failed RPC response")
            result = event["result"]
            if response_id == 2:
                thread_id = thread_result(result, request, cwd)
                if 1 not in replies or started_thread not in (None, thread_id):
                    raise GateError("inconsistent thread/start response")
            if response_id == 4:
                if 2 not in replies or turn_id is not None:
                    raise GateError("MCP inventory was captured outside the pre-turn window")
                verify_mcp_inventory(result)
            if response_id == 3 and 4 not in replies:
                raise GateError("turn/start RPC preceded thread and MCP verification")
            replies[response_id] = result
            continue
        if "id" in event:
            raise GateError(f"App Server requested a tool, approval, or unknown action: {method}")
        params = event["params"]
        if method in ACCOUNT_EVENTS:
            if method == "account/updated" and params.get("authMode") not in (None, "chatgpt"):
                raise GateError("unexpected account authentication mode")
            continue
        if method == "remoteControl/status/changed" and params.get("status") == "disabled":
            continue
        if method == "thread/started":
            if started_thread is not None or turn_id is not None:
                raise GateError("more than one thread start")
            started_thread = check_thread(params["thread"], cwd)
            if 2 in replies and started_thread != replies[2]["thread"]["id"]:
                raise GateError("thread/start event and RPC response disagree")
            continue
        if 2 not in replies or params.get("threadId") != replies[2]["thread"]["id"]:
            raise GateError(f"unbound or unexpected event: {method}")
        if method in THREAD_EVENTS:
            continue
        if method == "thread/settings/updated":
            verify_settings(params["threadSettings"], request, cwd)
            continue
        if method == "turn/started":
            turn = params["turn"]
            if 4 not in replies or turn_id is not None or not isinstance(turn.get("id"), str) or not turn["id"]:
                raise GateError("more than one turn or missing turn ID")
            if (turn.get("status") != "inProgress" or turn.get("error") is not None
                    or turn.get("items") != [] or turn.get("rootTurnId") not in (None, turn["id"])):
                raise GateError("turn did not start from a fresh empty state")
            turn_id = turn["id"]
            continue
        if turn_id is None:
            raise GateError(f"event precedes the turn: {method}")
        if method == "turn/completed":
            turn = params["turn"]
            if (complete or turn.get("id") != turn_id or turn.get("status") != "completed"
                    or turn.get("error") is not None or turn.get("rootTurnId") not in (None, turn_id)):
                raise GateError("turn did not complete normally exactly once")
            for item in turn["items"]:
                item_check(item)
                if item["id"] not in closed:
                    raise GateError("turn contains an unaudited normalized item")
            complete = True
            continue
        if params.get("turnId") != turn_id:
            raise GateError(f"event refers to an unexpected turn: {method}")
        if method == "thread/tokenUsage/updated":
            usage = params["tokenUsage"]
            continue
        if complete:
            raise GateError(f"unexpected event after turn completion: {method}")
        if method == "turn/moderationMetadata":
            metadata = params["metadata"]
            if not isinstance(metadata, dict) or metadata.get("tool_call") or metadata.get("tool_response"):
                raise GateError("moderation event contains tool activity or cannot be audited")
            continue
        if method == "rawResponse/completed":
            if not isinstance(params.get("responseId"), str) or not params["responseId"]:
                raise GateError("unidentifiable raw response completion")
            continue
        if method in DELTAS:
            continue
        if method == "rawResponseItem/completed":
            witnessed = raw_item(params["item"], request)
            if witnessed is not None:
                if seen_raw_user:
                    raise GateError("more than one original raw user response item")
                seen_raw_user = True
            continue
        if method not in {"item/started", "item/completed"}:
            raise GateError(f"tool, read, or unknown App Server event: {method}")
        item = params["item"]
        item_check(item)
        item_id, kind = item["id"], item["type"]
        if method == "item/started":
            if item_id in opened or item_id in closed:
                raise GateError("duplicate normalized item ID")
            opened[item_id] = kind
            if kind == "userMessage":
                check_input(item["content"], "text", request)
            continue
        if item_id in closed or opened.pop(item_id, kind) != kind:
            raise GateError("duplicate or inconsistent completed item")
        closed.add(item_id)
        if kind == "userMessage":
            if user_hash is not None or final:
                raise GateError("more than one user item or user item after answer")
            user_hash = check_input(item["content"], "text", request)
        if kind == "agentMessage":
            phase = item.get("phase")
            if phase not in {None, "commentary", "partial_answer", "final_answer"}:
                raise GateError("unknown assistant message phase")
            if phase in {None, "final_answer"}:
                final.append(item["text"])
    if set(replies) != REPLY_IDS or not started_thread or not complete or opened or user_hash is None:
        raise GateError("missing RPC, thread, turn, or original user-message audit evidence")
    if replies[3]["turn"].get("id") != turn_id or len(final) != 1:
        raise GateError("one matching turn and one final answer are required")
    verdict, reason = strict_verdict(final[0])
    if reason:
        raise GateError(reason)
    return {
        "thread_id": started_thread, "turn_id": turn_id, "observed_user_sha256": user_hash,
        "raw_user_item_seen": seen_raw_user, "token_usage": usage, "verdict": verdict,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    audit = subparsers.add_parser("audit", help="audit retained stream files against a frozen request")
    audit.add_argument("tier")
    audit.add_argument("index", type=int)
    audit.add_argument("model", choices=MODELS)
    audit.add_argument("cwd", type=Path)
    audit.add_argument("log_directory", type=Path)
    subparsers.add_parser("dispatch", help="show why formal dispatch is paused")
    args = parser.parse_args(argv)
    if args.operation == "dispatch":
        parser.exit(2, DISPATCH_GATE + "\n")
    request = frozen_request(args.tier, args.index, args.model)
    result = audit_events(request, args.cwd, (args.log_directory / "stdout.jsonl").read_bytes(),
                          (args.log_directory / "stderr.log").read_bytes())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
