"""Drive real native Codex subagents through the desktop-bundled App Server."""

import argparse
import fcntl
import json
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from gpt_cli import clean_env, contains_credential, sha256
from gpt_native_standard import MODELS, STAGE, append_events, load, next_requests, progress


class DispatchStop(RuntimeError):
    pass


class Server:
    def __init__(self, log, cwd, *, code_mode=False):
        cli = shutil.which("codex")
        if not cli:
            raise DispatchStop("No local Codex installation")
        self.stderr = (log.parent / (log.stem + ".stderr")).open("xb")
        self.log = log.open("xb")
        self.serial = 0
        self.events = queue.Queue()
        self.code_mode = code_mode
        flags = [
            "-c", ('features.multi_agent_v2={enabled=true,non_code_mode_only=false,'
                   'root_agent_usage_hint_text="This local session exposes native collaboration in its '
                   'Code Mode catalog. Use those exposed tools for the requested child tasks."}'),
            "-c", "features.code_mode={enabled=true,direct_only_tool_namespaces=[],excluded_tool_namespaces=[]}",
        ] if code_mode else ["--enable", "multi_agent_v2"]
        self.process = subprocess.Popen(
            [cli, "app-server", "--listen", "stdio://",
             "--disable", "apps", "--disable", "plugins", "--disable", "shell_tool",
             "-c", 'forced_login_method="chatgpt"',
             "-c", 'web_search="disabled"', "-c", "mcp_servers={}", *flags],
            cwd=cwd, env=clean_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.stderr, start_new_session=True,
        )
        threading.Thread(target=self.read_lines, daemon=True).start()

    def read_lines(self):
        try:
            for line in self.process.stdout:
                self.events.put(json.loads(line))
        except (OSError, ValueError):
            self.events.put(DispatchStop("Invalid App Server event stream"))
        finally:
            self.events.put(DispatchStop("App Server stream closed"))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
        self.log.close()
        self.stderr.close()

    def send(self, method, params=None, *, request=True):
        row = {"method": method}
        if params is not None:
            row["params"] = params
        if request:
            self.serial += 1
            row["id"] = self.serial
        self.process.stdin.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
        self.process.stdin.flush()
        return row.get("id")

    def read(self, deadline, observer=None):
        try:
            row = self.events.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            raise DispatchStop("App Server did not reply within the allotted time") from None
        if isinstance(row, Exception):
            raise row
        if "method" in row and "id" in row:
            raise DispatchStop("App Server asked the client to approve an operation")
        if "method" in row:
            if contains_credential(row):
                raise DispatchStop("Potential credential in an App Server event")
            self.log.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
            self.log.flush()
            if observer:
                observer(row)
        return row

    def rpc(self, method, params=None, *, observer=None, seconds=30):
        serial = self.send(method, params)
        deadline = time.monotonic() + seconds
        while True:
            row = self.read(deadline, observer)
            if row.get("id") != serial:
                continue
            if "error" in row:
                raise DispatchStop(f"{method} rejected by App Server ({row['error'].get('code')})")
            return row["result"]

    def initialize(self):
        self.rpc("initialize", {
            "clientInfo": {"name": "m1_local_research", "version": "1", "title": "M1 local research"},
            "capabilities": {"experimentalApi": True},
        })
        self.send("initialized", request=False)
        account = self.rpc("account/read", {"refreshToken": False}).get("account")
        if not account or account.get("type") != "chatgpt" or account.get("planType") != "pro":
            raise DispatchStop("App Server is not signed into personal ChatGPT Pro")

    def quota(self):
        result = self.rpc("account/rateLimits/read")
        limits = (result.get("rateLimitsByLimitId") or {}).get("codex") or result["rateLimits"]
        main = limits.get("primary") or {}
        return {"ordinary": result.get("ordinaryUsageAllowed"), "plan": limits.get("planType"),
                "used": main.get("usedPercent"), "mins": main.get("windowDurationMins"),
                "reset": main.get("resetsAt"), "credits": (limits.get("credits") or {}).get("balance")}


def require_quota(quota, initial):
    if (quota["ordinary"] is not True or quota["plan"] != "pro" or type(quota["used"]) not in (int, float)
            or not 0 <= quota["used"] < 80 or quota["credits"] is None or quota["credits"] != initial["credits"]):
        raise DispatchStop("Pro usage guard stopped main experiment dispatch")


class Observe:
    def __init__(self, expected, thread_id):
        self.expected = {(r["model"], r["effort"], r["prompt"]): r for r in expected}
        self.tags = {r["tag"]: r for r in expected}
        self.thread_id = thread_id
        self.launched = {}
        self.replies = {}
        self.starts = {}
        self.arguments = {}
        self.child_events = {}
        self.code_cells = []
        self.finished = None

    def __call__(self, row):
        method, params = row.get("method"), row.get("params", {})
        thread_id = params.get("threadId")
        if thread_id != self.thread_id:
            if isinstance(thread_id, str):
                self.child_events.setdefault(thread_id, []).append(row)
            return
        if method == "rawResponseItem/completed":
            raw = params["item"]
            if raw.get("type") == "function_call" and raw.get("name") in {"spawn_agent", "collaboration.spawn_agent"}:
                args = json.loads(raw["arguments"])
                self.arguments[raw["call_id"]] = args
            if raw.get("type") == "custom_tool_call" and raw.get("name") == "exec":
                self.code_cells.append(raw["input"].strip())
        if method == "turn/completed":
            self.finished = params["turn"]["status"]
        if method != "item/completed":
            return
        item = params["item"]
        if item["type"] == "subAgentActivity" and item["kind"] == "started":
            tag = item.get("agentPath", "").rsplit("/", 1)[-1]
            intended = self.tags.get(tag)
            if (intended is None or tag in self.starts or item.get("model") != intended["model"]
                    or item.get("reasoningEffort") != intended["effort"]):
                raise DispatchStop("A native v2 child has an unexpected tag or effective configuration")
            self.starts[tag] = item
        if item["type"] == "collabAgentToolCall":
            if item["tool"] == "spawnAgent":
                key = item.get("model"), item.get("reasoningEffort"), item.get("prompt")
                receivers = item.get("receiverThreadIds", [])
                if (key not in self.expected or len(receivers) != 1 or item["status"] != "completed"
                        or key in self.launched or receivers[0] in self.launched.values()):
                    raise DispatchStop("The coordinator emitted an unmatched or duplicate child spawn")
                self.launched[key] = receivers[0]
            elif item["tool"] not in {"wait", "listAgents"}:
                raise DispatchStop("The coordinator used a child control other than spawn and wait")
            for agent, state in item.get("agentsStates", {}).items():
                if state.get("status") == "completed" and isinstance(state.get("message"), str):
                    reply = state["message"]
                    if agent in self.replies and self.replies[agent] != reply:
                        raise DispatchStop("Conflicting raw replies for one native child")
                    self.replies[agent] = reply
        elif item["type"] not in {"userMessage", "agentMessage", "reasoning", "plan", "subAgentActivity"}:
            raise DispatchStop("Unexpected coordinator tool activity")

    def match_native_v2(self):
        literal = code_source(list(self.tags.values())).strip() in self.code_cells
        for tag, launch in self.starts.items():
            intended = self.tags[tag]
            agent = launch["agentThreadId"]
            expected = intended["model"], intended["effort"], intended["prompt"]
            if (expected in self.launched or agent in self.launched.values()):
                raise DispatchStop("Repeated native v2 child")
            records = self.child_events.get(agent, [])
            items = [row["params"]["item"] for row in records if row["method"] == "item/completed"]
            actual_inputs = [item for item in items if item["type"] == "userMessage"]
            actual_starts = [row for row in records if row["method"] == "turn/started"]
            raw_items = [row["params"]["item"] for row in records if row["method"] == "rawResponseItem/completed"]
            raw_inputs = [item for item in raw_items if item.get("type") == "agent_message"]
            if any(item.get("type") not in {"message", "agent_message", "reasoning",
                                            "configuration_update", "additional_tools"} for item in raw_items):
                raise DispatchStop("The raw child response contains a tool call or an unrecognized item")
            argument = self.arguments.get(launch["id"])
            for item in actual_inputs:
                content = item.get("content", [])
                if len(content) != 1 or content[0].get("type") != "text" or content[0].get("text") != intended["prompt"]:
                    raise DispatchStop("A child user message differs from its frozen question")
            if raw_inputs:
                agent_path = launch["agentPath"]
                envelope = f"Message Type: NEW_TASK\nTask name: {agent_path}\nSender: /root\nPayload:\n"
                if (len(raw_inputs) != 1 or raw_inputs[0].get("recipient") != agent_path
                        or raw_inputs[0].get("author") != "/root" or raw_inputs[0].get("content") != [
                            {"type": "input_text", "text": envelope + intended["prompt"]}
                        ]):
                    raise DispatchStop("A child agent-message input differs from the frozen question")
            if argument is not None:
                if (argument.get("message") != intended["prompt"] or argument.get("fork_turns") != "none"
                        or argument.get("task_name") != tag):
                    raise DispatchStop("Native v2 spawn arguments differ from the frozen question")
            elif len(actual_inputs) + len(raw_inputs) == 0:
                raise DispatchStop("App Server did not expose the original text sent to a native child")
            elif not literal:
                raise DispatchStop("The exact no-fork Code Mode spawn instructions are missing")
            if len(actual_starts) != 1:
                raise DispatchStop("A native child did not have exactly one observed turn")
            finished = [row for row in records if row["method"] == "turn/completed"]
            if len(finished) != 1 or finished[0]["params"]["turn"]["status"] != "completed":
                raise DispatchStop("A native child turn is incomplete or failed")
            if any(item["type"] not in {"agentMessage", "userMessage", "reasoning"} for item in items):
                raise DispatchStop("A native child used a tool or emitted an unknown entry")
            messages = [item for item in items if item["type"] == "agentMessage"]
            final = [item for item in messages if item.get("phase") == "final_answer"]
            visible = final or messages
            if len(visible) != 1 or not isinstance(visible[0].get("text"), str):
                raise DispatchStop("No unique native child final message")
            if agent in self.replies and self.replies[agent] != visible[0]["text"]:
                raise DispatchStop("Child final text differs from the native wait receipt")
            self.launched[expected] = agent
            self.replies[agent] = visible[0]["text"]

    def payloads(self):
        self.match_native_v2()
        if self.finished != "completed" or set(self.launched) != set(self.expected):
            raise DispatchStop("A completed coordinator turn with the full intended batch is required")
        if set(self.replies) != set(self.launched.values()):
            raise DispatchStop("A raw final reply is missing or refers to an unknown child")
        receipts = []
        for key, row in self.expected.items():
            agent = self.launched[key]
            receipts.append({**{field: row[field] for field in ("model", "effort", "index", "request_id")},
                             "agent": agent, "status": "completed", "text": self.replies[agent]})
        return receipts


def with_tags(expected):
    return [{**request, "tag": f"m1_{request['model'].rsplit('-', 1)[-1]}_{request['index']:05d}"}
            for request in expected]


def code_source(expected):
    jobs = [{"task_name": row["tag"], "fork_turns": "none", "model": row["model"],
             "reasoning_effort": row["effort"], "message": row["prompt"]} for row in expected]
    return "const jobs = " + json.dumps(jobs, ensure_ascii=False, separators=(",", ":")) + (
        ";\nfor (const job of jobs) {\n  text(await tools.collaboration__spawn_agent(job));\n}"
    )


def native_batch(api, cwd, expected, timeout):
    parent = api.rpc("thread/start", {
        "model": "gpt-6.1-sol", "modelProvider": "openai", "allowProviderModelFallback": False,
        "cwd": cwd, "ephemeral": True, "approvalPolicy": "never", "sandbox": "read-only",
        "config": {"agents.max_concurrent_threads_per_session": len(expected)},
        "experimentalRawEvents": True,
    })["thread"]
    if parent.get("ephemeral") is not True:
        raise DispatchStop("The coordinator must be ephemeral")
    expected = with_tags(expected)
    observer = Observe(expected, parent["id"])
    route = ""
    if api.code_mode:
        route = (
            "Call the functions.exec tool with exactly the JavaScript below as the raw input. "
            "Do not add code fences, a pragma, or reformatted data. This script launches the native children. "
            "After the call returns, wait for those already launched children. Do not launch them again.\n"
            + code_source(expected) + "\n\n"
        )
    instructions = route + (
        "Use your native spawn_agent tool now. For every record below, call spawn_agent exactly once "
        "with task_name set to tag, the model and reasoning_effort from the record, fork_turns set to none, "
        "and message set to the exact decoded prompt string. Do not include any labels, IDs, quotes, "
        "or other words in a child's message. Do not solve the prompts yourself. After spawning, use "
        "the wait tool until every child has finished, without sending children any further messages. "
        "Then reply DONE. Process only the records listed. No other tools are needed.\n"
        + json.dumps(expected, ensure_ascii=False)
    )
    api.rpc("turn/start", {"threadId": parent["id"], "effort": "low",
             "input": [{"type": "text", "text": instructions}]}, observer=observer)
    deadline = time.monotonic() + timeout
    while observer.finished is None:
        api.read(deadline, observer)
    return observer.payloads()


def audit_file(log, expected):
    with log.open() as stream:
        rows = [json.loads(line) for line in stream]
    roots = [row["params"]["thread"]["id"] for row in rows if row.get("method") == "thread/started"]
    if not roots:
        raise DispatchStop("Saved App Server events lack a coordinator thread")
    observer = Observe(with_tags(expected), roots[0])
    for row in rows:
        observer(row)
    return observer.payloads()


def commit_receipts(receipts, quota, log):
    now = datetime.now(timezone.utc).isoformat()
    events = []
    for row in receipts:
        common = {field: row[field] for field in ("model", "index", "request_id", "agent")}
        common.update(capture_file=log.name, captured_utc=now)
        events.extend((
            {**common, "event": "dispatched", "effort": row["effort"],
             "transport": "desktop-bundled-app-server-native-subagent"},
            {**common, "event": "finished", "status": row["status"], "text": row["text"]},
        ))
    events.append({"event": "usage", "label": log.stem, "usage": quota, "captured_utc": now})
    return append_events(events)


def queue_items(plan, state, size):
    counts = {model: len([key for key in state[1] if key[0] == model]) for model in MODELS}
    slots = {model: 0 for model in MODELS}
    for _ in range(size):
        eligible = [model for model in MODELS if counts[model] + slots[model] < len(plan)]
        if not eligible:
            break
        slots[min(eligible, key=lambda model: counts[model] + slots[model])] += 1
    requests = []
    for model, number in slots.items():
        if number:
            for item in next_requests(plan, state, model, number):
                item["prompt"] = item.pop("message")
                requests.append(item)
    return requests


def standard_loop(folder, size, max_batches):
    if size < 1 or size > 6:
        raise DispatchStop("A local batch may have at most six native children")
    marker_path = folder / "automation-validated.json"
    if not marker_path.is_file():
        raise DispatchStop("Verify one exact native App Server batch before continuing the standard queue")
    validation = json.loads(marker_path.read_text())
    probe_log = folder / Path(validation["probe_log"]).name
    probe_plan = folder / Path(validation["probe_plan"]).name
    if (sha256(probe_log.read_bytes()) != validation["probe_log_sha256"]
            or sha256(probe_plan.read_bytes()) != validation["probe_plan_sha256"]
            or sha256(Path(__file__).read_bytes()) != validation["dispatcher_sha256"]):
        raise DispatchStop("The supporting native App Server evidence changed")
    verified = audit_file(probe_log, json.loads(probe_plan.read_text())["requests"])
    _, original_state = load()
    for row in verified:
        receipt = original_state[2].get((row["model"], row["index"]))
        if not receipt or receipt["agent"] != row["agent"] or receipt["text"] != row["text"]:
            raise DispatchStop("The validating native App Server receipts are absent from the experiment")
    with (folder / "run.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DispatchStop("The standard queue already has a driver") from None
        if list(folder.glob("*.pending.json")):
            raise DispatchStop("Reconcile the retained pending batch before starting any more requests")
        batch_count = 0
        while max_batches is None or batch_count < max_batches:
            plan, state = load()
            status = progress(plan, state)
            if any(row["pending"] for row in status["models"].values()):
                raise DispatchStop("The experiment journal has nonterminal subagent requests")
            requests = queue_items(plan, state, size)
            if not requests:
                print(json.dumps(status), flush=True)
                return
            ids = [int(path.name.split(".")[0]) for path in folder.glob("[0-9]*.json") if
                   path.name.split(".")[0].isdigit()]
            token = f"{max(ids, default=0) + 1:04d}"
            pending = folder / (token + ".pending.json")
            log = folder / (token + ".app-events.jsonl")
            with tempfile.TemporaryDirectory(prefix="m1-native-batch-") as cwd, Server(
                log, cwd, code_mode=validation.get("code_mode") is True
            ) as api:
                api.initialize()
                before = api.quota()
                require_quota(before, state[0]["usage"])
                with pending.open("x") as file:
                    json.dump({"requests": requests, "before": before}, file, ensure_ascii=False)
                    file.flush()
                    os.fsync(file.fileno())
                receipts = native_batch(api, cwd, requests, 540)
                after = api.quota()
                status = commit_receipts(receipts, after, log)
                pending.rename(folder / (token + ".completed.json"))
                print(json.dumps(status), flush=True)
                require_quota(after, state[0]["usage"])
            batch_count += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quota-only", action="store_true")
    parser.add_argument("--batch-file", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--audit-file", type=Path)
    parser.add_argument("--continue-standard", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--code-mode", action="store_true")
    args = parser.parse_args()
    if args.continue_standard:
        return standard_loop(STAGE / "native_standard_batches", args.batch_size, args.max_batches)
    if args.audit_file and args.batch_file:
        batch = json.loads(args.batch_file.read_text())
        print(json.dumps(audit_file(args.audit_file, batch["requests"]), ensure_ascii=False))
        return
    if args.quota_only == (args.batch_file is not None):
        parser.error("Pass --quota-only or --batch-file")
    if args.log is None:
        parser.error("--log is required for a live App Server connection")
    with tempfile.TemporaryDirectory(prefix="m1-native-batch-") as cwd, Server(
        args.log, cwd, code_mode=args.code_mode
    ) as api:
        api.initialize()
        quota = api.quota()
        if args.quota_only:
            print(json.dumps(quota))
            return
        if not args.log.resolve().is_relative_to(STAGE):
            raise DispatchStop("Batch evidence must be stored with the experiment")
        batch = json.loads(args.batch_file.read_text())
        require_quota(quota, batch["initial_usage"])
        results = native_batch(api, cwd, batch["requests"], 420)
        following = api.quota()
        print(json.dumps({"before": quota, "after": following, "receipts": results}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except DispatchStop as error:
        raise SystemExit(str(error)) from None
