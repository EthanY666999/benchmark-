"""Reproduce CLI model diagnostic behavior using only a synthetic local SSE server."""

import json
import os
import shutil
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


REQUESTED_MODEL = "gpt-6.1-sol"
DIFFERENT_MODEL = "gpt-6.2-sol"
VERDICT = '{"verdict":"NOT_ENOUGH_INFO"}'
LOG_FILTER = "error,codex_core::session=info,codex_api::sse::responses=trace"
TRACE_PREFIX = "TRACE codex_api::sse::responses: SSE event: "
ENV_KEYS = {"HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TERM"}
CASES = (
    ("matches", (REQUESTED_MODEL,), (REQUESTED_MODEL,)),
    ("reroutes", (DIFFERENT_MODEL,), (DIFFERENT_MODEL,)),
    ("missing", (None,), (None,)),
    ("header_only", (REQUESTED_MODEL,), (None,)),
    ("continuation_missing", (REQUESTED_MODEL, None), (REQUESTED_MODEL, None)),
)


def events(index, last, model):
    item = {
        "id": f"msg_{index}", "type": "message", "role": "assistant", "status": "completed",
        "phase": "final_answer" if last else "commentary",
        "content": [{"type": "output_text", "text": VERDICT if last else "Synthetic intermediate reply.",
                     "annotations": []}],
    }
    usage = {
        "input_tokens": 10, "output_tokens": 6, "total_tokens": 16,
        "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0},
    }
    response = {"id": f"resp_{index}", "status": "completed", "end_turn": last, "usage": usage}
    if model is not None:
        response["model"] = model
    return [
        {"type": "response.created", "response": {"id": response["id"]}},
        {"type": "response.output_item.added", "output_index": 0, "item": item},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": response},
    ]


class MockResponses(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        if self.path != "/v1/responses" or self.headers.get("Authorization") or size > 1024 * 1024:
            self.send_error(400)
            return
        body = json.loads(self.rfile.read(size))
        index = len(self.server.requests)
        self.server.requests.append(body.get("model"))
        if index >= len(self.server.headers):
            self.send_error(400)
            return
        last = index + 1 == len(self.server.headers)
        payload = b"".join(
            b"data: " + json.dumps(event).encode("utf-8") + b"\n\n"
            for event in events(index + 1, last, self.server.completion_models[index])
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        if self.server.headers[index] is not None:
            self.send_header("OpenAI-Model", self.server.headers[index])
        self.end_headers()
        self.wfile.write(payload)


def command(binary, port, work):
    # Seatbelt applies to the whole CLI process. Only the unprivileged mock port can be contacted.
    policy = f'(version 1) (allow default) (deny network-outbound) (allow network-outbound (remote tcp "localhost:{port}"))'
    settings = {
        "model_provider": '"m1_offline_mock"',
        "model_providers.m1_offline_mock.name": '"M1 loopback mock"',
        "model_providers.m1_offline_mock.base_url": f'"http://127.0.0.1:{port}/v1"',
        "model_providers.m1_offline_mock.wire_api": '"responses"',
        "model_providers.m1_offline_mock.requires_openai_auth": "false",
        "model_providers.m1_offline_mock.supports_websockets": "false",
        "web_search": '"disabled"', "mcp_servers": "{}", "features.apps": "false",
        "analytics.enabled": "false", "cli_auth_credentials_store": '"file"',
    }
    args = [
        "/usr/bin/sandbox-exec", "-p", policy, binary, "--no-daemon", "--ask-for-approval", "never",
        "exec", "--ephemeral", "--json", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
        "--sandbox", "read-only", "--color", "never", "--cd", str(work), "--model", REQUESTED_MODEL,
    ]
    for key, value in settings.items():
        args += ["-c", f"{key}={value}"]
    return args + ["Synthetic transport test prompt."]


def inspect(name, proc, calls, expected_headers, expected_models):
    if proc.returncode != 0 or calls != [REQUESTED_MODEL] * len(expected_models):
        raise RuntimeError(f"{name}: process exit or local request count unexpected")
    stdout = [json.loads(line) for line in proc.stdout.splitlines()]
    if stdout[-1]["type"] != "turn.completed":
        raise RuntimeError(f"{name}: no successful CLI turn completion")
    trace = [json.loads(line.split(TRACE_PREFIX, 1)[1]) for line in proc.stderr.splitlines()
             if TRACE_PREFIX in line]
    starts = [event["response"]["id"] for event in trace if event["type"] == "response.created"]
    completions = [event["response"] for event in trace if event["type"] == "response.completed"]
    model_messages = [line.split("codex_core::session: ", 1)[1] for line in proc.stderr.splitlines()
                      if "codex_core::session: server reported model " in line]
    if (starts != [f"resp_{i + 1}" for i in range(len(expected_models))]
            or [entry["id"] for entry in completions] != starts
            or [entry.get("model") for entry in completions] != list(expected_models)):
        raise RuntimeError(f"{name}: raw SSE response IDs/models differ from mock")
    observed = next((model for model in expected_headers if model), None)
    if bool(model_messages) != bool(observed) or (observed and f"server reported model {observed} " not in model_messages[0]):
        raise RuntimeError(f"{name}: native model diagnostic differs from mock")
    print(json.dumps({
        "case": name, "post_count": len(calls), "cli_turn_completed": True,
        "response_ids": starts, "terminal_models": [entry.get("model") for entry in completions],
        "native_model_diagnostics": model_messages,
    }))


def main():
    binary = shutil.which("codex")
    if binary is None or not Path("/usr/bin/sandbox-exec").is_file():
        raise SystemExit("This loopback audit needs macOS Seatbelt and the installed Codex CLI.")
    safe_env = {key: value for key, value in os.environ.items() if key in ENV_KEYS}
    with tempfile.TemporaryDirectory(prefix="m1-transport-loopback-") as data:
        root = Path(data)
        state, work = root / "state", root / "item"
        state.mkdir()
        work.mkdir()
        env = {**safe_env, "CODEX_HOME": str(state), "NO_PROXY": "127.0.0.1,localhost", "RUST_LOG": LOG_FILTER}
        with ThreadingHTTPServer(("127.0.0.1", 0), MockResponses) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                for name, headers, completion_models in CASES:
                    server.requests = []
                    server.headers = headers
                    server.completion_models = completion_models
                    process = subprocess.run(
                        command(binary, server.server_port, work), cwd=work, env=env,
                        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20, check=False,
                    )
                    inspect(name, process, server.requests, headers, completion_models)
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    main()
