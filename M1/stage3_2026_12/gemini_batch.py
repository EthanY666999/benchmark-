"""Freeze the M1 Gemini deployment and submit audited official Developer API batches."""

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.error
import urllib.request

from gpt_cli import frozen_plan, sha256, strict_loads


STAGE = Path(__file__).resolve().parent
RUNS = STAGE / "gemini_standard"
MODELS = ("gemini-3.8-flash", "gemini-4-neon")
PLAN_HASH = "411b4b57c5d376e69f1f5270b737da19f054bc3a28c9417b83f7740835901beb"
FREEZE = "GEMINI_STANDARD_FREEZE.json"
PREREG = "PREREG_GEMINI.md"
BASE = "https://generativelanguage.googleapis.com/v1beta/"
FIRST_BATCH = 4
MAX_OUTPUT_TOKENS = 1024
INPUT_PADDING = 128
# Eighths of a microdollar, retaining exact arithmetic at $0.375 per million.
UNITS_PER_DOLLAR = 8_000_000
LIMIT = 80 * UNITS_PER_DOLLAR
PRICE_DEC = {MODELS[0]: (3, 15), MODELS[1]: (12, 60)}
PRICE_UPPER = {MODELS[0]: (6, 30), MODELS[1]: (12, 60)}
BATCH_ID = re.compile(r"batches/[A-Za-z0-9_-]+\Z")


class BatchError(ValueError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def encoded(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"


def preserve(path, payload):
    """Write once with fsync so a later process can reconcile an interrupted POST."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        if path.is_symlink() or path.read_bytes() != payload:
            raise BatchError(f"Existing artifact differs: {path.name}") from None
        return
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


class OfficialAPI:
    def __init__(self):
        result = subprocess.run(["/usr/bin/security", "find-generic-password", "-s", "M1 Gemini API",
                                 "-a", "Ethan", "-w"], capture_output=True, check=False, timeout=20)
        key = result.stdout.strip()
        if result.returncode or not 20 <= len(key) <= 256 or any(not 33 <= char <= 126 for char in key):
            raise BatchError("The authorized Gemini Keychain entry could not be read")
        self.key = key
        self.opener = urllib.request.build_opener(NoRedirect())

    def call(self, endpoint, payload=None):
        path = endpoint.split("?", 1)[0]
        if (not any(path.startswith(prefix) for prefix in ("models/", "batches/")) and path != "batches"):
            raise BatchError("Unexpected endpoint for the official Gemini API")
        request = urllib.request.Request(BASE + endpoint, data=payload, headers={
            "x-goog-api-key": self.key.decode("ascii"), "Content-Type": "application/json",
        })
        try:
            with self.opener.open(request, timeout=30) as response:
                code, raw = response.status, response.read()
        except urllib.error.HTTPError as error:
            code, raw = error.code, error.read()
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            # Provider/transport errors can echo authorization. Record only the exception type here.
            raise BatchError(f"Official Gemini request transport failure ({type(error).__name__})") from None
        if self.key in raw:
            raise BatchError("The provider response contained credential material")
        return code, raw


def catalogue(api):
    fields = ("name", "version", "inputTokenLimit", "outputTokenLimit", "supportedGenerationMethods",
              "thinking", "temperature", "maxTemperature")
    result = {}
    for model in MODELS:
        code, raw = api.call(f"models/{model}")
        if code != 200:
            raise BatchError(f"Official catalogue for {model} returned HTTP {code}")
        row = strict_loads(raw)
        if (row.get("name") != f"models/{model}" or not row.get("version")
                or row.get("thinking") is not True or "batchGenerateContent" not in row.get("supportedGenerationMethods", ())
                or row.get("inputTokenLimit") != 1_048_576 or row.get("outputTokenLimit") != 65_536):
            raise BatchError(f"Unexpected official model entry for {model}")
        result[model] = {key: row.get(key) for key in fields}
    return result


def request_row(model, row):
    system, user = (message["content"] for message in row["messages"])
    return {
        "key": f"{model}:{row['dispatch_index']:05d}", "dispatch_index": row["dispatch_index"],
        "source_request_id": row["request_id"], "source_item_id": row["item_id"],
        "system_sha256": sha256(system.encode()), "user_sha256": sha256(user.encode()),
        "prompt_bytes": len(system.encode()) + len(user.encode()),
        "request": {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "LOW", "includeThoughts": False},
                                 "maxOutputTokens": MAX_OUTPUT_TOKENS},
        },
    }


def plan_source():
    rows, digest = frozen_plan("standard", STAGE)
    if digest != PLAN_HASH or len(rows) != 4150:
        raise BatchError("Standard source plan does not match its frozen digest and size")
    return rows


def freeze(api):
    if (STAGE / FREEZE).is_file():
        return verify()
    rows = plan_source()
    models = catalogue(api)
    paths = {}
    for model in MODELS:
        name = f"{RUNS.name}/{model}.requests.jsonl"
        data = b"".join(encoded(request_row(model, row)) for row in rows)
        preserve(STAGE / name, data)
        paths[name] = sha256(data)
    for name in (PREREG, "GPT_ANALYSIS_RULES.md", "gpt_analysis.py", "gemini_batch.py"):
        paths[name] = sha256((STAGE / name).read_bytes())
    data = encoded({"schema": 1, "status": "frozen_before_first_paid_batch", "beijing": stamp(),
                    "tier": "standard", "total_count": 8300, "per_model_count": 4150,
                    "source": "GPT_PLAN_CANDIDATES/standard.jsonl", "source_sha256": PLAN_HASH,
                    "max_payout_usd": 80, "initial_batch_per_model": FIRST_BATCH, "models": models,
                    "max_output_tokens": MAX_OUTPUT_TOKENS, "upper_prices_eighth_micro_usd": PRICE_UPPER,
                    "protocol": "Gemini Developer API v1beta batchGenerateContent",
                    "billing_balance_verified": False, "files": paths})
    preserve(STAGE / FREEZE, data)
    preserve((STAGE / FREEZE).with_suffix(".sha256"), f"{sha256(data)}  {FREEZE}\n".encode())
    return verify()


def verify():
    path = STAGE / FREEZE
    raw = path.read_bytes()
    if path.with_suffix(".sha256").read_text().split() != [sha256(raw), FREEZE]:
        raise BatchError("Gemini deployment SHA-256 mismatch")
    record = strict_loads(raw)
    if (record.get("source_sha256") != PLAN_HASH or set(record.get("models", {})) != set(MODELS)
            or record.get("max_payout_usd") != 80 or record.get("per_model_count") != 4150):
        raise BatchError("Unexpected deployment parameters")
    for name, digest in record["files"].items():
        target = STAGE / name
        if not target.resolve().is_relative_to(STAGE) or sha256(target.read_bytes()) != digest:
            raise BatchError(f"Gemini deployment artifact hash mismatch ({name})")
    return record


def load_plan(model):
    return [strict_loads(line) for line in (RUNS / f"{model}.requests.jsonl").read_bytes().splitlines()]


def reserve(model, rows, catalogue_snapshot, *, first=False):
    max_input = (len(rows) * catalogue_snapshot["inputTokenLimit"] if first else
                 sum(row["prompt_bytes"] + INPUT_PADDING for row in rows))
    max_output = len(rows) * (catalogue_snapshot["outputTokenLimit"] if first else MAX_OUTPUT_TOKENS)
    input_price, output_price = PRICE_UPPER[model]
    return ((max_input * input_price + max_output * output_price) * 6 + 4) // 5


def prepare_job(model, rows, deployment, *, opening, sequence=0):
    number = rows[0]["dispatch_index"]
    display = f"m1c-{model}-{number:05d}-{sequence:02d}-{PLAN_HASH[:12]}"
    directory = RUNS / model / display
    body = encoded({"batch": {"display_name": display, "input_config": {"requests": {
        "requests": [{"request": row["request"], "metadata": {"key": row["key"]}} for row in rows],
    }}}})
    amount = reserve(model, rows, deployment["models"][model], first=opening)
    intent = {"model": model, "created_beijing": stamp(), "display_name": display,
              "keys": [row["key"] for row in rows], "request_sha256": sha256(body),
              "reserved_units": amount, "round": sequence, "opening": opening}
    return directory, body, intent


def submit(api, directory, body, intent):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (directory / "intent.json").exists():
        raise BatchError(f"POST is already recorded for {intent['display_name']}; reconcile before any retry")
    preserve(directory / "request.json", body)
    preserve(directory / "intent.json", encoded(intent))
    model = intent["model"]
    code, raw = api.call(f"models/{model}:batchGenerateContent", body)
    preserve(directory / "create.raw.json", raw)
    result = strict_loads(raw)
    if code not in (200, 201) or not isinstance(result, dict) or not BATCH_ID.fullmatch(str(result.get("name"))):
        message = result.get("error", {}).get("message", "") if isinstance(result, dict) else ""
        # Preserve exact returned bytes, but expose only the error category in the progress output.
        failure = ("billing" if re.search(r"billing|balance|prepaid|quota", str(message), re.I) else "api_rejection")
        preserve(directory / "create.status.json", encoded({"http": code, "category": failure}))
        raise BatchError(f"{model} batch create failed: HTTP {code} ({failure})")
    preserve(directory / "accepted.json", encoded({"name": result["name"], "http": code, "beijing": stamp()}))
    print(json.dumps({"model": model, "batch": result["name"], "count": len(intent["keys"]),
                      "reservation_usd": intent["reserved_units"] / UNITS_PER_DOLLAR}), flush=True)


def opening(api, deployment):
    jobs = [prepare_job(model, load_plan(model)[:FIRST_BATCH], deployment, opening=True) for model in MODELS]
    if sum(job[2]["reserved_units"] for job in jobs) > LIMIT:
        raise BatchError("Opening batch reservations exceed the absolute experiment cap")
    for directory, body, intent in jobs:
        if (directory / "accepted.json").exists():
            existing = strict_loads((directory / "intent.json").read_bytes())
            if existing["request_sha256"] != intent["request_sha256"]:
                raise BatchError("Previously accepted opening batch differs from the frozen request")
            continue
        submit(api, directory, body, intent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("open", "verify"))
    args = parser.parse_args()
    if args.action == "verify":
        record = verify()
        print(json.dumps({"status": record["status"], "request_count": record["total_count"],
                          "sha256": sha256((STAGE / FREEZE).read_bytes())}))
        return
    RUNS.mkdir(mode=0o700, exist_ok=True)
    with (RUNS / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        api = OfficialAPI()
        opening(api, freeze(api))


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
