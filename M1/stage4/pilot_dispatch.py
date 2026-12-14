"""Dispatch only the sealed, budgeted three-model Stage 4 development pilot."""

from decimal import Decimal
import fcntl
import json
import os
import subprocess
import sys
import time
from urllib.request import Request, build_opener

from pilot_plan import CAP, ROOT, STAGE, PILOT_MODELS, digest
from m1_billing import NoRedirect, provider_get, read_spend
from m1_run import SECRET_ENV, utc_now


GATEWAY = "https://token.ai-galaxy.com/v1/chat/completions"
MARKET = "https://gpu.ai-galaxy.cn/api/deepai/get_model_list"
OUT = STAGE / "pilot_run"
TARIFF_FIELDS = ("billing_expr", "billing_mode", "discount", "ordinary_pricing", "model_price",
                 "model_ratio", "completion_ratio", "enable_groups", "quota_type")


def verify_plan():
    path = STAGE / "PILOT_PLAN_MANIFEST.json"
    if path.with_suffix(".sha256").read_text().split() != [digest(path.read_bytes()), path.name]:
        raise ValueError("The sealed development plan has changed")
    manifest = json.loads(path.read_bytes())
    if (tuple(manifest["models"]) != PILOT_MODELS or Decimal(manifest["cap_cny"]) != CAP
            or sum(Decimal(row["reserved_cny"]) for row in manifest["batches"]) > CAP):
        raise ValueError("Unexpected model or pilot exposure")
    for filename, expected in manifest["files"].items():
        path = ROOT / filename
        if not path.resolve().is_relative_to(ROOT) or expected != digest(path.read_bytes()):
            raise ValueError(f"Frozen pilot input differs: {filename}")
    for batch in manifest["batches"]:
        path = STAGE / batch["path"]
        if not path.resolve().is_relative_to(STAGE / "pilot_plans") or digest(path.read_bytes()) != batch["sha256"]:
            raise ValueError(f"Frozen pilot batch differs: {path.name}")
    return manifest


def verify_market():
    baseline = json.loads((ROOT / "data/raw/zhixingyun/public_market_models.json").read_bytes())["data"]
    request = Request(MARKET, data=b"session=", headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"})
    with build_opener(NoRedirect()).open(request, timeout=20) as reply:
        public = json.load(reply)["data"]
    previous = {row["model_name"]: row for row in baseline["models"]}
    current = {row["model_name"]: row for row in public["models"]}
    for model in PILOT_MODELS:
        if model not in current or any(current[model].get(k) != previous[model].get(k) for k in TARIFF_FIELDS):
            raise ValueError(f"The public tariff changed for {model}")
    if public.get("group_ratio") != baseline.get("group_ratio"):
        raise ValueError("The public account-group rate changed")
    return public.get("pricing_version")


def read_retry(reader):
    for attempt in range(3):
        try:
            return reader()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def append_budget(data):
    path = OUT / "billing.jsonl"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def prior_events():
    path = OUT / "billing.jsonl"
    if path.is_file():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return []


def main():
    secret = os.environ.get(SECRET_ENV)
    if not secret:
        raise ValueError(f"Set {SECRET_ENV} in the process environment")
    manifest = verify_plan()
    OUT.mkdir(exist_ok=True, mode=0o700)
    with (OUT / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        authorized = {row["id"] for row in read_retry(lambda: provider_get("/v1/models", secret))["data"]}
        if not set(PILOT_MODELS) <= authorized:
            raise ValueError("The current key does not authorize all three frozen pilot models")
        version = read_retry(verify_market)
        events = prior_events()
        start = next((row["ledger"] for row in events if row["event"] == "pilot_start"), None)
        if start is None:
            start = read_retry(lambda: read_spend("stage4_pilot_start"))
            append_budget({"event": "pilot_start", "ledger": start, "verified_tariff_version": version})
        admitted = {row["plan"] for row in events if row["event"] == "batch_admission"}
        settled = {row["plan"] for row in events if row["event"] == "batch_terminal"}
        if admitted != settled:
            raise ValueError("An admitted pilot batch lacks terminal confirmation. Reconcile its raw journal first.")

        for batch in manifest["batches"]:
            name = batch["path"]
            if name in settled:
                continue
            reserve = Decimal(batch["reserved_cny"])
            remaining = sum(Decimal(row["reserved_cny"]) for row in manifest["batches"] if row["path"] not in settled)
            before = read_retry(lambda: read_spend(f"stage4_pilot:{name}:before"))
            if before["quota_per_cny"] != start["quota_per_cny"] or before["used_quota"] < start["used_quota"]:
                raise ValueError("Official key ledger is inconsistent with the pilot baseline")
            spent = Decimal(before["used_quota"] - start["used_quota"]) / before["quota_per_cny"]
            if Decimal(before["balance_cny"]) < Decimal("1.2") * reserve or spent + remaining > CAP:
                raise ValueError("The current provider balance or 30 yuan cap disallows the next pilot batch")
            output = OUT / (os.path.basename(name).removesuffix(".jsonl") + ".journal.jsonl")
            append_budget({"event": "batch_admission", "plan": name, "reserved_cny": str(reserve), "ledger": before})
            print(utc_now(), "admitted", name, batch["rows"], flush=True)
            command = [sys.executable, str(ROOT / "m1_run.py"), "--input", str(STAGE / name), "--output", str(output),
                       "--endpoint", GATEWAY, "--phase", "dev", "--attempts", "1", "--workers", "16", "--rps", "5", "--timeout", "100"]
            subprocess.run(command, cwd=ROOT, check=True, stdin=subprocess.DEVNULL)
            after = read_retry(lambda: read_spend(f"stage4_pilot:{name}:after"))
            append_budget({"event": "batch_terminal", "plan": name, "ledger": after, "journal_sha256": digest(output.read_bytes())})
            settled.add(name)
        print("Verified development pilot complete", manifest["planned"], flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        if isinstance(error, (OSError, subprocess.CalledProcessError)):
            raise SystemExit(f"Pilot stopped on {type(error).__name__}") from None
        raise SystemExit(str(error)) from None
