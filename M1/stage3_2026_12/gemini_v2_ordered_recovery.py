"""Continue untouched Gemini model lanes while reserving every unconfirmed POST."""

import argparse
from base64 import b64encode
from datetime import datetime, timedelta, timezone
import fcntl
import http.client
import json
from pathlib import Path
import ssl
import time
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import getproxies, proxy_bypass

from gemini_batch import BASE, BATCH_ID, LIMIT, MODELS, STAGE, UNITS_PER_DOLLAR, BatchError, OfficialAPI, encoded, preserve, sha256, stamp, strict_loads, submit
from gemini_continue import PollLater, operation_matches, resolve_jobs
from gemini_v2_batch import RUNS, checked_artifact, load_jobs, opening_keys, prepare_job, seal
from gemini_v2_resume import checked_run, latest_billing, plan_wave


RULES = "GEMINI_V2_ORDERED_RECOVERY.md"
POLICY = "GEMINI_V2_ORDERED_RECOVERY.json"
FLASH_DIR = RUNS / MODELS[0] / "m1c2-gemini-3.8-flash-00197-13-411b4b57c5d3"
ENDPOINT = urlsplit(BASE)


class PreSendConnectionFailure(BatchError):
    """DNS/TCP/TLS failed before the create request could be sent."""


class ConnectedPost:
    def __init__(self, api):
        self.api = api
        proxy = None if proxy_bypass(ENDPOINT.hostname) else getproxies().get("https")
        address = urlsplit(proxy if "://" in proxy else f"http://{proxy}") if proxy else None
        if address is not None and (address.scheme != "http" or not address.hostname):
            raise BatchError("The configured proxy cannot provide this verified HTTP CONNECT transport")
        host = address.hostname if address else ENDPOINT.hostname
        port = (address.port or 80) if address else 443
        self.conn = http.client.HTTPSConnection(host, port, timeout=20, context=ssl.create_default_context())
        if address is not None:
            headers = {}
            if address.username is not None:
                credentials = f"{unquote(address.username)}:{unquote(address.password or '')}".encode()
                headers["Proxy-Authorization"] = "Basic " + b64encode(credentials).decode("ascii")
            self.conn.set_tunnel(ENDPOINT.hostname, 443, headers=headers)

    def __enter__(self):
        try:
            self.conn.connect()
        except OSError as error:
            self.conn.close()
            raise PreSendConnectionFailure(type(error).__name__) from None
        return self

    def __exit__(self, *details):
        self.conn.close()

    def call(self, path, payload):
        if path not in {f"models/{model}:batchGenerateContent" for model in MODELS}:
            raise BatchError("Unexpected write endpoint in Gemini recovery")
        try:
            self.conn.request("POST", ENDPOINT.path + path, body=payload,
                              headers={"x-goog-api-key": self.api.key.decode("ascii"),
                                       "Content-Type": "application/json"})
            reply = self.conn.getresponse()
            code, raw = reply.status, reply.read()
        except (OSError, http.client.HTTPException) as error:
            raise PollLater(f"POST may have reached Gemini ({type(error).__name__}); reconciling read-only") from None
        if self.api.key in raw:
            raise BatchError("The provider response contains credential material")
        return code, raw


def identity(runtime):
    _, _, deployment_hash, _, budget_hash = runtime
    return {"schema": 1, "kind": "ordered_model_lane_recovery", "deployment_sha256": deployment_hash,
            "budget_sha256": budget_hash, "rules_sha256": sha256((STAGE / RULES).read_bytes()),
            "runner_sha256": sha256(Path(__file__).read_bytes()),
            "initial_unknown_intent_sha256": sha256((FLASH_DIR / "intent.json").read_bytes()),
            "initial_unknown_body_sha256": sha256((FLASH_DIR / "request.json").read_bytes())}


def activate(runtime, scan_filename):
    evidence = RUNS / "post_reconciliation" / scan_filename
    newest_scan = strict_loads(evidence.read_bytes())
    fields = identity(runtime)
    if (newest_scan.get("intent_sha256") != fields["initial_unknown_intent_sha256"]
            or newest_scan.get("request_sha256") != fields["initial_unknown_body_sha256"]):
        raise BatchError("The official operation scan does not attest the original submission")
    seal(STAGE / POLICY, {**fields, "activated_beijing": stamp(), "scan_file": str(evidence.relative_to(STAGE)),
                          "scan_sha256": sha256(evidence.read_bytes())})


def read_policy(runtime):
    policy, digest = checked_artifact(STAGE / POLICY)
    if any(policy.get(key) != value for key, value in identity(runtime).items()):
        raise BatchError("Ordered recovery does not match the sealed deployment or original intent")
    if sha256((STAGE / policy["scan_file"]).read_bytes()) != policy["scan_sha256"]:
        raise BatchError("The sealed original operation scan has changed")
    return digest


def matches_all(api, jobs):
    matches = {job.intent["display_name"]: [] for job in jobs}
    seen = set()
    query = {"pageSize": 100}
    while True:
        status, raw = api.call("batches?" + urlencode(query))
        if status != 200:
            raise PollLater(f"Official batch list returned HTTP {status}; retrying read-only")
        page = strict_loads(raw)
        for operation in page.get("operations", []):
            display = operation.get("metadata", {}).get("displayName")
            if display in matches:
                matches[display].append(operation)
        token = page.get("nextPageToken")
        if not token:
            return matches
        if token in seen:
            raise BatchError("Operation listing returned a page-token loop")
        seen.add(token)
        query["pageToken"] = token


def validate_operation(job, operation):
    meta = operation.get("metadata", {})
    when = datetime.fromisoformat(meta["createTime"].replace("Z", "+00:00"))
    start = datetime.fromisoformat(job.intent["created_beijing"])
    return (operation_matches(job, operation) and BATCH_ID.fullmatch(str(operation.get("name")))
            and int(meta.get("batchStats", {}).get("requestCount", -1)) == len(job.entries)
            and start - timedelta(minutes=2) <= when <= datetime.now(timezone.utc) + timedelta(minutes=2))


def reconcile(api, jobs):
    unknown = [job for job in jobs if job.operation is None]
    if not unknown:
        return
    matches = matches_all(api, unknown)
    for job in unknown:
        candidates = matches[job.intent["display_name"]]
        if not candidates:
            continue
        if len(candidates) != 1 or not validate_operation(job, candidates[0]):
            raise BatchError("Unconfirmed submission matched inconsistent provider metadata")
        candidate = candidates[0]["name"]
        status, raw = api.call(candidate)
        if status != 200:
            raise PollLater(f"Official matching operation returned HTTP {status}; retrying read-only")
        operation = strict_loads(raw)
        if operation.get("name") != candidate or not validate_operation(job, operation):
            raise BatchError("Official single-operation verification did not match the original attempt")
        preserve(job.directory / "ordered_reconcile.raw.json", raw)
        if (job.directory / "accepted.json").exists():
            prior = strict_loads((job.directory / "accepted.json").read_bytes())
            if prior.get("name") != candidate:
                raise BatchError("A different operation already occupies the original receipt")
        else:
            preserve(job.directory / "accepted.json", encoded({"name": candidate, "beijing": stamp(),
                          "recovered_from": "ordered_reconcile.raw.json", "raw_sha256": sha256(raw)}))
        job.operation = candidate


def pulse(api, runtime, recovery_hash):
    manifest, plans, deploy_hash, budget, budget_hash = runtime
    jobs = load_jobs(manifest, plans, deploy_hash)
    if api is not None:
        reconcile(api, jobs)
    unknown = [job for job in jobs if job.operation is None]
    confirmed = [job for job in jobs if job.operation is not None]
    history, waiting, known, reserved, priced, notes, stopped = resolve_jobs(confirmed, api)
    posted, snapshot = latest_billing(budget)
    hold = sum(job.intent["reserved_units"] for job in unknown)
    base = posted + budget["v1_known_upper_units"] + known + reserved + hold
    pending_models = {job.model for job in unknown}
    summary = {"complete_keys": len(history), "strict_valid": sum(rows[-1]["verdict"] is not None for rows in history.values()),
               "official_posted_usd": posted / UNITS_PER_DOLLAR, "v2_token_rate_estimate_usd": priced / UNITS_PER_DOLLAR,
               "unconfirmed_create_hold_usd": hold / UNITS_PER_DOLLAR, "active_or_unsettled_usd": reserved / UNITS_PER_DOLLAR,
               "shared_dispatch_bound_usd": base / UNITS_PER_DOLLAR, "pending": waiting,
               "unconfirmed_display_names": [job.intent["display_name"] for job in unknown],
               "usage_audit_notes": sorted(notes), "models_with_audit_stop": sorted(stopped)}
    if api is None:
        return summary, "status"
    if not opening_keys(plans).issubset(history) or stopped:
        raise BatchError("Original opening evidence, model identity, or tool audit did not verify")
    if waiting:
        return summary, "wait"
    available = {model: rows if model not in pending_models else {} for model, rows in plans.items()}
    remaining, wave = plan_wave(manifest, available, history, LIMIT - base)
    if not any(wave.values()):
        if not any(remaining.values()):
            return summary, "wait" if unknown else "complete"
        raise BatchError("Documented posted commitments and outstanding reservations leave insufficient room under $80")
    for model, rows in wave.items():
        if not rows:
            continue
        sequence = 1 + max(job.intent["round"] for job in jobs if job.model == model)
        directory, body, intent = prepare_job(model, rows, manifest, deploy_hash, opening=False, sequence=sequence)
        base += intent["reserved_units"]
        if base > LIMIT:
            raise BatchError("Proposed batch reservation would exceed the authorized cap")
        intent.update(budget_policy_sha256=budget_hash, billing_snapshot_sha256=snapshot,
                      recovery_policy_sha256=recovery_hash, upper_units_after_reservation=base)
        with ConnectedPost(api) as conn:
            # submit persists the original intent only after connecting, and before the first write.
            submit(conn, directory, body, intent)
    summary["dispatch_bound_after_wave_usd"] = base / UNITS_PER_DOLLAR
    return summary, "submitted"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("activate", "status", "run"))
    parser.add_argument("--scan", help="Filename of the original official operation-list scan")
    args = parser.parse_args()
    runtime = checked_run()
    if args.mode == "activate":
        if args.scan is None:
            parser.error("--scan is required for activation")
        activate(runtime, args.scan)
        return
    policy_hash = read_policy(runtime)
    if args.mode == "status":
        print(json.dumps(pulse(None, runtime, policy_hash)[0], ensure_ascii=False, indent=2))
        return
    with (RUNS / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        api = OfficialAPI()
        previous = None
        while True:
            try:
                summary, action = pulse(api, runtime, policy_hash)
            except PreSendConnectionFailure as error:
                summary, action = {"before_send_connection_retry": str(error)}, "wait"
            except PollLater as error:
                summary, action = {"read_only_reconciliation": str(error)}, "wait"
            except BatchError as error:
                if not str(error).startswith("Official Gemini request transport failure"):
                    raise
                summary, action = {"read_only_reconciliation": str(error)}, "wait"
            if (summary, action) != previous:
                print(json.dumps({"beijing": stamp(), "action": action, **summary}, ensure_ascii=False), flush=True)
                previous = (summary, action)
            if action == "complete":
                preserve(RUNS / "budget_resume_final.json", encoded(summary))
                return
            time.sleep(45)


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
