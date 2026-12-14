"""Recover a closed pilot batch after a read-only billing transport failure."""

import fcntl
from http.client import IncompleteRead
import sys
import time

import pilot_dispatch as pilot
from pilot_dispatch_amended import verify_amendment, verify_market
from m1_score import replay
from select_items import ROOT, STAGE, digest


def verify_recovery_seal():
    for entry in (STAGE / "PILOT_READ_RECOVERY.sha256").read_text().splitlines():
        expected, name = entry.split("  ", 1)
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError(f"Sealed pilot billing recovery differs: {name}")


def retry_read(reader):
    for retry in range(5):
        try:
            return reader()
        except (OSError, IncompleteRead):
            if retry == 4:
                raise
            time.sleep(min(2 ** retry, 8))


def reconcile_completed_batch():
    manifest = pilot.verify_plan()
    with (pilot.OUT / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        events = pilot.prior_events()
        admitted = {row["plan"]: row for row in events if row["event"] == "batch_admission"}
        terminal = {row["plan"] for row in events if row["event"] == "batch_terminal"}
        unclosed = admitted.keys() - terminal
        if not unclosed:
            return
        if len(unclosed) != 1:
            raise ValueError("More than one admitted pilot batch lacks a terminal billing read")
        plan = next(iter(unclosed))
        batch = next(row for row in manifest["batches"] if row["path"] == plan)
        input_file = STAGE / plan
        raw = pilot.OUT / (input_file.stem + ".journal.jsonl")
        rows = list(replay(input_file, raw))
        if len(rows) != batch["rows"]:
            raise ValueError("Pilot batch raw journal is incomplete. No POST is retried.")
        before = admitted[plan]["ledger"]
        after = retry_read(lambda: pilot.read_spend(f"stage4_pilot:{plan}:recovered_after"))
        if after["quota_per_cny"] != before["quota_per_cny"] or after["used_quota"] < before["used_quota"]:
            raise ValueError("Recovered pilot settlement is inconsistent with admission")
        pilot.append_budget({"event": "batch_terminal", "plan": plan, "ledger": after,
                             "journal_sha256": digest(raw.read_bytes()), "recovered_read": True})
        print(pilot.utc_now(), "recovered billing for complete batch", plan, len(rows), flush=True)


if __name__ == "__main__":
    try:
        verify_recovery_seal()
        verify_amendment()
        if not pilot.os.environ.get(pilot.SECRET_ENV):
            raise ValueError(f"Set {pilot.SECRET_ENV} in the process environment")
        reconcile_completed_batch()
        pilot.verify_market = verify_market
        pilot.read_retry = retry_read
        pilot.main()
    except (OSError, IncompleteRead, pilot.subprocess.CalledProcessError) as error:
        sys.exit(f"Pilot stopped on {type(error).__name__}")
    except (ValueError, KeyError) as error:
        sys.exit(str(error))
