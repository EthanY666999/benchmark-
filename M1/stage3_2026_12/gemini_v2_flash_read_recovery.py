"""Use the sealed resilient official GET transport in both Flash sidecars."""

import argparse
from pathlib import Path
import sys

from gemini_batch import STAGE, BatchError, sha256, stamp
from gemini_v2_batch import checked_artifact, seal
import gemini_v2_flash_forward as forward
import gemini_v2_flash_replacement as replacement
from gemini_v2_ordered_read_recovery import PAGE_SIZE, OfficialReads
from gemini_v2_resume import checked_run


POLICY = STAGE / "GEMINI_V2_FLASH_READ_RECOVERY.json"


def bindings():
    runtime = checked_run()
    _, replacement_sha = replacement.read_policy_seal(runtime)
    next_policy, next_sha = checked_artifact(forward.POLICY)
    transport, transport_sha = checked_artifact(STAGE / "GEMINI_V2_ORDERED_READ_RECOVERY.json")
    if (any(next_policy.get(key) != value for key, value in forward.policy_fields(replacement_sha).items())
            or transport["runner_sha256"] != sha256((STAGE / "gemini_v2_ordered_read_recovery.py").read_bytes())
            or transport["list_page_size"] != PAGE_SIZE):
        raise BatchError("Flash cannot use an unauthenticated schedule or read transport")
    return {"schema": 1, "kind": "flash_read_only_transport_recovery", "list_page_size": PAGE_SIZE,
            "replacement_sha256": replacement_sha, "forward_sha256": next_sha,
            "shared_read_transport_sha256": transport_sha, "wrapper_sha256": sha256(Path(__file__).read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("activate", "replacement", "forward"))
    args = parser.parse_args()
    fields = bindings()
    if args.mode == "activate":
        seal(POLICY, {**fields, "activated_beijing": stamp()})
        return
    policy, _ = checked_artifact(POLICY)
    if any(policy.get(key) != value for key, value in fields.items()):
        raise BatchError("Flash read recovery does not match the sealed wrapper")
    module = replacement if args.mode == "replacement" else forward
    module.OfficialAPI = OfficialReads
    sys.argv[1:] = ["run"]
    module.main()


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
