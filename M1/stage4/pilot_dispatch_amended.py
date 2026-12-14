"""Run the original sealed pilot with an order-insensitive tariff-group comparison."""

import json
import sys
from urllib.request import Request, build_opener

import pilot_dispatch as pilot
from select_items import ROOT, STAGE, digest


def verify_amendment():
    for entry in (STAGE / "PILOT_MARKET_AMENDMENT.sha256").read_text().splitlines():
        expected, name = entry.split("  ", 1)
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError(f"Sealed pilot tariff amendment differs: {name}")


def verify_market():
    baseline = json.loads((ROOT / "data/raw/zhixingyun/public_market_models.json").read_bytes())["data"]
    request = Request(pilot.MARKET, data=b"session=", headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"})
    with build_opener(pilot.NoRedirect()).open(request, timeout=20) as reply:
        public = json.load(reply)["data"]
    previous = {row["model_name"]: row for row in baseline["models"]}
    current = {row["model_name"]: row for row in public["models"]}
    fields = tuple(k for k in pilot.TARIFF_FIELDS if k != "enable_groups")
    for model in pilot.PILOT_MODELS:
        before = previous[model]
        after = current.get(model, {})
        if (any(after.get(k) != before.get(k) for k in fields)
                or sorted(after.get("enable_groups", [])) != sorted(before["enable_groups"])):
            raise ValueError(f"The public tariff changed for {model}")
    if public.get("group_ratio") != baseline.get("group_ratio"):
        raise ValueError("The public account-group rate changed")
    return public.get("pricing_version")


if __name__ == "__main__":
    try:
        verify_amendment()
        pilot.verify_market = verify_market
        pilot.main()
    except (OSError, pilot.subprocess.CalledProcessError) as error:
        sys.exit(f"Pilot stopped on {type(error).__name__}")
    except (ValueError, KeyError) as error:
        sys.exit(str(error))
