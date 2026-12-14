"""Validate native ChatGPT Pro account and rate-limit RPC results offline."""


WEEK_MINUTES = 7 * 24 * 60
WEEK_STOP_PERCENT = 90


class QuotaStop(ValueError):
    """The current native account cannot be verified."""

    def __init__(self, reason, snapshot=None):
        super().__init__(reason)
        self.reason = reason
        self.snapshot = snapshot


class WeeklyCutoff(QuotaStop):
    """The account reached the user's weekly stop point."""


class QuotaMeterUnavailable(QuotaStop):
    """The weekly meter needs another read before sending a turn."""


def require_pro_account(account_result):
    account = account_result.get("account") if isinstance(account_result, dict) else None
    if (not isinstance(account, dict) or account.get("type") != "chatgpt"
            or account.get("planType") != "pro"):
        raise QuotaStop("App Server did not confirm a signed-in personal ChatGPT Pro account")


def _codex_limit(limits_result):
    by_id = limits_result.get("rateLimitsByLimitId")
    if by_id is not None and not isinstance(by_id, dict):
        raise QuotaMeterUnavailable("App Server returned an invalid map of quota buckets")
    limit = by_id.get("codex") if by_id and "codex" in by_id else limits_result.get("rateLimits")
    if (not isinstance(limit, dict) or limit.get("limitId") not in (None, "codex")
            or limit.get("planType") != "pro"):
        raise QuotaMeterUnavailable("App Server did not identify the Codex Pro quota bucket")
    return limit


def require_dispatch_quota(account_result, limits_result, *, now=None):
    """Check the current Pro weekly meter without applying other billing thresholds."""
    require_pro_account(account_result)
    if not isinstance(limits_result, dict):
        raise QuotaMeterUnavailable("App Server did not return a Codex quota response")
    routing = account_result.get("workspaceRouting")
    if isinstance(routing, dict) and routing.get("chatgptAccountId") and limits_result.get("accountId"):
        if routing["chatgptAccountId"] != limits_result["accountId"]:
            raise QuotaStop("Account and quota responses refer to different ChatGPT accounts")

    limit = _codex_limit(limits_result)
    weekly = [window for key in ("primary", "secondary") if isinstance(window := limit.get(key), dict)
              and window.get("windowDurationMins") == WEEK_MINUTES]
    if len(weekly) != 1:
        raise QuotaMeterUnavailable("App Server did not confirm one weekly Codex quota window")
    used, reset = weekly[0].get("usedPercent"), weekly[0].get("resetsAt")
    if type(used) not in (int, float) or not 0 <= used <= 100 or type(reset) is not int or reset <= 0:
        raise QuotaMeterUnavailable("App Server returned invalid weekly Codex meter fields")
    snapshot = {"ordinary": limits_result.get("ordinaryUsageAllowed") is True, "plan": "pro",
                "used": used, "mins": WEEK_MINUTES, "reset": reset}
    if now is not None and reset <= now:
        raise QuotaMeterUnavailable("The returned weekly Codex window has already reset; read again", snapshot)
    if used >= WEEK_STOP_PERCENT:
        raise WeeklyCutoff(f"Weekly Codex usage reached the {WEEK_STOP_PERCENT}% stop point ({used}%)", snapshot)
    return snapshot
