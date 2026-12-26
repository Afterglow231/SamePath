"""The checks. Every check returns one report:

    {"check": name, "ok": bool, "covered": int, "findings": [{"severity": "error" | "warn", "rule", "where", "what", "plan_op"}], ...}

`ok` is False if there is one error. A check that cannot decide, or that found nothing to look at, reports an error.
Import the module you need: graph and runtime need torch (runtime only to record), the others numpy or nothing."""
