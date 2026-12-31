"""One sensitivity analysis, deliberately: a single delta-shift.

Question: how different would NON-respondents have to be from
respondents for the headline conclusion to flip?

Model (one parameter, delta):
    adjusted(delta) = raked_estimate + (1 - response_rate) * delta
where delta is (non-respondent support rate - respondent support rate),
clipped so the adjusted estimate stays in [0, 1].

The headline conclusion is "a majority supports" (estimate > 0.5).
The flip point is the delta at which adjusted(delta) = 0.5, solved
exactly: delta* = (0.5 - raked_estimate) / (1 - response_rate).
A small |delta*| means the conclusion is fragile: non-respondents
barely have to differ for it to reverse.
"""
from __future__ import annotations

MAJORITY_THRESHOLD = 0.5
DEFAULT_DELTAS = tuple(round(-0.50 + 0.05 * i, 2) for i in range(21))


def adjusted_estimate(raked_estimate, response_rate, delta):
    raw = raked_estimate + (1.0 - response_rate) * delta
    return round(max(0.0, min(1.0, raw)), 6)


def flip_point(raked_estimate, response_rate):
    """Exact delta at which the majority conclusion flips, or None if
    no delta in [-1, 1] flips it."""
    if response_rate >= 1.0:
        return None
    delta_star = (MAJORITY_THRESHOLD - raked_estimate) / (1.0 - response_rate)
    if -1.0 <= delta_star <= 1.0:
        return round(delta_star, 6)
    return None


def sensitivity_report(case_report):
    """Delta sweep + flip point for one case, using its raked estimate."""
    raked = case_report["estimators"]["raked"]["estimate"]
    rate = case_report["response_rate"]
    sweep = [
        {
            "delta": delta,
            "adjusted_estimate": adjusted_estimate(raked, rate, delta),
            "majority_supports": adjusted_estimate(raked, rate, delta) > MAJORITY_THRESHOLD,
        }
        for delta in DEFAULT_DELTAS
    ]
    return {
        "case": case_report["case"],
        "base_estimator": "raked",
        "base_estimate": raked,
        "response_rate": rate,
        "threshold": MAJORITY_THRESHOLD,
        "conclusion_at_delta_0": "majority supports"
        if raked > MAJORITY_THRESHOLD
        else "majority does not support",
        "flip_delta": flip_point(raked, rate),
        "sweep": sweep,
    }
