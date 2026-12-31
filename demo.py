"""End-to-end demo: population -> both response cases -> three
estimators vs known truth -> ESS / design effect -> delta sensitivity.

SYNTHETIC DATA ONLY. Runs fully offline. Every stage asserts:
weighting FIXES the observed-segment case and FAILS the MNAR case,
and both facts are printed, not hidden.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from survey_weighting.estimators import build_report  # noqa: E402
from survey_weighting.generator import generate_population  # noqa: E402
from survey_weighting.sensitivity import sensitivity_report  # noqa: E402

TOLERANCE = 0.02


def run():
    print("== survey-weighting-nonresponse-kit demo ==")
    print("\n== 1. synthetic population (seed=42) ==")
    population = generate_population()
    again = generate_population()
    assert population == again, "generator must be deterministic"
    report = build_report(population)
    print(f"   {len(population)} people, known truth (share supporting) = {report['truth']}")

    for case_name in ("observed", "mnar"):
        case = report["cases"][case_name]
        print(
            f"\n== case: {case_name} (respondents={case['respondent_n']}, "
            f"response_rate={case['response_rate']}) =="
        )
        for name, est in case["estimators"].items():
            print(
                f"   {name:16s} estimate={est['estimate']:.4f} "
                f"error={est['error_vs_truth']:+.4f} "
                f"ESS={est['effective_sample_size']} deff={est['design_effect']}"
            )

    observed = report["cases"]["observed"]
    mnar = report["cases"]["mnar"]
    print("\n== 2. the two honest conclusions ==")
    assert observed["estimators"]["unweighted"]["abs_error"] > TOLERANCE
    assert observed["estimators"]["raked"]["abs_error"] <= TOLERANCE
    assert observed["estimators"]["post_stratified"]["abs_error"] <= TOLERANCE
    print("   observed case: unweighted is biased, post-stratified and raked recover truth")
    assert mnar["estimators"]["raked"]["abs_error"] > TOLERANCE
    assert mnar["estimators"]["post_stratified"]["abs_error"] > TOLERANCE
    print("   mnar case: weighting does NOT recover truth -- disclosed, not hidden")

    print("\n== 3. delta-shift sensitivity (observed case, raked) ==")
    sens = sensitivity_report(observed)
    print(f"   base estimate={sens['base_estimate']}, conclusion: {sens['conclusion_at_delta_0']}")
    print(f"   flip point: delta = {sens['flip_delta']} "
          "(non-respondents this much less supportive flip the conclusion)")
    assert sens["flip_delta"] is not None and sens["flip_delta"] < 0

    print("\nDemo OK: bias planted, weighting fixes MAR, fails MNAR, flip point reported.")
    return 0


if __name__ == "__main__":
    sys.exit(run())
