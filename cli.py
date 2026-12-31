"""CLI: generate / report / sensitivity / check / demo.

SYNTHETIC DATA ONLY -- every person handled here is fabricated sample
data from the seeded generator.

Exit codes:
  check : 0 = weighting recovers the truth within tolerance for the
            named case, 1 = it does not (bias remains; do not claim
            the weighted number), 2 = usage / IO / data error
  others: 0 = success, 2 = usage / IO error
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from survey_weighting.estimators import build_report  # noqa: E402
from survey_weighting.generator import CASES, generate_population, population_truth  # noqa: E402
from survey_weighting.sensitivity import sensitivity_report  # noqa: E402

EXIT_OK, EXIT_FAIL, EXIT_ERROR = 0, 1, 2

# A weighted estimate within this many points of the known truth
# counts as having recovered it.
RECOVERY_TOLERANCE = 0.02


def canonical(payload):
    return json.dumps(payload, indent=2, sort_keys=True)


def _dump(obj):
    print(canonical(obj))


def cmd_generate(args):
    population = generate_population()
    _dump(
        {
            "population_n": len(population),
            "truth_support_share": population_truth(population),
            "synthetic_data_only": True,
        }
    )
    return EXIT_OK


def cmd_report(args):
    _dump(build_report(generate_population()))
    return EXIT_OK


def cmd_sensitivity(args):
    report = build_report(generate_population(), cases=(args.case,))
    _dump(sensitivity_report(report["cases"][args.case]))
    return EXIT_OK


def cmd_check(args):
    report = build_report(generate_population(), cases=(args.case,))
    case = report["cases"][args.case]
    raked_error = case["estimators"]["raked"]["abs_error"]
    print(
        f"case={args.case} raked estimate={case['estimators']['raked']['estimate']} "
        f"truth={case['truth']} abs_error={raked_error} tolerance={RECOVERY_TOLERANCE}"
    )
    return EXIT_OK if raked_error <= RECOVERY_TOLERANCE else EXIT_FAIL


def cmd_demo(args):
    import demo

    return demo.run()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cli.py", description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("generate", help="population summary")
    sub.add_parser("report", help="both cases, all three estimators vs truth")
    sens = sub.add_parser("sensitivity", help="single delta-shift sweep for one case")
    sens.add_argument("--case", choices=CASES, default="observed")
    check = sub.add_parser("check", help="exit 0 if raked recovers truth, 1 if not")
    check.add_argument("--case", choices=CASES, default="observed")
    sub.add_parser("demo", help="run demo.py end to end")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_ERROR
    try:
        return {
            "generate": cmd_generate,
            "report": cmd_report,
            "sensitivity": cmd_sensitivity,
            "check": cmd_check,
            "demo": cmd_demo,
        }[args.command](args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
