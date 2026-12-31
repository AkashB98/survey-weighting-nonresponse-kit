"""Golden evals for survey-weighting-nonresponse-kit.

Deterministic: eval_report.json is byte-identical across runs
(no timestamps, no temp paths). Run: python3 evals/run_evals.py
"""
from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cli import EXIT_ERROR, EXIT_FAIL, EXIT_OK, main as cli_main  # noqa: E402
from survey_weighting.estimators import build_report, raked_weights  # noqa: E402
from survey_weighting.generator import generate_population, population_margins  # noqa: E402
from survey_weighting.sensitivity import adjusted_estimate, sensitivity_report  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = []
TOL = 0.02


def check(name, passed, detail=""):
    RESULTS.append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return passed


def _run_cli(argv):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return cli_main(argv)


def main():
    print("== golden evals: survey-weighting-nonresponse-kit ==")
    population = generate_population()
    report = build_report(population)
    obs = report["cases"]["observed"]
    mnar = report["cases"]["mnar"]

    check("G1 population truth pinned (0.5128 on N=20000, seed 42)",
          report["truth"] == 0.5128 and report["population_n"] == 20000,
          f"truth={report['truth']}")

    u = obs["estimators"]["unweighted"]
    check("G2 observed case: unweighted is biased by the planted amount (+0.043642)",
          u["estimate"] == 0.556442 and u["error_vs_truth"] == 0.043642 and u["abs_error"] > TOL,
          f"unweighted={u['estimate']} error={u['error_vs_truth']}")

    p = obs["estimators"]["post_stratified"]
    check("G3 observed case: post-stratified recovers truth (0.508884, error -0.003916)",
          p["estimate"] == 0.508884 and p["error_vs_truth"] == -0.003916 and p["abs_error"] <= TOL,
          f"post_stratified={p['estimate']}")

    r = obs["estimators"]["raked"]
    check("G4 observed case: raked recovers truth (0.516315, error +0.003515)",
          r["estimate"] == 0.516315 and r["error_vs_truth"] == 0.003515 and r["abs_error"] <= TOL,
          f"raked={r['estimate']}")

    check("G5 ESS / design effect pinned for observed raked (ESS 5968.5, deff 1.3017)",
          r["effective_sample_size"] == 5968.5 and r["design_effect"] == 1.3017
          and p["effective_sample_size"] == 6107.4 and p["design_effect"] == 1.2721
          and u["effective_sample_size"] == 7769.0 and u["design_effect"] == 1.0,
          f"raked ESS={r['effective_sample_size']} deff={r['design_effect']}")

    from survey_weighting.generator import simulate_response

    margins = population_margins(population)
    weights = raked_weights(simulate_response(population, "observed"), margins)
    resp = simulate_response(population, "observed")
    margins_ok = True
    for dim in ("age_group", "region"):
        for key, share in margins[dim].items():
            ws = sum(w for w, x in zip(weights, resp) if x[dim] == key) / sum(weights)
            margins_ok = margins_ok and abs(ws - share) < 1e-6
    check("G6 raked weights match both population margins to <1e-6", margins_ok,
          "age_group and region weighted shares equal population shares")

    mr = mnar["estimators"]["raked"]
    mp = mnar["estimators"]["post_stratified"]
    check("G7 MNAR case: weighting FAILS, disclosed (raked 0.658655, error +0.145855)",
          mr["estimate"] == 0.658655 and mr["error_vs_truth"] == 0.145855 and mr["abs_error"] > TOL
          and mp["abs_error"] > TOL and mnar["estimators"]["unweighted"]["estimate"] == 0.665707,
          f"mnar raked={mr['estimate']} error={mr['error_vs_truth']}")

    sens = sensitivity_report(obs)
    check("G8 delta-shift flip point pinned (-0.026678 for observed raked)",
          sens["flip_delta"] == -0.026678 and sens["base_estimate"] == 0.516315
          and abs(adjusted_estimate(0.516315, obs["response_rate"], -0.026678) - 0.5) < 1e-5,
          f"flip_delta={sens['flip_delta']} response_rate={obs['response_rate']}")

    sens_mnar = sensitivity_report(mnar)
    check("G9 MNAR sensitivity is not a rescue: flip delta -0.319611 is implausibly large vs MAR case",
          sens_mnar["flip_delta"] == -0.319611 and abs(sens_mnar["flip_delta"]) > 10 * abs(sens["flip_delta"]),
          f"mnar flip_delta={sens_mnar['flip_delta']}")

    codes = (_run_cli(["check", "--case", "observed"]), _run_cli(["check", "--case", "mnar"]), _run_cli([]))
    report2 = build_report(generate_population())
    check("G10 CLI check exit codes 0/1/2 + full report deterministic",
          codes == (EXIT_OK, EXIT_FAIL, EXIT_ERROR)
          and json.dumps(report, sort_keys=True) == json.dumps(report2, sort_keys=True),
          f"codes={codes}")

    passed = sum(1 for x in RESULTS if x["passed"])
    out_report = {"kit": "survey-weighting-nonresponse-kit", "passed": passed,
                  "total": len(RESULTS), "results": RESULTS}
    out = os.path.join(HERE, "eval_report.json")
    with open(out, "w") as f:
        json.dump(out_report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"evals: {passed}/{len(RESULTS)} passed -> {out}")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
