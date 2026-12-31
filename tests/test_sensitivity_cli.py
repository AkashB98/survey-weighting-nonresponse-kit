import io
import os
import sys
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cli import EXIT_ERROR, EXIT_FAIL, EXIT_OK, main as cli_main
from survey_weighting.estimators import build_report
from survey_weighting.generator import generate_population
from survey_weighting.sensitivity import adjusted_estimate, flip_point, sensitivity_report


def _run(argv):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return cli_main(argv)


def test_adjusted_estimate_at_zero_delta_is_base():
    assert adjusted_estimate(0.52, 0.4, 0.0) == 0.52


def test_adjusted_estimate_clips_to_unit_interval():
    assert adjusted_estimate(0.9, 0.5, 0.9) == 1.0
    assert adjusted_estimate(0.1, 0.5, -0.9) == 0.0


def test_flip_point_hand_computed():
    # (0.5 - 0.6) / (1 - 0.5) = -0.2
    assert flip_point(0.6, 0.5) == -0.2
    assert flip_point(0.5, 1.0) is None


def test_sensitivity_report_flip_is_consistent_with_sweep():
    report = build_report(generate_population(), cases=("observed",))
    sens = sensitivity_report(report["cases"]["observed"])
    assert sens["flip_delta"] is not None and sens["flip_delta"] < 0
    # At the flip delta the adjusted estimate is (numerically) the threshold.
    assert abs(adjusted_estimate(sens["base_estimate"], sens["response_rate"], sens["flip_delta"]) - 0.5) < 1e-5
    signs = [row["majority_supports"] for row in sens["sweep"]]
    assert signs[0] is False and signs[-1] is True  # sweep crosses the flip


def test_cli_check_exit_codes():
    assert _run(["check", "--case", "observed"]) == EXIT_OK
    assert _run(["check", "--case", "mnar"]) == EXIT_FAIL
    assert _run([]) == EXIT_ERROR


def test_cli_generate_and_report_run():
    assert _run(["generate"]) == EXIT_OK
    assert _run(["report"]) == EXIT_OK
    assert _run(["sensitivity", "--case", "observed"]) == EXIT_OK
