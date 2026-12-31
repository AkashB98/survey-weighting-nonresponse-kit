import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from survey_weighting.estimators import (
    build_case_report,
    build_report,
    design_effect,
    effective_sample_size,
    post_stratified_weights,
    raked_weights,
    weighted_mean,
)
from survey_weighting.generator import generate_population, population_margins, simulate_response

TOLERANCE = 0.02


def _margins():
    return population_margins(generate_population())


def test_weighted_mean_hand_computed():
    assert weighted_mean([1, 0, 1], [1.0, 1.0, 2.0]) == 0.75
    assert weighted_mean([0, 0], [3.0, 1.0]) == 0.0


def test_ess_unweighted_equals_n():
    weights = [1.0] * 100
    assert effective_sample_size(weights) == 100.0
    assert design_effect(weights) == 1.0


def test_ess_falls_as_weights_vary():
    assert effective_sample_size([1.0, 1.0, 1.0, 3.0]) < 4.0
    assert design_effect([1.0, 1.0, 1.0, 3.0]) > 1.0


def test_post_stratified_weights_match_age_margin():
    pop = generate_population()
    resp = simulate_response(pop, "observed")
    weights = post_stratified_weights(resp, population_margins(pop))
    assert abs(sum(weights) - len(resp)) < 1e-6
    for age, share in population_margins(pop)["age_group"].items():
        weighted_share = sum(w for w, r in zip(weights, resp) if r["age_group"] == age) / sum(weights)
        assert abs(weighted_share - share) < 1e-6


def test_raked_weights_match_both_margins():
    pop = generate_population()
    resp = simulate_response(pop, "observed")
    margins = population_margins(pop)
    weights = raked_weights(resp, margins)
    assert abs(sum(weights) - len(resp)) < 1e-6
    for dim in ("age_group", "region"):
        for key, share in margins[dim].items():
            weighted_share = sum(w for w, r in zip(weights, resp) if r[dim] == key) / sum(weights)
            assert abs(weighted_share - share) < 1e-6


def test_weighting_fixes_observed_case():
    report = build_report(generate_population(), cases=("observed",))
    case = report["cases"]["observed"]
    assert case["estimators"]["unweighted"]["abs_error"] > TOLERANCE
    assert case["estimators"]["post_stratified"]["abs_error"] <= TOLERANCE
    assert case["estimators"]["raked"]["abs_error"] <= TOLERANCE


def test_weighting_fails_mnar_case():
    report = build_report(generate_population(), cases=("mnar",))
    case = report["cases"]["mnar"]
    for name in ("post_stratified", "raked"):
        assert case["estimators"][name]["abs_error"] > TOLERANCE


def test_report_shape_and_ess_ordering():
    pop = generate_population()
    case = build_case_report(pop, simulate_response(pop, "observed"), "observed")
    assert case["truth"] == build_report(pop)["truth"]
    # Weighting costs variance: weighted ESS below raw n, deff above 1.
    raked = case["estimators"]["raked"]
    assert raked["effective_sample_size"] < case["respondent_n"]
    assert raked["design_effect"] > 1.0
    assert case["estimators"]["unweighted"]["design_effect"] == 1.0
