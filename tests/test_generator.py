import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from survey_weighting.generator import (
    AGE_GROUPS,
    CASES,
    POPULATION_N,
    REGIONS,
    generate_population,
    population_margins,
    population_truth,
    response_probability,
    simulate_response,
    support_probability,
)


def test_population_size_and_determinism():
    pop = generate_population()
    assert len(pop) == POPULATION_N
    assert pop == generate_population()


def test_population_fields_and_values():
    for person in generate_population()[:500]:
        assert person["age_group"] in AGE_GROUPS
        assert person["region"] in REGIONS
        assert person["support"] in (0, 1)


def test_truth_is_exact_population_share():
    pop = generate_population()
    assert population_truth(pop) == round(sum(p["support"] for p in pop) / len(pop), 6)


def test_margins_sum_to_one():
    margins = population_margins(generate_population())
    for dim in ("age_group", "region"):
        assert abs(sum(margins[dim].values()) - 1.0) < 1e-5


def test_support_probability_bounds_and_ordering():
    for age in AGE_GROUPS:
        for region in REGIONS:
            assert 0.0 < support_probability(age, region) < 1.0
    assert support_probability("55+", "urban") > support_probability("18-34", "rural")


def test_observed_response_depends_only_on_segments():
    base = {"age_group": "18-34", "region": "urban", "support": 0}
    flipped = dict(base, support=1)
    assert response_probability(base, "observed") == response_probability(flipped, "observed")


def test_mnar_response_depends_on_answer():
    base = {"age_group": "18-34", "region": "urban", "support": 0}
    flipped = dict(base, support=1)
    assert response_probability(flipped, "mnar") > response_probability(base, "mnar")


def test_simulate_response_deterministic_and_subset():
    pop = generate_population()
    for case in CASES:
        resp = simulate_response(pop, case)
        assert resp == simulate_response(pop, case)
        assert 0 < len(resp) < len(pop)
        ids = {p["id"] for p in pop}
        assert all(r["id"] in ids for r in resp)


def test_unknown_case_rejected():
    pop = generate_population()[:10]
    try:
        simulate_response(pop, "nope")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
