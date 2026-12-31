"""The three estimators — and only these three.

  unweighted       plain mean of the respondents
  post_stratified  weights matching the population on age_group alone
  raked            iterative proportional fitting (raking) matching the
                   population on age_group AND region margins jointly

Every estimator reports its estimate, its error against the known
population truth, the Kish effective sample size, and the design
effect (n / ESS). Weighting trades bias for variance: ESS and the
design effect are how that trade is priced, so they are never omitted.
"""
from __future__ import annotations

ESTIMATORS = ("unweighted", "post_stratified", "raked")
RAKE_TOLERANCE = 1e-10
RAKE_MAX_ITERATIONS = 200


def weighted_mean(values, weights):
    if not values or len(values) != len(weights):
        raise ValueError("values and weights must be non-empty and equal length")
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("weights must sum to a positive value")
    return sum(v * w for v, w in zip(values, weights)) / total_weight


def effective_sample_size(weights):
    """Kish effective sample size: (sum w)^2 / sum(w^2)."""
    if not weights:
        raise ValueError("weights must be non-empty")
    total = sum(weights)
    return (total * total) / sum(w * w for w in weights)


def design_effect(weights):
    """Design effect = n / ESS (1.0 for unweighted, >= 1.0 in practice
    once weights vary)."""
    if not weights:
        raise ValueError("weights must be non-empty")
    return len(weights) / effective_sample_size(weights)


def unweighted_weights(respondents):
    return [1.0] * len(respondents)


def post_stratified_weights(respondents, population_margins):
    """Weight each respondent by pop_share(age) / resp_share(age),
    normalised so the weights sum to n (mean weight 1)."""
    if not respondents:
        raise ValueError("respondents must be non-empty")
    n = len(respondents)
    counts = {}
    for r in respondents:
        counts[r["age_group"]] = counts.get(r["age_group"], 0) + 1
    weights = []
    for r in respondents:
        age = r["age_group"]
        weights.append(population_margins["age_group"][age] / (counts[age] / n))
    return weights


def raked_weights(respondents, population_margins, max_iterations=RAKE_MAX_ITERATIONS):
    """Iterative proportional fitting over age_group and region.

    Starts from weight 1 for everyone and alternately rescales the
    weights so the weighted respondent shares match the population
    margin on each dimension, until both margins match within
    RAKE_TOLERANCE (or max_iterations is reached). Weights are
    normalised so they sum to n.
    """
    if not respondents:
        raise ValueError("respondents must be non-empty")
    n = len(respondents)
    targets = {
        dim: {k: share * n for k, share in population_margins[dim].items()}
        for dim in ("age_group", "region")
    }
    weights = [1.0] * n
    for _ in range(max_iterations):
        max_deviation = 0.0
        for dim in ("age_group", "region"):
            sums = {}
            for w, r in zip(weights, respondents):
                sums[r[dim]] = sums.get(r[dim], 0.0) + w
            for key, target in targets[dim].items():
                if sums.get(key, 0.0) <= 0:
                    raise ValueError(f"no respondents in {dim}={key!r}; cannot rake")
                max_deviation = max(max_deviation, abs(sums[key] - target) / n)
            weights = [
                w * targets[dim][r[dim]] / sums[r[dim]] for w, r in zip(weights, respondents)
            ]
        if max_deviation < RAKE_TOLERANCE:
            break
    return weights


def weights_for(estimator, respondents, population_margins):
    if estimator == "unweighted":
        return unweighted_weights(respondents)
    if estimator == "post_stratified":
        return post_stratified_weights(respondents, population_margins)
    if estimator == "raked":
        return raked_weights(respondents, population_margins)
    raise ValueError(f"unknown estimator: {estimator!r} (expected one of {ESTIMATORS})")


def estimate_support(respondents, weights):
    return weighted_mean([r["support"] for r in respondents], weights)


def build_case_report(population, respondents, case):
    """Score all three estimators against the known truth for one case."""
    from .generator import population_margins, population_truth

    truth = population_truth(population)
    margins = population_margins(population)
    estimators = {}
    for name in ESTIMATORS:
        weights = weights_for(name, respondents, margins)
        estimate = round(estimate_support(respondents, weights), 6)
        ess = effective_sample_size(weights)
        estimators[name] = {
            "estimate": estimate,
            "error_vs_truth": round(estimate - truth, 6),
            "abs_error": round(abs(estimate - truth), 6),
            "effective_sample_size": round(ess, 1),
            "design_effect": round(len(respondents) / ess, 4),
        }
    return {
        "case": case,
        "truth": truth,
        "population_n": len(population),
        "respondent_n": len(respondents),
        "response_rate": round(len(respondents) / len(population), 6),
        "estimators": estimators,
    }


def build_report(population, cases=("observed", "mnar")):
    """Full report: one case report per response case."""
    from .generator import population_margins, population_truth, simulate_response

    return {
        "kit": "survey-weighting-nonresponse-kit",
        "synthetic_data_only": True,
        "truth": population_truth(population),
        "population_n": len(population),
        "population_margins": population_margins(population),
        "cases": {
            case: build_case_report(population, simulate_response(population, case), case)
            for case in cases
        },
    }
