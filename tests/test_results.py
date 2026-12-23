import pandas as pd
import pytest

from src.scenario import expected_conversions

METHODS = ["first_pct", "last_pct", "linear_pct", "markov_pct",
           "shapley_pct", "holdout_pct", "truth_pct"]


def test_every_method_shares_sum_to_100():
    results = pd.read_csv("data/results.csv")
    for col in METHODS:
        assert results[col].sum() == pytest.approx(100, abs=0.5), col


def test_direct_has_no_true_effect():
    results = pd.read_csv("data/results.csv").set_index("channel")
    assert results.loc["direct", "truth_pct"] == 0


def test_holdout_is_closer_to_truth_than_last_click():
    results = pd.read_csv("data/results.csv")
    holdout_error = (results["holdout_pct"] - results["truth_pct"]).abs().mean()
    last_error = (results["last_pct"] - results["truth_pct"]).abs().mean()
    assert holdout_error < last_error


def _scenario_inputs():
    exposure = pd.read_csv("data/user_exposure.csv.gz")
    params = pd.read_csv("data/channel_params.csv").set_index("channel")
    return exposure, params["effect"].to_dict()


def test_scenario_with_no_change_is_zero():
    exposure, effects = _scenario_inputs()
    same = {c: 1.0 for c in effects}
    assert expected_conversions(exposure, effects, same) == pytest.approx(
        expected_conversions(exposure, effects, {}))


def test_removing_a_channel_matches_known_truth():
    exposure, effects = _scenario_inputs()
    truth = {"paid_search": 514, "organic_search": 378, "social": 532,
             "email": 512, "display": 183, "direct": 0}
    base = expected_conversions(exposure, effects, {})
    for channel, expected in truth.items():
        lost = base - expected_conversions(exposure, effects, {channel: 0.0})
        assert lost == pytest.approx(expected, rel=0.05, abs=1), channel


def test_budget_table_costs_are_positive_and_incremental_is_dearer():
    budget = pd.read_csv("data/budget.csv")
    assert (budget[["last", "true"]] > 0).all().all()
    assert (budget["true"] > budget["last"]).all()