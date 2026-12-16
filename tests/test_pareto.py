import numpy as np
import pytest

import config
from routing.fitness import Reference
from routing.pareto import best_by_fitness, hypervolume, pareto_front
from routing.search import run_nsga2
from tests.helpers import FakeSplit


class FakeReference:
    cost = 1.0
    penalty = config.PENALTY


def result(cost, pass_rate):
    return {"cost": cost, "pass_rate": pass_rate}


def test_front_drops_dominated_and_duplicate_routers():
    results = [result(0.5, 0.80), result(0.6, 0.79), result(0.2, 0.70),
               result(0.5, 0.80), result(0.9, 0.85), result(0.3, 0.65)]
    front = pareto_front(results)
    points = [(r["cost"], r["pass_rate"]) for r in front]
    assert points == [(0.2, 0.70), (0.5, 0.80), (0.9, 0.85)]


def test_hypervolume_by_hand():
    # one router at cost 0.1, pass rate 0.9 covers a rectangle up to the reference point
    expected = (config.HV_REF_COST - 0.1) * (0.9 - config.HV_REF_PASS)
    assert hypervolume([result(0.1, 0.9)], FakeReference()) == pytest.approx(expected)
    # a dominated router does not add anything
    assert hypervolume([result(0.1, 0.9), result(0.5, 0.8)], FakeReference()) == pytest.approx(expected)


def test_best_by_fitness_uses_the_penalty():
    ref = FakeReference()
    ref.floor = 0.75
    results = [result(0.2, 0.70), result(0.5, 0.80), result(0.9, 0.85)]
    # 0.2 is the cheapest but 0.05 under the floor, so the penalty makes it lose
    assert best_by_fitness(results, ref)["cost"] == 0.5
    ref.floor = 0.60
    assert best_by_fitness(results, ref)["cost"] == 0.2


def test_nsga2_runs_with_our_operators():
    rng = np.random.default_rng(0)
    features = rng.integers(0, 2, size=(60, len(config.FEATURES))).astype(float)
    scores = rng.integers(0, 2, size=(60, 3)).astype(float)
    costs = np.tile([0.1, 1.0, 2.0], (60, 1))
    split = FakeSplit(features, scores, costs)
    thresholds = np.tile(np.linspace(0, 1, config.N_THRESHOLDS), (len(config.FEATURES), 1))
    out = run_nsga2(split, thresholds, Reference(split, 2), seed=1)
    assert out["n_evals"] > config.POP_SIZE
    assert len(pareto_front(out["log"])) >= 1
