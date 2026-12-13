import numpy as np

import config
from routing.fitness import Reference, evaluate_router
from routing.policy import make_thresholds
from routing.search import run_ga, run_random_search
from tests.helpers import FakeSplit


def toy_problem():
    """Model 0 (cheap) only solves problems with feature 0 small, model 2 solves all of them.

    The best router sends small ones to model 0 and the rest to model 2, which
    passes everything at cost (0.1 * 50 + 2.0 * 50) / 100 = 1.05.
    """
    rng = np.random.default_rng(0)
    features = rng.integers(0, 2, size=(100, len(config.FEATURES))).astype(float)
    features[:, 0] = np.arange(100)
    scores = np.zeros((100, 3))
    scores[:50, 0] = 1
    scores[:, 2] = 1
    costs = np.tile([0.1, 1.0, 2.0], (100, 1))
    return FakeSplit(features, scores, costs)


def test_ga_finds_the_best_router_on_a_toy_problem():
    split = toy_problem()
    thresholds = make_thresholds(split.features)
    # put the perfect cut point (49.5) in the threshold list
    thresholds[0][4] = 49.5
    ref = Reference(split, 2)
    out = run_ga(split, thresholds, ref, seed=1)
    best = evaluate_router(out["best"], split, thresholds, ref)
    assert best["pass_rate"] == 1.0
    assert best["cost"] == 1.05


def test_same_seed_gives_same_result():
    split = toy_problem()
    thresholds = make_thresholds(split.features)
    ref = Reference(split, 2)
    a = run_ga(split, thresholds, ref, seed=5)
    b = run_ga(split, thresholds, ref, seed=5)
    assert a["curve"] == b["curve"]
    r1 = run_random_search(split, thresholds, ref, seed=5, n_evals=300)
    r2 = run_random_search(split, thresholds, ref, seed=5, n_evals=300)
    assert r1["curve"] == r2["curve"]
    assert r1["n_evals"] == 300


def test_ga_settings_can_be_changed():
    # tune_params.py changes the population size and generations, the budget should follow
    split = toy_problem()
    thresholds = make_thresholds(split.features)
    ref = Reference(split, 2)
    out = run_ga(split, thresholds, ref, seed=3, pop_size=10, n_generations=5,
                 crossover_prob=0.6, mutation_prob=0.5)
    assert out["n_evals"] == 50
