import numpy as np
import pytest

import config
from routing.fitness import Reference, best_single_model, evaluate_choices, fitness_from_metrics
from tests.helpers import FakeSplit

# 4 problems, 3 models. Model 2 passes everything but is expensive.
SCORES = [[1, 1, 1], [0, 1, 1], [0, 0, 1], [1, 0, 1]]
COSTS = [[0.1, 1.0, 2.0]] * 4
SPLIT = FakeSplit(np.zeros((4, len(config.FEATURES))), SCORES, COSTS)


def test_best_single_model():
    assert best_single_model(SPLIT) == 2


def test_evaluate_choices_by_hand():
    pass_rate, cost = evaluate_choices(np.array([0, 1, 2, 0]), SPLIT)
    assert pass_rate == 1.0
    assert cost == pytest.approx((0.1 + 1.0 + 2.0 + 0.1) / 4)


def test_fitness_without_and_with_penalty():
    ref = Reference(SPLIT, 2)  # pass rate 1.0, cost 2.0, floor 0.95
    assert ref.floor == pytest.approx(0.95)

    # meets the floor, so fitness is just cost relative to the best model
    assert fitness_from_metrics(1.0, 1.0, ref) == pytest.approx(0.5)

    # pass rate 0.75 is 0.20 under the floor
    expected = 0.1 / 2.0 + config.PENALTY * 0.20
    assert fitness_from_metrics(0.75, 0.1, ref) == pytest.approx(expected)


def test_penalty_weight_can_be_changed():
    # default weight comes from config.py
    assert Reference(SPLIT, 2).penalty == config.PENALTY

    # pass rate 0.75 is 0.20 under the floor, cost 0.1 is 0.05 of the best model
    ref = Reference(SPLIT, 2, penalty=10)
    assert fitness_from_metrics(0.75, 0.1, ref) == pytest.approx(0.05 + 10 * 0.20)
    # meeting the floor is not affected by the weight
    assert fitness_from_metrics(1.0, 1.0, ref) == pytest.approx(0.5)


def test_margin_raises_the_floor():
    ref = Reference(SPLIT, 2, margin=0.02)
    assert ref.floor == pytest.approx(0.97)
    # pass rate 0.96 is fine for the real floor but 0.01 under the raised one
    assert fitness_from_metrics(0.96, 1.0, ref) == pytest.approx(0.5 + config.PENALTY * 0.01)
