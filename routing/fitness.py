"""Fitness function for a router.

For a set of problems D:

    pass_rate(router) = average score of the model the router picked for each problem
    cost(router)      = average recorded cost (USD) of the model it picked

The goal is the lowest cost while the pass rate stays at most 5 percentage
points below the best single model (the floor). Lower fitness is better.

    fitness = cost / cost_of_best_model + PENALTY * max(0, floor - pass_rate)

The first part is the cost relative to always using the best model (1.0 means
the same cost). The second part is the penalty for going under the floor.
"""
import numpy as np

import config
from routing.policy import route


def evaluate_choices(choice, split):
    """Pass rate and mean cost when model choice[i] is used for problem i."""
    rows = np.arange(split.n)
    pass_rate = split.scores[rows, choice].mean()
    mean_cost = split.costs[rows, choice].mean()
    return pass_rate, mean_cost


class Reference:
    """The best single model and the pass rate floor for one split.

    The best model is chosen on the training set only. For the validation and
    test sets we keep the same model and just measure it on those problems.

    margin raises the floor a bit. It is only used during the search (see
    SAFETY_MARGIN in config.py). Results are always reported with margin 0.

    penalty is the penalty weight. It is config.PENALTY unless it is given
    (only penalty_sensitivity.py changes it).
    """

    def __init__(self, split, best_model, margin=0.0, penalty=None):
        self.best_model = best_model
        self.pass_rate = split.scores[:, best_model].mean()
        self.cost = split.costs[:, best_model].mean()
        self.floor = self.pass_rate - config.QUALITY_DROP + margin
        if penalty is None:
            penalty = config.PENALTY
        self.penalty = penalty


def best_single_model(train_split):
    """Model with the highest training pass rate (ties go to the cheaper model)."""
    best = 0
    for j in range(len(config.MODELS)):
        rate = train_split.scores[:, j].mean()
        best_rate = train_split.scores[:, best].mean()
        if rate > best_rate:
            best = j
        elif rate == best_rate and train_split.costs[:, j].mean() < train_split.costs[:, best].mean():
            best = j
    return best


def fitness_from_metrics(pass_rate, mean_cost, reference):
    violation = max(0.0, reference.floor - pass_rate)
    return mean_cost / reference.cost + reference.penalty * violation


def evaluate_router(genes, split, thresholds, reference):
    """Returns a dict with the genes, pass rate, cost, violation and fitness of one router."""
    choice = route(genes, split.features, thresholds)
    pass_rate, mean_cost = evaluate_choices(choice, split)
    result = {}
    result["genes"] = genes
    result["pass_rate"] = pass_rate
    result["cost"] = mean_cost
    result["violation"] = max(0.0, reference.floor - pass_rate)
    result["fitness"] = fitness_from_metrics(pass_rate, mean_cost, reference)
    return result
