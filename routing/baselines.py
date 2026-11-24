"""Simple routers we compare the searched routers against.

Each function returns the chosen model index for every problem in a split.
"""
import numpy as np

import config


def always(model, split):
    """Use the same model for every problem."""
    return np.full(split.n, model)


def random_routing(split, rng):
    """Pick a model at random for every problem (no rules at all)."""
    return rng.integers(0, len(config.MODELS), size=split.n)


def length_cutoffs(train_split):
    """Cutoffs for the length heuristic (the 1/3 and 2/3 quantiles of prompt length on train)."""
    lengths = train_split.features[:, config.FEATURES.index("n_chars")]
    return np.quantile(lengths, [1 / 3, 2 / 3])


def length_heuristic(split, cutoffs):
    """Hand written rule that sends short prompts to the cheapest model and long ones to the best.

    This is the "obvious" router a person might write without any search.
    """
    lengths = split.features[:, config.FEATURES.index("n_chars")]
    choice = np.full(split.n, 1)
    choice[lengths <= cutoffs[0]] = 0
    choice[lengths > cutoffs[1]] = 2
    return choice


def oracle(split):
    """Cheapest model that passes each problem (cheapest overall if none pass).

    This needs the answers, so it can't be used for real. It only shows the best
    any router could possibly do with these three models.
    """
    choice = np.zeros(split.n, dtype=int)
    for i in range(split.n):
        best = -1
        for j in range(len(config.MODELS)):
            if split.scores[i, j] == 1:
                if best == -1 or split.costs[i, j] < split.costs[i, best]:
                    best = j
        if best == -1:
            best = int(np.argmin(split.costs[i]))
        choice[i] = best
    return choice
