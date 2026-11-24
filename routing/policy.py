"""The router representation (our chromosome).

A router is a list of integers:

    [rule 1 (4 genes), rule 2, rule 3, rule 4, default model]

and each rule is

    [feature, comparison, threshold, model]

feature     index into config.FEATURES
comparison  0 means "<=", 1 means ">"
threshold   index into the threshold list for that feature (quantiles of the training data)
model       index into config.MODELS

The rules are checked in order and the first one that matches picks the model.
If no rule matches, the default model is used.
"""
import numpy as np

import config

N_GENES = config.N_RULES * config.GENES_PER_RULE + 1


def gene_bounds():
    """Lowest and highest allowed value of every gene."""
    low = []
    high = []
    for r in range(config.N_RULES):
        low = low + [0, 0, 0, 0]
        high = high + [len(config.FEATURES) - 1, 1, config.N_THRESHOLDS - 1, len(config.MODELS) - 1]
    low.append(0)
    high.append(len(config.MODELS) - 1)
    return np.array(low), np.array(high)


def make_thresholds(train_features):
    """Threshold choices for every feature (the 10%, 20%, ..., 90% quantiles on the training set)."""
    levels = np.linspace(0.1, 0.9, config.N_THRESHOLDS)
    thresholds = []
    for f in range(train_features.shape[1]):
        thresholds.append(np.quantile(train_features[:, f], levels))
    return np.array(thresholds)


def get_rule(genes, r):
    """Returns (feature, comparison, threshold index, model) for rule number r."""
    start = r * config.GENES_PER_RULE
    return int(genes[start]), int(genes[start + 1]), int(genes[start + 2]), int(genes[start + 3])


def route(genes, features, thresholds):
    """Picks a model index for every problem (row of features)."""
    n = features.shape[0]
    choice = np.full(n, -1)

    for r in range(config.N_RULES):
        feature, comparison, t, model = get_rule(genes, r)
        values = features[:, feature]
        limit = thresholds[feature][t]
        if comparison == 0:
            matches = values <= limit
        else:
            matches = values > limit
        # only problems that no earlier rule has taken
        new = (choice == -1) & matches
        choice[new] = model

    default_model = int(genes[-1])
    choice[choice == -1] = default_model
    return choice


def describe(genes, thresholds):
    """Readable version of a router, for printing and for the report."""
    lines = []
    for r in range(config.N_RULES):
        feature, comparison, t, model = get_rule(genes, r)
        if comparison == 0:
            sign = "<="
        else:
            sign = ">"
        limit = round(float(thresholds[feature][t]), 2)
        lines.append(f"IF {config.FEATURES[feature]} {sign} {limit} THEN {config.MODEL_NAMES[model]}")
    lines.append(f"ELSE {config.MODEL_NAMES[int(genes[-1])]}")
    return "\n".join(lines)


def random_router(rng):
    """A random valid router."""
    low, high = gene_bounds()
    return rng.integers(low, high + 1)
