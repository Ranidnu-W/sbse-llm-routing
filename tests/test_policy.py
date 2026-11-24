import numpy as np

import config
from routing.policy import N_GENES, describe, gene_bounds, route

# every feature gets thresholds 0..8 so threshold index t means value t
THRESHOLDS = np.tile(np.arange(config.N_THRESHOLDS, dtype=float), (len(config.FEATURES), 1))


def make_router(rules, default):
    genes = []
    for rule in rules:
        genes = genes + list(rule)
    return np.array(genes + [default])


def test_gene_bounds_have_the_right_length():
    low, high = gene_bounds()
    assert len(low) == N_GENES == len(high)
    assert high[-1] == len(config.MODELS) - 1


def test_first_matching_rule_wins_and_default_is_used():
    # rule 1 sends feature 0 <= 2 to model 0
    # rule 2 sends feature 0 > 1 to model 2 (only reached if rule 1 did not match)
    # rules 3 and 4 never match (feature 0 > 8)
    router = make_router([(0, 0, 2, 0), (0, 1, 1, 2), (0, 1, 8, 1), (0, 1, 8, 1)], default=1)
    features = np.zeros((3, len(config.FEATURES)))
    features[:, 0] = [1, 5, 2]
    assert list(route(router, features, THRESHOLDS)) == [0, 2, 0]

    # nothing matches so the default is used
    router = make_router([(0, 1, 8, 0)] * 4, default=1)
    assert list(route(router, features, THRESHOLDS)) == [1, 1, 1]


def test_describe_is_readable():
    router = make_router([(0, 1, 3, 2)] * 4, default=0)
    text = describe(router, THRESHOLDS)
    assert "IF n_chars > 3.0 THEN GPT-5" in text
    assert text.endswith("ELSE DeepSeek-V3")
