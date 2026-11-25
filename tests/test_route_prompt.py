import numpy as np

import config
from route_prompt import matching_rule
from routing.policy import get_rule, random_router, route

THRESHOLDS = np.tile(np.arange(config.N_THRESHOLDS, dtype=float), (len(config.FEATURES), 1))


def test_matching_rule_agrees_with_route():
    rng = np.random.default_rng(0)
    features = rng.integers(0, 9, size=(200, len(config.FEATURES))).astype(float)
    for k in range(20):
        genes = random_router(rng)
        choice = route(genes, features, THRESHOLDS)
        for i in range(len(features)):
            r = matching_rule(genes, features[i], THRESHOLDS)
            if r == -1:
                assert choice[i] == genes[-1]
            else:
                assert choice[i] == get_rule(genes, r)[3]
