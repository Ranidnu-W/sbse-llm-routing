import numpy as np


class FakeSplit:
    """Small hand made split for tests."""

    def __init__(self, features, scores, costs, name="train"):
        self.features = np.array(features, dtype=float)
        self.scores = np.array(scores, dtype=float)
        self.costs = np.array(costs, dtype=float)
        self.n = len(self.features)
        self.name = name
