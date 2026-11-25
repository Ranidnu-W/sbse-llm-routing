import numpy as np

import config
from run_ablation import keep_features, shuffle_features
from tests.helpers import FakeSplit


def make_split():
    features = np.arange(5 * len(config.FEATURES), dtype=float).reshape(5, len(config.FEATURES)) + 1
    return FakeSplit(features, np.zeros((5, 3)), np.ones((5, 3)))


def test_keep_features_zeroes_the_others_and_leaves_the_original_alone():
    split = make_split()
    small = keep_features(split, ["n_chars"])
    assert np.all(small.features[:, 0] == split.features[:, 0])
    assert np.all(small.features[:, 1:] == 0)
    assert np.all(split.features > 0)


def test_shuffle_keeps_the_same_rows():
    split = make_split()
    shuffled = shuffle_features(split, np.random.default_rng(0))
    assert sorted(map(tuple, shuffled.features)) == sorted(map(tuple, split.features))
    assert np.all(shuffled.scores == split.scores)
