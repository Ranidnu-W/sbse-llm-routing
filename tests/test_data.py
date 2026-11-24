import numpy as np

from routing.data import make_folds, split_problems


def test_split_is_disjoint_complete_and_repeatable():
    groups = ["111"] * 50 + ["011"] * 30 + ["000"] * 20
    train, val, test = split_problems(groups, seed=3)
    all_rows = np.concatenate([train, val, test])
    assert len(all_rows) == 100
    assert len(set(all_rows)) == 100
    assert len(train) == 60 and len(val) == 20 and len(test) == 20

    train2, val2, test2 = split_problems(groups, seed=3)
    assert list(train) == list(train2) and list(test) == list(test2)


def test_split_keeps_group_proportions():
    groups = ["111"] * 50 + ["000"] * 50
    train, val, test = split_problems(groups, seed=0)
    labels = np.array(groups)
    assert (labels[train] == "111").sum() == 30
    assert (labels[test] == "111").sum() == 10


def test_folds_cover_everything_and_are_balanced():
    groups = ["111"] * 52 + ["011"] * 31 + ["000"] * 17
    folds = make_folds(groups, 5, seed=0)
    sizes = [int((folds == k).sum()) for k in range(5)]
    assert sum(sizes) == 100
    assert max(sizes) - min(sizes) <= 1
    # every group is spread over the folds
    labels = np.array(groups)
    for k in range(5):
        assert (labels[folds == k] == "111").sum() in (10, 11)
