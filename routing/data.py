"""Loading the benchmark results and splitting the problems."""
import glob
import json
import os

import numpy as np
import pandas as pd

import config


def load_raw_records(model):
    """Reads the LLMRouterBench result file for one model on LiveCodeBench."""
    files = glob.glob(os.path.join(config.RAW_DIR, model, "*.json"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected 1 result file for {model}, found {len(files)}")
    with open(files[0]) as f:
        data = json.load(f)
    return data["records"], files[0]


def load_problems(path=config.PROCESSED_FILE):
    """Loads the processed table (one row per problem)."""
    return pd.read_csv(path)


def score_and_cost_arrays(df):
    """Pass/fail scores and costs as arrays of shape (n_problems, n_models)."""
    scores = np.zeros((len(df), len(config.MODELS)))
    costs = np.zeros((len(df), len(config.MODELS)))
    for j in range(len(config.MODELS)):
        scores[:, j] = df["score_" + str(j)].values
        costs[:, j] = df["cost_" + str(j)].values
    return scores, costs


def split_problems(groups, seed=config.SPLIT_SEED,
                   train_fraction=config.TRAIN_FRACTION, val_fraction=config.VAL_FRACTION):
    """Splits problem row numbers into train, validation and test.

    We split problems (not problem/model pairs) so all three model results for a
    problem always end up in the same set.

    The split is stratified. groups[i] is a label for problem i and every group
    is split 60/20/20 on its own. We use the pass/fail pattern of the three
    models as the label. Without this, one random split gave GPT-5 a pass rate
    of 84.5% on train but 91.5% on test, just from luck. The label is only used
    to split, the router never sees it.
    """
    rng = np.random.default_rng(seed)
    train = []
    val = []
    test = []
    for g in sorted(set(groups)):
        rows = np.where(np.array(groups) == g)[0]
        rows = rng.permutation(rows)
        n_train = int(round(len(rows) * train_fraction))
        n_val = int(round(len(rows) * val_fraction))
        train.extend(rows[:n_train])
        val.extend(rows[n_train:n_train + n_val])
        test.extend(rows[n_train + n_val:])
    return np.sort(train), np.sort(val), np.sort(test)


def make_folds(groups, n_folds, seed):
    """Gives every problem a fold number from 0 to n_folds - 1, for cross validation.

    Stratified the same way as split_problems, so every fold has about the same
    mix of easy and hard problems.
    """
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(groups), dtype=int)
    count = 0  # keeps counting across groups so the folds end up the same size
    for g in sorted(set(groups)):
        rows = np.where(np.array(groups) == g)[0]
        rows = rng.permutation(rows)
        for row in rows:
            folds[row] = count % n_folds
            count += 1
    return folds


def outcome_pattern(df):
    """Label like "101" meaning model 0 passed, model 1 failed, model 2 passed."""
    labels = []
    for i in range(len(df)):
        label = ""
        for j in range(len(config.MODELS)):
            label = label + str(int(df["score_" + str(j)].iloc[i]))
        labels.append(label)
    return labels


class Split:
    """The data for one split: features, scores and costs for its problems."""

    def __init__(self, df, rows, name):
        self.name = name
        self.rows = rows
        part = df.iloc[rows]
        self.features = part[config.FEATURES].values.astype(float)
        self.scores, self.costs = score_and_cost_arrays(part)
        self.n = len(rows)


def make_splits(df):
    train, val, test = split_problems(outcome_pattern(df))
    return Split(df, train, "train"), Split(df, val, "val"), Split(df, test, "test")
