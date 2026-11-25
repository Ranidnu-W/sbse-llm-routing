"""Small demo: routes a new coding problem with the final GA router.

The router is the GA router (with the safety margin) that had the best
validation fitness, the same one shown in results/summary.md. Run
run_experiments.py first.

    python route_prompt.py problem.txt
    cat problem.txt | python route_prompt.py

Paste the whole problem, including the starter code if there is one (the
router looks for "class Solution"). This only picks the model, it doesn't
call any LLM.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

import config
from routing.data import load_problems, make_splits
from routing.features import compute_features
from routing.policy import describe, get_rule, make_thresholds


def load_final_router():
    runs = pd.read_csv(os.path.join(config.RESULTS_DIR, "runs.csv"))
    runs = runs[(runs["method"] == "GA") & (runs["margin"] == config.SAFETY_MARGIN)]
    row = runs.sort_values("val_fitness").iloc[0]
    return np.array([int(g) for g in row["router_genes"].split()])


def matching_rule(genes, values, thresholds):
    """Number of the first rule that matches (0 to N_RULES - 1), or -1 if the default is used."""
    for r in range(config.N_RULES):
        feature, comparison, t, model = get_rule(genes, r)
        limit = thresholds[feature][t]
        if comparison == 0 and values[feature] <= limit:
            return r
        if comparison == 1 and values[feature] > limit:
            return r
    return -1


def main():
    parser = argparse.ArgumentParser(description="Pick a model for a coding problem.")
    parser.add_argument("file", nargs="?", help="text file with the problem (reads stdin if left out)")
    args = parser.parse_args()

    if args.file:
        with open(args.file) as f:
            text = f.read()
    else:
        text = sys.stdin.read()

    # thresholds come from the training set, like in the experiments
    train, val, test = make_splits(load_problems())
    thresholds = make_thresholds(train.features)
    genes = load_final_router()

    features = compute_features(text, text)
    values = [features[name] for name in config.FEATURES]

    print("features:")
    for name in config.FEATURES:
        print(f"  {name:18s} {features[name]}")
    print("\nrouter:")
    print(describe(genes, thresholds))

    r = matching_rule(genes, values, thresholds)
    if r == -1:
        model = int(genes[-1])
        reason = "no rule matched, so the default is used"
    else:
        model = get_rule(genes, r)[3]
        reason = f"rule {r + 1} matched"
    print(f"\nchosen model: {config.MODEL_NAMES[model]} ({reason})")


if __name__ == "__main__":
    main()
