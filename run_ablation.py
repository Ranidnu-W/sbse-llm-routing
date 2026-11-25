"""Feature ablation: how much do the prompt features actually help?

We run the same GA (with the safety margin) and NSGA-II, but only let the
router see some of the features. A feature that is not allowed is set to 0 for
every problem, so a rule on it either matches everything or nothing and can't
tell problems apart. Everything else (genes, operators, budget) stays the same.

As a control we also shuffle the features between problems, so the router sees
real looking values that have nothing to do with the problem.

Results go to results/ablation.csv.
"""
import copy
import os

import numpy as np
import pandas as pd

import config
from routing.data import load_problems, make_splits
from routing.fitness import Reference, best_single_model, evaluate_router
from routing.pareto import hypervolume, pareto_front
from routing.policy import make_thresholds
from routing.search import run_ga, run_nsga2

FEATURE_SETS = {
    "no features": [],
    "length only": ["n_chars"],
    "length + biggest number": ["n_chars", "max_value_log10"],
    "all 7 features": config.FEATURES,
}


def keep_features(split, names):
    """Copy of the split where every feature not in names is 0."""
    new_split = copy.copy(split)
    new_split.features = split.features.copy()
    for f in range(len(config.FEATURES)):
        if config.FEATURES[f] not in names:
            new_split.features[:, f] = 0
    return new_split


def shuffle_features(split, rng):
    """Copy of the split where the feature rows are shuffled between problems."""
    new_split = copy.copy(split)
    new_split.features = split.features[rng.permutation(split.n)]
    return new_split


def run_setting(name, train, test, best):
    train_ref = Reference(train, best)
    test_ref = Reference(test, best)
    search_ref = Reference(train, best, config.SAFETY_MARGIN)
    thresholds = make_thresholds(train.features)

    rows = []
    for seed in range(1, config.N_RUNS + 1):
        row = {}
        row["features"] = name
        row["seed"] = seed

        ga = run_ga(train, thresholds, search_ref, seed)
        result = evaluate_router(ga["best"], test, thresholds, test_ref)
        row["ga_train_fitness"] = ga["best_train_fitness"]
        row["ga_test_cost_vs_best"] = result["cost"] / test_ref.cost
        row["ga_test_pass_rate"] = result["pass_rate"]
        row["ga_test_meets_floor"] = result["violation"] == 0
        row["ga_test_fitness"] = result["fitness"]

        nsga = run_nsga2(train, thresholds, train_ref, seed)
        front = pareto_front(nsga["log"])
        test_results = []
        for r in front:
            test_results.append(evaluate_router(r["genes"], test, thresholds, test_ref))
        row["nsga_train_hv"] = hypervolume(front, train_ref)
        row["nsga_test_hv"] = hypervolume(test_results, test_ref)
        rows.append(row)

    r = pd.DataFrame(rows)
    print(f"{name:25s} GA test cost {r['ga_test_cost_vs_best'].median():.3f} "
          f"meets floor {int(r['ga_test_meets_floor'].sum())}/{len(r)} | "
          f"NSGA-II hv train {r['nsga_train_hv'].median():.4f} test {r['nsga_test_hv'].median():.4f}")
    return rows


def main():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df = load_problems()
    train, val, test = make_splits(df)
    best = best_single_model(train)

    rows = []
    for name in FEATURE_SETS:
        names = FEATURE_SETS[name]
        rows += run_setting(name, keep_features(train, names), keep_features(test, names), best)

    rng = np.random.default_rng(0)
    rows += run_setting("all 7, shuffled (control)", shuffle_features(train, rng),
                        shuffle_features(test, rng), best)

    pd.DataFrame(rows).to_csv(os.path.join(config.RESULTS_DIR, "ablation.csv"), index=False)
    print("\nsaved results to", config.RESULTS_DIR)


if __name__ == "__main__":
    main()
