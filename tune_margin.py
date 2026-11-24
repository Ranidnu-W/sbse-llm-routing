"""Picks the safety margin for the pass rate floor.

Without a margin, the best router of a run sits right at the floor on the
training set, and on new problems it ends up under the floor about half the
time. So the search uses floor + margin instead.

To pick the margin we use 5-fold cross validation on the training set only.
For every fold and every margin in config.MARGIN_CHOICES we search on the other
4 folds with the raised floor, then measure the best router on the held out
fold with the real floor (margin 0). The margin with the lowest average held
out fitness wins. Fitness already includes the penalty for going under the
floor, so this balances cost against falling under it.

After that we do a check on the validation set (margin 0 vs the chosen margin).
The validation set is not used to pick anything and the test set is not used
at all. Put the chosen margin in config.SAFETY_MARGIN by hand.
"""
import os

import pandas as pd

import config
from routing.data import Split, load_problems, make_folds, make_splits, outcome_pattern
from routing.fitness import Reference, best_single_model, evaluate_router
from routing.policy import make_thresholds
from routing.search import run_ga, run_random_search


def run_both(split, thresholds, reference, seed):
    """GA and random search with the same budget. Returns (method name, best router) pairs."""
    ga = run_ga(split, thresholds, reference, seed)
    rs = run_random_search(split, thresholds, reference, seed, ga["n_evals"])
    return [("GA", ga["best"]), ("Random search", rs["best"])]


def result_row(margin, method, seed, router, split, thresholds, reference):
    result = evaluate_router(router, split, thresholds, reference)
    row = {}
    row["margin"] = margin
    row["method"] = method
    row["seed"] = seed
    row["pass_rate"] = result["pass_rate"]
    row["cost_vs_best"] = result["cost"] / reference.cost
    row["meets_floor"] = result["violation"] == 0
    row["fitness"] = result["fitness"]
    return row


def cross_validation(df, train):
    folds = make_folds(outcome_pattern(df.iloc[train.rows]), config.N_FOLDS, config.SPLIT_SEED)
    rows = []
    for k in range(config.N_FOLDS):
        search_part = Split(df, train.rows[folds != k], "search")
        held_out = Split(df, train.rows[folds == k], "held_out")
        # everything is computed from the 4 search folds, like in the real experiment
        best = best_single_model(search_part)
        thresholds = make_thresholds(search_part.features)
        held_out_ref = Reference(held_out, best)

        for margin in config.MARGIN_CHOICES:
            search_ref = Reference(search_part, best, margin)
            for seed in config.TUNING_SEEDS:
                for method, router in run_both(search_part, thresholds, search_ref, seed):
                    row = result_row(margin, method, seed, router, held_out, thresholds, held_out_ref)
                    row["fold"] = k
                    rows.append(row)
        print(f"fold {k + 1} of {config.N_FOLDS} done")
    return pd.DataFrame(rows)


def validation_check(train, val, margins):
    best = best_single_model(train)
    thresholds = make_thresholds(train.features)
    val_ref = Reference(val, best)
    rows = []
    for margin in margins:
        search_ref = Reference(train, best, margin)
        for seed in config.TUNING_SEEDS:
            for method, router in run_both(train, thresholds, search_ref, seed):
                rows.append(result_row(margin, method, seed, router, val, thresholds, val_ref))
    return pd.DataFrame(rows)


def print_table(results):
    table = results.groupby(["margin", "method"])[["fitness", "meets_floor", "cost_vs_best", "pass_rate"]].mean()
    print(table.round(3).to_string())


def main():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df = load_problems()
    train, val, test = make_splits(df)

    print(f"cross validation on the training set ({config.N_FOLDS} folds, {len(config.TUNING_SEEDS)} seeds)")
    cv = cross_validation(df, train)
    cv.to_csv(os.path.join(config.RESULTS_DIR, "margin_tuning.csv"), index=False)
    print("\naverage over folds and seeds, measured on the held out fold:")
    print_table(cv)

    # GA and random search use the same fitness function, so they get the same margin
    by_margin = cv.groupby("margin")["fitness"].mean()
    chosen = float(by_margin.idxmin())
    print("\naverage held out fitness for each margin (both methods):")
    print(by_margin.round(3).to_string())
    print(f"\nchosen margin: {chosen}")

    print("\ncheck on the validation set:")
    check = validation_check(train, val, [0.0, chosen])
    check.to_csv(os.path.join(config.RESULTS_DIR, "margin_check_val.csv"), index=False)
    print_table(check)

    if chosen != config.SAFETY_MARGIN:
        print(f"\nconfig.SAFETY_MARGIN is {config.SAFETY_MARGIN} but the best margin was {chosen}, change it in config.py")


if __name__ == "__main__":
    main()
