"""How much do the results depend on the penalty weight in the fitness function?

The fitness is cost / cost of GPT-5 + PENALTY * (how far the pass rate is under
the floor), and we use PENALTY = 100. Here we rerun the GA and random search
with other weights (PENALTY_CHOICES in config.py) and everything else the same:
the same 30 seeds as the final runs, 2,000 evaluations, and the safety margin.

Only the search uses the other weight. The best router of each run is then
measured on the validation and test sets with the normal fitness (PENALTY =
100 and the real floor), so the numbers can be compared between weights. With
PENALTY = 100 the runs are exactly the final runs in results/runs.csv.

A very large weight works like a hard constraint: any router under the floor
is worse than any router above it.
"""
import os

import pandas as pd

import config
from routing.data import load_problems, make_splits
from routing.fitness import Reference, best_single_model, evaluate_router
from routing.policy import make_thresholds
from routing.search import run_ga, run_random_search
from routing.stats import compare

METHODS = ["GA", "Random search"]


def main():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df = load_problems()
    train, val, test = make_splits(df)
    best = best_single_model(train)
    thresholds = make_thresholds(train.features)
    val_ref = Reference(val, best)
    test_ref = Reference(test, best)

    rows = []
    for penalty in config.PENALTY_CHOICES:
        search_ref = Reference(train, best, config.SAFETY_MARGIN, penalty=penalty)
        for seed in range(1, config.N_RUNS + 1):
            ga = run_ga(train, thresholds, search_ref, seed)
            rs = run_random_search(train, thresholds, search_ref, seed, ga["n_evals"])
            for method, output in [("GA", ga), ("Random search", rs)]:
                val_result = evaluate_router(output["best"], val, thresholds, val_ref)
                test_result = evaluate_router(output["best"], test, thresholds, test_ref)
                row = {}
                row["penalty"] = penalty
                row["method"] = method
                row["seed"] = seed
                row["n_evals"] = output["n_evals"]
                row["val_meets_floor"] = val_result["violation"] == 0
                row["test_pass_rate"] = test_result["pass_rate"]
                row["test_cost_vs_best"] = test_result["cost"] / test_ref.cost
                row["test_meets_floor"] = test_result["violation"] == 0
                row["test_fitness"] = test_result["fitness"]
                row["router_genes"] = " ".join(str(int(g)) for g in output["best"])
                rows.append(row)
        print(f"done: penalty {penalty}")

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(config.RESULTS_DIR, "penalty_sensitivity.csv"), index=False)

    print()
    print(penalty_table(results))


def penalty_table(results):
    """Markdown table with one line per penalty weight and method. Also used by analyze_results.py."""
    lines = ["| Penalty weight | Method | Test cost (vs GPT-5) | Test pass rate | Runs meeting val floor "
             "| Runs meeting test floor | Test fitness (penalty 100) | p-value vs ours | A12 vs ours |",
             "|---|---|---|---|---|---|---|---|---|"]
    for penalty in config.PENALTY_CHOICES:
        for method in METHODS:
            r = results[(results["penalty"] == penalty) & (results["method"] == method)]
            ours = results[(results["penalty"] == config.PENALTY) & (results["method"] == method)]
            if penalty == config.PENALTY:
                p_text = "(ours)"
                a12_text = "-"
            else:
                result = compare(list(r["test_fitness"]), list(ours["test_fitness"]))
                p_text = f"{result['p_value']:.4f}"
                a12_text = f"{result['a12']:.2f}"
            lines.append(f"| {penalty} | {method} | {r['test_cost_vs_best'].median():.3f} "
                         f"| {r['test_pass_rate'].median():.3f} | {int(r['val_meets_floor'].sum())}/{len(r)} "
                         f"| {int(r['test_meets_floor'].sum())}/{len(r)} | {r['test_fitness'].median():.3f} "
                         f"| {p_text} | {a12_text} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
