"""Two objective version of the experiment: NSGA-II vs random search.

Instead of one fitness value with a floor, the search looks at cost and pass
rate separately and keeps the whole trade-off (the Pareto front). For every
run we:

1. Take the Pareto front of all routers it evaluated on the training set.
2. Measure the hypervolume of that front on train, and of the same routers on
   the test set.
3. Pick one router from the front to actually use: the cheapest one whose
   training pass rate is at least the floor plus the safety margin (the same
   rule the single objective GA follows). Measure it on validation and test.

Random search gets the same number of evaluations as NSGA-II. Results go to
results/pareto_runs.csv and results/pareto_fronts_seed1.csv.
"""
import os

import pandas as pd

import config
from routing.data import load_problems, make_splits
from routing.fitness import Reference, best_single_model, evaluate_router
from routing.pareto import cheapest_above, hypervolume, pareto_front
from routing.policy import describe, make_thresholds
from routing.search import run_nsga2, run_random_search


def main():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df = load_problems()
    train, val, test = make_splits(df)
    best = best_single_model(train)
    train_ref = Reference(train, best)
    val_ref = Reference(val, best)
    test_ref = Reference(test, best)
    thresholds = make_thresholds(train.features)
    pick_floor = train_ref.floor + config.SAFETY_MARGIN

    run_rows = []
    front_rows = []
    for seed in range(1, config.N_RUNS + 1):
        nsga = run_nsga2(train, thresholds, train_ref, seed)
        rs = run_random_search(train, thresholds, train_ref, seed, nsga["n_evals"])

        for method, output in [("NSGA-II", nsga), ("Random search", rs)]:
            front = pareto_front(output["log"])
            test_results = []
            for r in front:
                test_results.append(evaluate_router(r["genes"], test, thresholds, test_ref))

            row = {}
            row["method"] = method
            row["seed"] = seed
            row["n_evals"] = output["n_evals"]
            row["runtime_s"] = output["runtime"]
            row["front_size"] = len(front)
            row["train_hv"] = hypervolume(front, train_ref)
            row["test_hv"] = hypervolume(test_results, test_ref)

            picked = cheapest_above(front, pick_floor)
            row["router_genes"] = " ".join(str(int(g)) for g in picked["genes"])
            row["router"] = describe(picked["genes"], thresholds).replace("\n", " | ")
            for split, ref in [(train, train_ref), (val, val_ref), (test, test_ref)]:
                result = evaluate_router(picked["genes"], split, thresholds, ref)
                row[split.name + "_pass_rate"] = result["pass_rate"]
                row[split.name + "_cost_vs_best"] = result["cost"] / ref.cost
                row[split.name + "_meets_floor"] = result["violation"] == 0
                row[split.name + "_fitness"] = result["fitness"]
            run_rows.append(row)

            # the fronts of seed 1, for the plot
            if seed == 1:
                for k in range(len(front)):
                    front_rows.append({"method": method,
                                       "train_cost_vs_best": front[k]["cost"] / train_ref.cost,
                                       "train_pass_rate": front[k]["pass_rate"],
                                       "test_cost_vs_best": test_results[k]["cost"] / test_ref.cost,
                                       "test_pass_rate": test_results[k]["pass_rate"]})

        last_ns = run_rows[-2]
        last_rs = run_rows[-1]
        print(f"seed {seed:2d}: NSGA-II hv train {last_ns['train_hv']:.4f} test {last_ns['test_hv']:.4f} "
              f"front {last_ns['front_size']} | RS hv train {last_rs['train_hv']:.4f} "
              f"test {last_rs['test_hv']:.4f} front {last_rs['front_size']}")

    pd.DataFrame(run_rows).to_csv(os.path.join(config.RESULTS_DIR, "pareto_runs.csv"), index=False)
    pd.DataFrame(front_rows).to_csv(os.path.join(config.RESULTS_DIR, "pareto_fronts_seed1.csv"), index=False)
    print("\nsaved results to", config.RESULTS_DIR)


if __name__ == "__main__":
    main()
