"""Runs the main experiment.

1. Measures the baselines (fixed models, random routing, length rule, oracle).
2. Runs the GA and random search N_RUNS times each with different seeds.
   Both search on the training set with the same number of evaluations.
   This is done twice, once with the plain floor (margin 0) and once with the
   safety margin from tune_margin.py, so we can show the difference.
3. Measures the best router of every run on the validation and test sets,
   always against the real floor (margin 0).

Results are saved as CSV files in results/. analyze_results.py makes the
tables, statistics and plots from them.
"""
import os

import numpy as np
import pandas as pd

import config
from routing import baselines
from routing.data import load_problems, make_splits
from routing.fitness import Reference, best_single_model, evaluate_choices, evaluate_router
from routing.policy import describe, make_thresholds
from routing.search import run_ga, run_random_search


def baseline_rows(name, choices, splits, references):
    """One row per split for a baseline router. choices[k] is the model picked for each problem in splits[k]."""
    rows = []
    for k in range(len(splits)):
        split = splits[k]
        pass_rate, cost = evaluate_choices(choices[k], split)
        ref = references[split.name]
        row = {}
        row["method"] = name
        row["split"] = split.name
        row["pass_rate"] = pass_rate
        row["cost"] = cost
        row["cost_vs_best"] = cost / ref.cost
        row["meets_floor"] = pass_rate >= ref.floor
        rows.append(row)
    return rows


def run_row(method, margin, seed, output, splits, thresholds, references):
    router = output["best"]
    row = {}
    row["method"] = method
    row["margin"] = margin
    row["seed"] = seed
    row["n_evals"] = output["n_evals"]
    row["runtime_s"] = output["runtime"]
    row["best_train_fitness"] = output["best_train_fitness"]
    row["fitness_at_500"] = output["curve"][499]
    for split in splits:
        result = evaluate_router(router, split, thresholds, references[split.name])
        row[split.name + "_pass_rate"] = result["pass_rate"]
        row[split.name + "_cost"] = result["cost"]
        row[split.name + "_cost_vs_best"] = result["cost"] / references[split.name].cost
        row[split.name + "_violation"] = result["violation"]
        row[split.name + "_meets_floor"] = result["violation"] == 0
        row[split.name + "_fitness"] = result["fitness"]
    row["router_genes"] = " ".join(str(int(g)) for g in router)
    row["router"] = describe(router, thresholds).replace("\n", " | ")
    return row


def main():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    df = load_problems()
    train, val, test = make_splits(df)
    splits = [train, val, test]
    print(f"problems: train {train.n}, val {val.n}, test {test.n}")

    # the reference model is picked on the training set only
    best = best_single_model(train)
    references = {}
    for split in splits:
        references[split.name] = Reference(split, best)
    print(f"best single model on train: {config.MODEL_NAMES[best]}, "
          f"pass rate {references['train'].pass_rate:.3f}, floor {references['train'].floor:.3f}")

    thresholds = make_thresholds(train.features)

    # baselines
    rows = []
    for j in range(len(config.MODELS)):
        choices = [baselines.always(j, s) for s in splits]
        rows += baseline_rows("always " + config.MODEL_NAMES[j], choices, splits, references)

    # random routing changes every time, so we average 30 seeds
    random_rows = []
    for seed in range(1, config.N_RUNS + 1):
        rng = np.random.default_rng(seed)
        choices = [baselines.random_routing(s, rng) for s in splits]
        random_rows += baseline_rows("random routing", choices, splits, references)
    random_df = pd.DataFrame(random_rows).groupby(["method", "split"], as_index=False).mean()
    # after averaging, meets_floor is the fraction of seeds that met the floor, so count it as yes if most did
    random_df["meets_floor"] = random_df["meets_floor"] > 0.5

    cutoffs = baselines.length_cutoffs(train)
    choices = [baselines.length_heuristic(s, cutoffs) for s in splits]
    rows += baseline_rows("length rule", choices, splits, references)
    choices = [baselines.oracle(s) for s in splits]
    rows += baseline_rows("oracle (not deployable)", choices, splits, references)

    baseline_df = pd.concat([pd.DataFrame(rows), random_df], ignore_index=True)
    baseline_df.to_csv(os.path.join(config.RESULTS_DIR, "baselines.csv"), index=False)
    print("\nbaselines on the test set:")
    print(baseline_df[baseline_df["split"] == "test"].to_string(index=False))

    # GA vs random search, without and with the safety margin
    run_rows = []
    curve_rows = []
    log_rows = []
    for margin in [0.0, config.SAFETY_MARGIN]:
        print(f"\nmargin {margin}")
        search_ref = Reference(train, best, margin)
        for seed in range(1, config.N_RUNS + 1):
            ga = run_ga(train, thresholds, search_ref, seed)
            rs = run_random_search(train, thresholds, search_ref, seed, ga["n_evals"])

            for method, output in [("GA", ga), ("Random search", rs)]:
                run_rows.append(run_row(method, margin, seed, output, splits, thresholds, references))

                # curves and the cost vs pass rate plot are only made for the final setup
                if margin != config.SAFETY_MARGIN:
                    continue
                # convergence curve, every 10th evaluation is enough for plotting
                for k in range(0, len(output["curve"]), 10):
                    curve_rows.append({"method": method, "seed": seed, "evaluation": k + 1,
                                       "best_fitness": output["curve"][k]})
                curve_rows.append({"method": method, "seed": seed, "evaluation": len(output["curve"]),
                                   "best_fitness": output["curve"][-1]})

                # every router evaluated in seed 1
                if seed == 1:
                    for result in output["log"]:
                        log_rows.append({"method": method, "pass_rate": result["pass_rate"],
                                         "cost": result["cost"], "fitness": result["fitness"]})

            last_ga = run_rows[-2]
            last_rs = run_rows[-1]
            print(f"seed {seed:2d}: GA train {last_ga['best_train_fitness']:.3f} test cost "
                  f"{last_ga['test_cost_vs_best']:.3f} pass {last_ga['test_pass_rate']:.3f} | "
                  f"RS train {last_rs['best_train_fitness']:.3f} test cost "
                  f"{last_rs['test_cost_vs_best']:.3f} pass {last_rs['test_pass_rate']:.3f}")

    pd.DataFrame(run_rows).to_csv(os.path.join(config.RESULTS_DIR, "runs.csv"), index=False)
    pd.DataFrame(curve_rows).to_csv(os.path.join(config.RESULTS_DIR, "curves.csv"), index=False)
    pd.DataFrame(log_rows).to_csv(os.path.join(config.RESULTS_DIR, "seed1_all_evaluations.csv"), index=False)
    print("\nsaved results to", config.RESULTS_DIR)


if __name__ == "__main__":
    main()
