"""Tuning runs for the GA settings (population size, generations, crossover and mutation probability).

We only use the training and validation sets and the tuning seeds, so the
final runs (seeds 1-30) and the test set are not touched.

Part 1 keeps the budget at 2,000 evaluations and changes how it is split
between population size and number of generations.
Part 2 keeps population 50 x 40 generations and tries different crossover
and mutation probabilities.

Every setting searches on the training set with the safety margin, like the
final GA. We record the best training fitness (what the search optimizes) and
the validation fitness of that router against the real floor. Each setting is
compared with the setting we use in config.py with Mann-Whitney U and A12.

The settings in config.py are set by hand after looking at these results.
"""
import os

import pandas as pd

import config
from routing.data import load_problems, make_splits
from routing.fitness import Reference, best_single_model, evaluate_router
from routing.policy import make_thresholds
from routing.search import run_ga
from routing.stats import compare

# (population size, generations), always 2,000 evaluations
BUDGET_SPLITS = [(20, 100), (25, 80), (50, 40), (100, 20)]
CROSSOVER_CHOICES = [0.6, 0.8, 0.9, 1.0]
MUTATION_CHOICES = [0.2, 0.5, 1.0]


def settings_to_try():
    settings = []
    for pop, gens in BUDGET_SPLITS:
        settings.append(("budget split", pop, gens, config.CROSSOVER_PROB, config.MUTATION_PROB))
    for cx in CROSSOVER_CHOICES:
        for mut in MUTATION_CHOICES:
            settings.append(("operator probabilities", config.POP_SIZE, config.N_GENERATIONS, cx, mut))
    return settings


def setting_name(pop, gens, cx, mut):
    return f"pop {pop} x {gens} gens, crossover {cx}, mutation {mut}"


def main():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df = load_problems()
    train, val, test = make_splits(df)
    best = best_single_model(train)
    thresholds = make_thresholds(train.features)
    search_ref = Reference(train, best, config.SAFETY_MARGIN)
    val_ref = Reference(val, best)

    rows = []
    for part, pop, gens, cx, mut in settings_to_try():
        for seed in config.PARAM_TUNING_SEEDS:
            ga = run_ga(train, thresholds, search_ref, seed, pop_size=pop, n_generations=gens,
                        crossover_prob=cx, mutation_prob=mut)
            val_result = evaluate_router(ga["best"], val, thresholds, val_ref)
            row = {}
            row["part"] = part
            row["pop_size"] = pop
            row["n_generations"] = gens
            row["crossover_prob"] = cx
            row["mutation_prob"] = mut
            row["seed"] = seed
            row["n_evals"] = ga["n_evals"]
            row["runtime_s"] = ga["runtime"]
            row["best_train_fitness"] = ga["best_train_fitness"]
            row["val_fitness"] = val_result["fitness"]
            row["val_meets_floor"] = val_result["violation"] == 0
            rows.append(row)
        print(f"done: {part}, {setting_name(pop, gens, cx, mut)}")

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(config.RESULTS_DIR, "param_tuning.csv"), index=False)

    print()
    print(tuning_table(results))


def tuning_table(results):
    """Markdown table with one line per setting. Also used by analyze_results.py."""
    chosen = results[(results["pop_size"] == config.POP_SIZE)
                     & (results["n_generations"] == config.N_GENERATIONS)
                     & (results["crossover_prob"] == config.CROSSOVER_PROB)
                     & (results["mutation_prob"] == config.MUTATION_PROB)]
    # the chosen setting is in both parts, so only keep it once
    chosen = chosen[chosen["part"] == "budget split"]

    lines = ["| Part | Population x generations | Crossover prob | Mutation prob | Evaluations "
             "| Best train fitness, mean (median) | Validation fitness, mean (median) "
             "| Runs meeting val floor | p-value vs ours | A12 vs ours |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    groups = results.groupby(["part", "pop_size", "n_generations", "crossover_prob", "mutation_prob"], sort=False)
    for key, r in groups:
        part, pop, gens, cx, mut = key
        if pop == config.POP_SIZE and gens == config.N_GENERATIONS and cx == config.CROSSOVER_PROB \
                and mut == config.MUTATION_PROB:
            p_text = "(ours)"
            a12_text = "-"
        else:
            result = compare(list(r["best_train_fitness"]), list(chosen["best_train_fitness"]))
            p_text = f"{result['p_value']:.3f}"
            a12_text = f"{result['a12']:.2f}"
        lines.append(f"| {part} | {pop} x {gens} | {cx} | {mut} | {int(r['n_evals'].mean())} "
                     f"| {r['best_train_fitness'].mean():.3f} ({r['best_train_fitness'].median():.3f}) "
                     f"| {r['val_fitness'].mean():.3f} ({r['val_fitness'].median():.3f}) "
                     f"| {int(r['val_meets_floor'].sum())}/{len(r)} | {p_text} | {a12_text} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
