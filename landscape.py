"""A simple look at the fitness landscape on the training set.

1. Random routers: how many meet the search floor (floor + safety margin) and
   how many get a big penalty (fitness above 2).
2. Neighbours of the best router of each GA run (margin runs in runs.csv):
   we change one gene to every other value it can take and count how often
   the fitness stays the same (neutral), gets better or gets worse.
3. How many different routers the 30 GA runs end on, and their fitness range.

Run run_experiments.py first. Writes results/landscape_random.csv (fitness of the
random routers) and results/landscape.csv (the neighbours) and prints a summary.
"""
import os

import numpy as np
import pandas as pd

import config
from routing.data import load_problems, make_splits
from routing.fitness import Reference, best_single_model, evaluate_router
from routing.policy import gene_bounds, make_thresholds, random_router

N_RANDOM = 10000
LANDSCAPE_SEED = 0


def main():
    df = load_problems()
    train, val, test = make_splits(df)
    best = best_single_model(train)
    thresholds = make_thresholds(train.features)
    search_ref = Reference(train, best, config.SAFETY_MARGIN)

    # 1. random routers
    rng = np.random.default_rng(LANDSCAPE_SEED)
    fitness = []
    meets_floor = []
    for k in range(N_RANDOM):
        result = evaluate_router(random_router(rng), train, thresholds, search_ref)
        fitness.append(result["fitness"])
        meets_floor.append(result["violation"] == 0)
    fitness = np.array(fitness)
    feasible = sum(meets_floor)
    random_df = pd.DataFrame({"fitness": fitness, "meets_floor": meets_floor})
    random_df.to_csv(os.path.join(config.RESULTS_DIR, "landscape_random.csv"), index=False)
    print(f"random routers on train ({N_RANDOM}, search floor {search_ref.floor:.3f}):")
    print(f"  meet the floor: {feasible / N_RANDOM:.1%}")
    print(f"  fitness above 2 (big penalty): {(fitness > 2).mean():.1%}")
    print(f"  median fitness: {np.median(fitness):.3f}")

    # 2. one gene neighbours of the GA bests
    runs = pd.read_csv(os.path.join(config.RESULTS_DIR, "runs.csv"))
    ga = runs[(runs["method"] == "GA") & (runs["margin"] == config.SAFETY_MARGIN)]
    low, high = gene_bounds()
    rows = []
    for k in range(len(ga)):
        r = ga.iloc[k]
        genes = np.array([int(g) for g in r["router_genes"].split()])
        start = evaluate_router(genes, train, thresholds, search_ref)["fitness"]
        for gene in range(len(genes)):
            for value in range(low[gene], high[gene] + 1):
                if value == genes[gene]:
                    continue
                neighbour = genes.copy()
                neighbour[gene] = value
                f = evaluate_router(neighbour, train, thresholds, search_ref)["fitness"]
                if abs(f - start) < 1e-12:
                    change = "neutral"
                elif f < start:
                    change = "better"
                else:
                    change = "worse"
                rows.append({"seed": int(r["seed"]), "gene": gene, "value": value,
                             "start_fitness": start, "fitness": f, "change": change})
    neighbours = pd.DataFrame(rows)
    neighbours.to_csv(os.path.join(config.RESULTS_DIR, "landscape.csv"), index=False)

    shares = neighbours["change"].value_counts(normalize=True)
    print(f"\none gene neighbours of the {len(ga)} GA bests ({len(neighbours)} neighbours):")
    for change in ["neutral", "better", "worse"]:
        print(f"  {change}: {shares.get(change, 0):.1%}")

    # 3. where the runs end
    print(f"\ndifferent final routers: {ga['router_genes'].nunique()} out of {len(ga)}")
    print(f"best train fitness range: {ga['best_train_fitness'].min():.3f} to {ga['best_train_fitness'].max():.3f}")


if __name__ == "__main__":
    main()
