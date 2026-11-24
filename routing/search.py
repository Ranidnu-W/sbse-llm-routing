"""The two search methods, a genetic algorithm (pymoo) and random search.

Both search on the training set and both use the same fitness function and the
same number of fitness evaluations, so the comparison is fair.
"""
import time

import numpy as np
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.problem import Problem
from pymoo.optimize import minimize

import config
from routing.fitness import evaluate_router
from routing.operators import MiddleCrossover, OneRuleMutation, RouterSampling
from routing.policy import N_GENES, gene_bounds, random_router


class RoutingProblem(Problem):
    """The pymoo problem, which is finding the router with the lowest fitness on a split.

    It also keeps a log of every evaluation so we can draw convergence curves
    and count evaluations ourselves.
    """

    def __init__(self, split, thresholds, reference):
        low, high = gene_bounds()
        super().__init__(n_var=N_GENES, n_obj=1, xl=low, xu=high, vtype=int)
        self.split = split
        self.thresholds = thresholds
        self.reference = reference
        self.log = []

    def _evaluate(self, X, out, *args, **kwargs):
        fitness_values = []
        for genes in X.astype(int):
            result = evaluate_router(genes, self.split, self.thresholds, self.reference)
            self.log.append(result)
            fitness_values.append(result["fitness"])
        out["F"] = np.array(fitness_values).reshape(-1, 1)


def best_so_far(log):
    """Best (lowest) fitness seen after each evaluation."""
    curve = []
    best = float("inf")
    for result in log:
        best = min(best, result["fitness"])
        curve.append(best)
    return curve


def run_ga(train, thresholds, reference, seed):
    problem = RoutingProblem(train, thresholds, reference)
    algorithm = GA(
        pop_size=config.POP_SIZE,
        sampling=RouterSampling(),
        crossover=MiddleCrossover(prob=config.CROSSOVER_PROB),
        mutation=OneRuleMutation(prob=config.MUTATION_PROB),
        eliminate_duplicates=True,
    )

    start = time.time()
    res = minimize(problem, algorithm, ("n_gen", config.N_GENERATIONS), seed=seed, verbose=False)
    runtime = time.time() - start

    # final population sorted from best to worst training fitness
    X = res.pop.get("X").astype(int)
    F = res.pop.get("F")[:, 0]
    order = np.argsort(F)
    candidates = []
    for i in order[:config.TOP_K]:
        candidates.append(X[i])

    output = {}
    output["candidates"] = candidates
    output["best_train_fitness"] = float(F[order[0]])
    output["curve"] = best_so_far(problem.log)
    output["log"] = problem.log
    output["n_evals"] = len(problem.log)
    output["runtime"] = runtime
    return output


def run_random_search(train, thresholds, reference, seed, n_evals):
    """Draws n_evals random routers and keeps the best ones."""
    rng = np.random.default_rng(seed)
    log = []
    routers = []
    fitness_values = []

    start = time.time()
    for k in range(n_evals):
        genes = random_router(rng)
        result = evaluate_router(genes, train, thresholds, reference)
        log.append(result)
        routers.append(genes)
        fitness_values.append(result["fitness"])
    runtime = time.time() - start

    # best TOP_K different routers
    order = np.argsort(fitness_values)
    candidates = []
    seen = set()
    for i in order:
        key = tuple(routers[i])
        if key in seen:
            continue
        seen.add(key)
        candidates.append(routers[i])
        if len(candidates) == config.TOP_K:
            break

    output = {}
    output["candidates"] = candidates
    output["best_train_fitness"] = float(fitness_values[order[0]])
    output["curve"] = best_so_far(log)
    output["log"] = log
    output["n_evals"] = n_evals
    output["runtime"] = runtime
    return output


def pick_on_validation(candidates, val, thresholds, val_reference):
    """Out of the candidates from a search run, returns the one with the best validation fitness."""
    best_genes = None
    best_fitness = float("inf")
    for genes in candidates:
        result = evaluate_router(genes, val, thresholds, val_reference)
        if result["fitness"] < best_fitness:
            best_fitness = result["fitness"]
            best_genes = genes
    return best_genes
