"""The two search methods, a genetic algorithm (pymoo) and random search.

Both search on the training set and both use the same fitness function and the
same number of fitness evaluations, so the comparison is fair. Each run gives
back the router with the best training fitness it found.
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

    output = {}
    output["best"] = res.X.astype(int)
    output["best_train_fitness"] = float(res.F[0])
    output["curve"] = best_so_far(problem.log)
    output["log"] = problem.log
    output["n_evals"] = len(problem.log)
    output["runtime"] = runtime
    return output


def run_random_search(train, thresholds, reference, seed, n_evals):
    """Draws n_evals random routers and keeps the best one."""
    rng = np.random.default_rng(seed)
    log = []
    best = None
    best_fitness = float("inf")

    start = time.time()
    for k in range(n_evals):
        genes = random_router(rng)
        result = evaluate_router(genes, train, thresholds, reference)
        log.append(result)
        if result["fitness"] < best_fitness:
            best_fitness = result["fitness"]
            best = genes
    runtime = time.time() - start

    output = {}
    output["best"] = best
    output["best_train_fitness"] = float(best_fitness)
    output["curve"] = best_so_far(log)
    output["log"] = log
    output["n_evals"] = n_evals
    output["runtime"] = runtime
    return output

