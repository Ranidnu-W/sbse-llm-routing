"""The search methods: a genetic algorithm (pymoo), random search and NSGA-II (pymoo).

All of them search on the training set with the same number of evaluations,
so the comparisons are fair. The GA and random search use the fitness function
and give back the router with the best training fitness. NSGA-II uses two
objectives (cost and pass rate) instead, see run_nsga2.
"""
import time

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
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


class TwoObjectiveProblem(Problem):
    """Same routers, but with two objectives instead of one fitness value.

    Objective 1 is the cost relative to the best single model (minimize).
    Objective 2 is minus the pass rate (pymoo minimizes, so this maximizes the
    pass rate). There is no floor and no penalty here.
    """

    def __init__(self, split, thresholds, reference):
        low, high = gene_bounds()
        super().__init__(n_var=N_GENES, n_obj=2, xl=low, xu=high, vtype=int)
        self.split = split
        self.thresholds = thresholds
        self.reference = reference
        self.log = []

    def _evaluate(self, X, out, *args, **kwargs):
        objectives = []
        for genes in X.astype(int):
            result = evaluate_router(genes, self.split, self.thresholds, self.reference)
            self.log.append(result)
            objectives.append([result["cost"] / self.reference.cost, -result["pass_rate"]])
        out["F"] = np.array(objectives)


def best_so_far(log):
    """Best (lowest) fitness seen after each evaluation."""
    curve = []
    best = float("inf")
    for result in log:
        best = min(best, result["fitness"])
        curve.append(best)
    return curve


def run_ga(train, thresholds, reference, seed, callback=None, pop_size=None, n_generations=None,
           crossover_prob=None, mutation_prob=None):
    """callback is an optional pymoo Callback that is called after every generation (used by demo_search.py).

    The GA settings come from config.py unless they are given here (only tune_params.py does that).
    """
    if pop_size is None:
        pop_size = config.POP_SIZE
    if n_generations is None:
        n_generations = config.N_GENERATIONS
    if crossover_prob is None:
        crossover_prob = config.CROSSOVER_PROB
    if mutation_prob is None:
        mutation_prob = config.MUTATION_PROB

    problem = RoutingProblem(train, thresholds, reference)
    algorithm = GA(
        pop_size=pop_size,
        sampling=RouterSampling(),
        crossover=MiddleCrossover(prob=crossover_prob),
        mutation=OneRuleMutation(prob=mutation_prob),
        eliminate_duplicates=True,
    )

    start = time.time()
    # pymoo calls the callback without checking it, so only pass it when there is one
    if callback is None:
        res = minimize(problem, algorithm, ("n_gen", n_generations), seed=seed, verbose=False)
    else:
        res = minimize(problem, algorithm, ("n_gen", n_generations), seed=seed, verbose=False,
                       callback=callback)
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



def run_nsga2(train, thresholds, reference, seed):
    """NSGA-II with the same operators and budget as the GA.

    Gives back the log of every router it evaluated. The Pareto front is taken
    from the log (see routing/pareto.py), the same way as for random search.
    """
    problem = TwoObjectiveProblem(train, thresholds, reference)
    algorithm = NSGA2(
        pop_size=config.POP_SIZE,
        sampling=RouterSampling(),
        crossover=MiddleCrossover(prob=config.CROSSOVER_PROB),
        mutation=OneRuleMutation(prob=config.MUTATION_PROB),
        eliminate_duplicates=True,
    )

    start = time.time()
    minimize(problem, algorithm, ("n_gen", config.N_GENERATIONS), seed=seed, verbose=False)
    runtime = time.time() - start

    output = {}
    output["log"] = problem.log
    output["n_evals"] = len(problem.log)
    output["runtime"] = runtime
    return output
