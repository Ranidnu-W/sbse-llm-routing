"""Pareto front and hypervolume for the two objective version (cost and pass rate)."""
import numpy as np
from pymoo.indicators.hv import HV

import config
from routing.fitness import fitness_from_metrics


def pareto_front(results):
    """Routers that no other router beats on both cost and pass rate.

    results is a list of dicts from evaluate_router. If two routers have the
    same cost and pass rate only one of them is kept. Sorted from cheapest to
    most expensive.
    """
    order = sorted(range(len(results)), key=lambda i: (results[i]["cost"], -results[i]["pass_rate"]))
    front = []
    best_pass = -1
    for i in order:
        if results[i]["pass_rate"] > best_pass:
            front.append(results[i])
            best_pass = results[i]["pass_rate"]
    return front


def hypervolume(results, reference):
    """Area dominated by the routers, up to the reference point in config.py. Higher is better.

    Cost is divided by the best single model's cost so 1.0 means as expensive as GPT-5.
    """
    points = []
    for r in results:
        points.append([r["cost"] / reference.cost, -r["pass_rate"]])
    indicator = HV(ref_point=np.array([config.HV_REF_COST, -config.HV_REF_PASS]))
    return float(indicator(np.array(points)))


def best_by_fitness(results, reference):
    """The router with the lowest fitness, using the same fitness function as the GA.

    This is how we pick one router from a front to actually use. With the
    search reference (floor plus margin) it follows the same rule as the GA.
    """
    best = None
    best_fitness = float("inf")
    for r in results:
        fitness = fitness_from_metrics(r["pass_rate"], r["cost"], reference)
        if fitness < best_fitness:
            best_fitness = fitness
            best = r
    return best
