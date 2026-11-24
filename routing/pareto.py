"""Pareto front and hypervolume for the two objective version (cost and pass rate)."""
import numpy as np
from pymoo.indicators.hv import HV

import config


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


def cheapest_above(results, floor):
    """Cheapest router whose pass rate is at least floor (None if there isn't one)."""
    best = None
    for r in results:
        if r["pass_rate"] >= floor:
            if best is None or r["cost"] < best["cost"]:
                best = r
    return best
