"""Live demo: runs one GA search and one random search and prints the progress.

This is the same search as run_experiments.py (with the safety margin), but
for a single seed, so it finishes in a few seconds. It prints the best router
after every generation, then compares with random search at the same number
of evaluations, and at the end measures the best router on the test problems.

    python demo_search.py              (seed 4, the run that found the final router)
    python demo_search.py --seed 7 --delay 0

Seed 4 is the default because it is the GA run whose router is shown as the
final router in results/summary.md, so the demo ends on the same rules.
"""
import argparse
import time

from pymoo.core.callback import Callback

import config
from routing.data import load_problems, make_splits
from routing.fitness import Reference, best_single_model, evaluate_router
from routing.policy import describe, make_thresholds
from routing.search import run_ga, run_random_search


class PrintProgress(Callback):
    """Prints one line per generation with the best router found so far."""

    def __init__(self, train, thresholds, reference, delay):
        super().__init__()
        self.train = train
        self.thresholds = thresholds
        self.reference = reference
        self.delay = delay

    def notify(self, algorithm):
        best = algorithm.opt[0]
        result = evaluate_router(best.X.astype(int), self.train, self.thresholds, self.reference)
        fitness_values = algorithm.pop.get("F")[:, 0]
        print(f"{algorithm.n_gen:4d} {algorithm.evaluator.n_eval:6d}   {result['fitness']:.3f}"
              f"     {fitness_values.mean():7.3f}   {result['pass_rate']:.4f}"
              f"     {result['cost'] / self.reference.cost:.3f}")
        time.sleep(self.delay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--delay", type=float, default=0.1, help="pause after each generation (seconds), so it can be followed live")
    args = parser.parse_args()

    train, val, test = make_splits(load_problems())
    best = best_single_model(train)
    search_ref = Reference(train, best, config.SAFETY_MARGIN)
    test_ref = Reference(test, best)
    thresholds = make_thresholds(train.features)

    print(f"Training problems: {train.n}, test problems: {test.n}")
    print(f"Best single model on train: {config.MODEL_NAMES[best]} (pass rate {search_ref.pass_rate:.3f})")
    print(f"Search floor: {search_ref.floor:.4f} (real floor {search_ref.floor - config.SAFETY_MARGIN:.3f} "
          f"plus margin {config.SAFETY_MARGIN})")
    print(f"GA: population {config.POP_SIZE}, {config.N_GENERATIONS} generations, seed {args.seed}")
    print()
    print("best fit = cost vs GPT-5 + 100 x how far the pass rate is under the search floor")
    print(" gen  evals   best fit  pop mean   pass rate  cost vs GPT-5")

    start = time.time()
    ga = run_ga(train, thresholds, search_ref, args.seed,
                callback=PrintProgress(train, thresholds, search_ref, args.delay))
    print(f"\nGA done: {ga['n_evals']} evaluations in {time.time() - start:.1f} s (including the pauses)")

    rs = run_random_search(train, thresholds, search_ref, args.seed, ga["n_evals"])
    print("\nBest train fitness so far (lower is better)")
    print(" evals      GA   Random search")
    for k in [100, 500, 1000, 2000]:
        if k <= ga["n_evals"]:
            print(f"{k:6d}   {ga['curve'][k - 1]:.3f}   {rs['curve'][k - 1]:.3f}")

    print("\nBest GA router:")
    print(describe(ga["best"], thresholds))

    print("\nOn the test problems (never used in the search):")
    print(f"  {'':15s} pass rate  cost vs GPT-5  meets floor ({test_ref.floor:.3f})")
    for name, genes in [("GA", ga["best"]), ("Random search", rs["best"])]:
        result = evaluate_router(genes, test, thresholds, test_ref)
        if result["violation"] == 0:
            meets = "yes"
        else:
            meets = "no"
        print(f"  {name:15s} {result['pass_rate']:.3f}      {result['cost'] / test_ref.cost:.3f}         {meets}")
    print(f"  {'always GPT-5':15s} {test_ref.pass_rate:.3f}      1.000         yes")


if __name__ == "__main__":
    main()
