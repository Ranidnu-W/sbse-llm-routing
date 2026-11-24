"""Custom GA operators for our router chromosome, written as pymoo operators.

pymoo runs the GA loop (tournament selection, survival, keeping the best), we
only tell it how to make random routers, how to cross two of them and how to
mutate one. All three always give back a valid router.
"""
import numpy as np
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.sampling import Sampling

import config
from routing.policy import gene_bounds


class RouterSampling(Sampling):
    """Random routers for the first population."""

    def _do(self, problem, n_samples, *args, random_state=None, **kwargs):
        low, high = gene_bounds()
        return random_state.integers(low, high + 1, size=(n_samples, len(low)))


class MiddleCrossover(Crossover):
    """One point crossover that cuts the rule list in the middle.

    Child 1 gets the first half of the rules from parent A and the rest
    (second half plus default model) from parent B. Child 2 is the opposite.
    The cut is always between two whole rules, so a rule is never broken up.
    """

    def __init__(self, prob=0.9):
        super().__init__(n_parents=2, n_offsprings=2, prob=prob)

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        # X has shape (2 parents, number of matings, number of genes)
        cut = (config.N_RULES // 2) * config.GENES_PER_RULE
        parent_a = X[0]
        parent_b = X[1]

        children = np.copy(X)
        children[0, :, cut:] = parent_b[:, cut:]
        children[1, :, cut:] = parent_a[:, cut:]
        return children


class OneRuleMutation(Mutation):
    """Changes one part of one rule to a different random value.

    We pick one of the rules (or the default model) and then one of its
    genes (feature, comparison, threshold or model) and give it a new value.
    """

    def __init__(self, prob=1.0):
        super().__init__(prob=prob)

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        low, high = gene_bounds()
        X = np.copy(X).astype(int)

        for i in range(len(X)):
            r = random_state.integers(0, config.N_RULES + 1)
            if r == config.N_RULES:
                gene = len(low) - 1  # the default model
            else:
                gene = r * config.GENES_PER_RULE + random_state.integers(0, config.GENES_PER_RULE)

            if high[gene] == low[gene]:
                continue
            # keep drawing until the value actually changes
            new_value = X[i, gene]
            while new_value == X[i, gene]:
                new_value = random_state.integers(low[gene], high[gene] + 1)
            X[i, gene] = new_value

        return X
