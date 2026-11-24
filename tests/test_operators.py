import numpy as np

import config
from routing.operators import MiddleCrossover, OneRuleMutation, RouterSampling
from routing.policy import N_GENES, gene_bounds


def test_sampling_stays_in_bounds():
    low, high = gene_bounds()
    X = RouterSampling()._do(None, 500, random_state=np.random.default_rng(0))
    assert X.shape == (500, N_GENES)
    assert np.all(X >= low) and np.all(X <= high)


def test_crossover_cuts_between_the_two_halves():
    cut = (config.N_RULES // 2) * config.GENES_PER_RULE
    a = np.zeros(N_GENES, dtype=int)
    b = np.ones(N_GENES, dtype=int)
    X = np.array([[a], [b]])  # 2 parents, 1 mating
    children = MiddleCrossover()._do(None, X, random_state=np.random.default_rng(0))
    assert list(children[0, 0]) == [0] * cut + [1] * (N_GENES - cut)
    assert list(children[1, 0]) == [1] * cut + [0] * (N_GENES - cut)


def test_mutation_changes_one_gene_and_stays_valid():
    low, high = gene_bounds()
    rng = np.random.default_rng(1)
    X = RouterSampling()._do(None, 300, random_state=rng)
    Y = OneRuleMutation()._do(None, X, random_state=rng)
    changed = (X != Y).sum(axis=1)
    assert np.all(changed == 1)
    assert np.all(Y >= low) and np.all(Y <= high)
