"""Statistics used to compare the GA and random search over many runs."""
import numpy as np
from scipy.stats import mannwhitneyu


def a12(x, y):
    """Vargha-Delaney A12 effect size.

    Chance that a random value from x is bigger than a random value from y
    (ties count as half). 0.5 means no difference. The usual cutoffs are
    0.56 small, 0.64 medium, 0.71 large (same for 1 - A12 the other way).
    """
    greater = 0
    ties = 0
    for a in x:
        for b in y:
            if a > b:
                greater += 1
            elif a == b:
                ties += 1
    return (greater + 0.5 * ties) / (len(x) * len(y))


def effect_label(value):
    distance = abs(value - 0.5)
    if distance < 0.06:
        return "negligible"
    if distance < 0.14:
        return "small"
    if distance < 0.21:
        return "medium"
    return "large"


def compare(x, y):
    """Mann-Whitney U test (Wilcoxon rank-sum, two sided) plus A12 for two lists of run results."""
    # if every value in both lists is the same there is nothing to test
    if len(set(x) | set(y)) == 1:
        p_value = 1.0
    else:
        p_value = mannwhitneyu(x, y, alternative="two-sided").pvalue
    effect = a12(x, y)
    return {"p_value": float(p_value), "a12": effect, "effect": effect_label(effect)}


def bootstrap_difference(values_a, values_b, n_boot=2000, seed=0):
    """95% bootstrap interval for mean(values_a - values_b) over the same problems.

    values_a and values_b are per-problem numbers (cost or pass/fail) for two
    routers on the same test problems, so we resample problems.
    """
    rng = np.random.default_rng(seed)
    diff = np.array(values_a) - np.array(values_b)
    means = []
    for k in range(n_boot):
        sample = rng.integers(0, len(diff), size=len(diff))
        means.append(diff[sample].mean())
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)
