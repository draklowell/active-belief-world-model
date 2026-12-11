from math import comb

import numpy as np

CONFIDENCE_LEVEL = 0.95


def cluster_bootstrap_interval(
    values: np.ndarray, clusters: np.ndarray, resamples: int, seed: int
) -> dict[str, float]:
    """Estimate a mean and its percentile bootstrap interval, resampling whole clusters.

    Each resample draws clusters with replacement and averages every value they contain, so
    correlated items of one trajectory move together.

    Args:
        values: Item values, such as scores or paired score differences.
        clusters: Cluster label of each value, such as its trajectory identifier.
        resamples: Number of bootstrap resamples.
        seed: Seed of the resampling generator.

    Returns:
        Mapping with `n`, `clusters`, `mean`, `ci_low` and `ci_high`; all zero for no values.
    """
    if values.size == 0:
        return {"n": 0, "clusters": 0, "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    labels, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(seed).integers(0, labels.size, size=(resamples, labels.size))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    tail = (1 - CONFIDENCE_LEVEL) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return {
        "n": int(values.size),
        "clusters": int(labels.size),
        "mean": float(values.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def exact_sign_test(differences: np.ndarray) -> dict[str, float]:
    """Run a two-sided exact sign test on the discordant items of a paired comparison.

    Args:
        differences: Paired differences; zeros are ties and are left out.

    Returns:
        Mapping with the counts of `positive` and `negative` differences and the two-sided
        `p_value`, which is 1 when no item is discordant.
    """
    positive = int((differences > 0).sum())
    negative = int((differences < 0).sum())
    discordant = positive + negative
    tail = sum(comb(discordant, k) for k in range(min(positive, negative) + 1)) / 2**discordant
    return {"positive": positive, "negative": negative, "p_value": min(1.0, 2 * tail)}
