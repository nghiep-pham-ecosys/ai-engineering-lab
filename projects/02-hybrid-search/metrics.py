"""Recall, nDCG, the paired bootstrap and the Wilson interval, as eval/README.md defines them. Stdlib only."""

import math
import random
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from statistics import NormalDist

RESAMPLES = 10_000
SEED = 20261228


class UndefinedScore(ValueError):
    """The claim has no relevant sentence, so recall and nDCG divide by zero. Leave the claim out."""


@dataclass(frozen=True)
class Estimate:
    mean: float
    low: float
    high: float


def _hits(ranked: Sequence[str], relevant: Set[str], k: int) -> list[int]:
    """The ranks (from 1) of the relevant sentences in the first `k` results."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if not relevant:
        raise UndefinedScore("no relevant sentence")
    if len(set(ranked)) != len(ranked):
        raise ValueError("a sentence is in the results twice")
    return [rank for rank, sentence in enumerate(ranked[:k], 1) if sentence in relevant]


def recall_at(k: int, ranked: Sequence[str], relevant: Set[str]) -> float:
    """The share of all relevant sentences that is in the first `k` results."""
    return len(_hits(ranked, relevant, k)) / len(relevant)


def ndcg_at(k: int, ranked: Sequence[str], relevant: Set[str]) -> float:
    """Gain 1 for a relevant sentence, discount 1 / log2(rank + 1), divided by the best possible order."""
    gain = math.fsum(1 / math.log2(rank + 1) for rank in _hits(ranked, relevant, k))
    best = math.fsum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return gain / best


def percentile_95(values: Sequence[float]) -> tuple[float, float]:
    """The 2.5th and 97.5th percentile without interpolation.

    With `n` sorted values and `cut = floor(0.025 n)`, they are the values at positions `cut` and `n - 1 - cut`, counted
    from 0. So `cut` values are left out on each side: 250 of 10,000.
    """
    ordered = sorted(values)
    cut = len(ordered) * 25 // 1000
    return ordered[cut], ordered[len(ordered) - 1 - cut]


def bootstrap_mean(values: Sequence[float], *, resamples: int = RESAMPLES, seed: int = SEED) -> Estimate:
    """The mean of `values`, one per claim, and its 95% interval over resampled claims.

    Python promises the same `random()` numbers for a seed in every version, but not the same `choices()`. `fsum`
    gives the same sum in every version and order.
    """
    n = len(values)
    if n == 0:
        raise ValueError("no values")
    draw = random.Random(seed).random
    means = [math.fsum([values[int(draw() * n)] for _ in range(n)]) / n for _ in range(resamples)]
    return Estimate(math.fsum(values) / n, *percentile_95(means))


def paired_gain(
    system: Mapping[str, float], baseline: Mapping[str, float], *, resamples: int = RESAMPLES, seed: int = SEED
) -> Estimate:
    """The mean of system minus baseline. Both map a claim id to a score; one draw takes both scores of a claim."""
    if system.keys() != baseline.keys():
        raise ValueError("the two systems do not have scores for the same claims")
    # In a fixed order, so the interval does not depend on the order of the input.
    return bootstrap_mean([system[c] - baseline[c] for c in sorted(system)], resamples=resamples, seed=seed)


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """The 95% Wilson score interval of a share."""
    if not 0 <= successes <= total or total == 0:
        raise ValueError("need 0 <= successes <= total and total > 0")
    z = NormalDist().inv_cdf(0.975)
    share = successes / total
    scale = 1 + z * z / total
    centre = (share + z * z / (2 * total)) / scale
    half = z / scale * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    return max(0.0, centre - half), min(1.0, centre + half)
