"""Statistics and retrieval metrics for a lab report.

**Why the lab reports intervals and paired tests, not only means.**  A live
trace is a convenience sample of turns, not a benchmark: a 3-point difference
in overflow rate or a 200-token difference in mean context is a number, not a
finding, until the report says how much of it survives resampling the same
events.  The two questions a paper asks — *how uncertain is this estimate* and
*is the difference between these two policies real* — are answered by a
percentile bootstrap over events and a paired test over the same events.

**Paired, because every policy row replays the same recorded events.**  Two rows
of the report differ in the policy, not the sample; pairing each event with
itself removes the between-event variance that makes an unpaired comparison of
token sizes wildly conservative.  For a continuous measure the test is a
sign-flip permutation test (exact up to 16 events, Monte Carlo beyond); for a
binary one it is an exact McNemar test on the discordant pairs.

**Deterministic.**  Every resampling procedure takes a seed and the report
records it, so the same trace and configuration produce byte-identical
intervals and p-values.

The retrieval metrics are the standard IR definitions with binary relevance:
Recall@k, MRR and nDCG@k over a ranked id list.  A stage that ranked nothing
scores zero rather than being dropped, because a recall that found nothing is a
miss, not a missing observation.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

#: The cut-offs `ranking_metrics` reports unless a caller asks for others.
RANK_CUTOFFS: tuple[int, ...] = (1, 3, 5, 10)


def mean(values: Sequence[float]) -> float:
    """The arithmetic mean; `0.0` for no values."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def percentile(values: Sequence[float], fraction: float) -> float:
    """The nearest-rank percentile of *values*; `0.0` for no values.

    The same definition `slife2.lab.replay.stats` uses for its p50/p90, kept
    here for the interval endpoints: a percentile of a finite sample is a
    sample value, not an interpolation between two of them.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def bootstrap_interval(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 1000,
    seed: int = 0,
    statistic: Callable[[Sequence[float]], float] = mean,
) -> list[float] | None:
    """A percentile-bootstrap confidence interval for *statistic*.

    Resamples *values* with replacement, the same number of events each time,
    and answers `[low, high]` from the resampled statistic's distribution.
    `None` when there is nothing to resample — an interval around no
    observations would be a claim the report cannot make.
    """
    count = len(values)
    if count == 0:
        return None
    if count == 1:
        only = round(float(statistic(values)), 4)
        return [only, only]
    rng = random.Random(seed)
    drawn = [
        statistic([values[rng.randrange(count)] for _ in range(count)])
        for _ in range(resamples)
    ]
    alpha = 1.0 - confidence
    low = percentile(drawn, alpha / 2)
    high = percentile(drawn, 1 - alpha / 2)
    return [round(low, 4), round(high, 4)]


def _sign_flip(deltas: Sequence[float], *, seed: int = 0) -> float:
    """The mean of *deltas* under random sign flips and its two-sided p-value."""
    count = len(deltas)
    if count == 0:
        return 1.0
    observed = abs(sum(deltas) / count)
    if observed == 0.0:
        return 1.0
    if count <= 16:
        total = 1 << count
        hits = 0
        for mask in range(total):
            flipped = sum(
                -delta if (mask >> index) & 1 else delta
                for index, delta in enumerate(deltas)
            )
            if abs(flipped / count) >= observed - 1e-12:
                hits += 1
        return round(hits / total, 6)
    rng = random.Random(seed)
    hits = 0
    samples = 2000
    for _ in range(samples):
        flipped = sum(-delta if rng.random() < 0.5 else delta for delta in deltas)
        if abs(flipped / count) >= observed - 1e-12:
            hits += 1
    return round((hits + 1) / (samples + 1), 6)


def paired_continuous(
    a: Sequence[float | None],
    b: Sequence[float | None],
    *,
    confidence: float = 0.95,
    resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired comparison of two continuous series, aligned by position.

    Pairs where either side is `None` are dropped; the remaining differences
    `a - b` feed a percentile bootstrap interval for the mean difference and a
    sign-flip permutation test for whether that difference could be zero.
    """
    diffs = [
        float(left) - float(right)
        for left, right in zip(a, b, strict=True)
        if left is not None and right is not None
    ]
    if not diffs:
        return {"events": 0}
    return {
        "events": len(diffs),
        "a_mean": round(mean([float(x) for x in a if x is not None]), 4),
        "b_mean": round(mean([float(x) for x in b if x is not None]), 4),
        "mean_diff": round(mean(diffs), 4),
        "ci": bootstrap_interval(
            diffs, confidence=confidence, resamples=resamples, seed=seed
        ),
        "p_value": _sign_flip(diffs, seed=seed),
    }


def paired_binary(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    """Paired comparison of two success/overflow series: exact McNemar.

    `a_only` counts pairs where only `a` is true, `b_only` the reverse; the
    two-sided p-value is the exact binomial tail on the discordant pairs.
    """
    pairs = list(zip(a, b, strict=True))
    if not pairs:
        return {"events": 0}
    a_only = sum(1 for left, right in pairs if left and not right)
    b_only = sum(1 for left, right in pairs if right and not left)
    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, index) for index in range(min(a_only, b_only) + 1)
        )
        p_value = min(1.0, 2.0 * tail * (0.5**discordant))
    return {
        "events": len(pairs),
        "a_rate": round(sum(1 for left, _ in pairs if left) / len(pairs), 4),
        "b_rate": round(sum(1 for right in pairs if right) / len(pairs), 4),
        "a_only": a_only,
        "b_only": b_only,
        "p_value": round(p_value, 6),
    }


def _dedupe(ranked: Sequence[int]) -> list[int]:
    return list(dict.fromkeys(int(turn_id) for turn_id in ranked))


def recall_at(ranked: Sequence[int], relevant: Sequence[int], k: int) -> float:
    """Fraction of *relevant* turns present in the first *k* ranked turns."""
    wanted = set(relevant)
    if not wanted:
        return 0.0
    return len(set(_dedupe(ranked)[:k]) & wanted) / len(wanted)


def mrr(ranked: Sequence[int], relevant: Sequence[int]) -> float:
    """Reciprocal rank of the first relevant turn in *ranked*; `0.0` if none."""
    wanted = set(relevant)
    for position, turn_id in enumerate(_dedupe(ranked), start=1):
        if turn_id in wanted:
            return 1.0 / position
    return 0.0


def ndcg_at(ranked: Sequence[int], relevant: Sequence[int], k: int) -> float:
    """nDCG@k with binary gains over *ranked* and *relevant*."""
    wanted = set(relevant)
    if not wanted:
        return 0.0
    ordered = _dedupe(ranked)[:k]
    dcg = sum(
        1.0 / math.log2(position + 2)
        for position, turn_id in enumerate(ordered)
        if turn_id in wanted
    )
    ideal = sum(
        1.0 / math.log2(position + 2) for position in range(min(len(wanted), k))
    )
    return dcg / ideal if ideal else 0.0


def ranking_metrics(
    ranked: Sequence[int],
    relevant: Sequence[int],
    *,
    cutoffs: Sequence[int] = RANK_CUTOFFS,
) -> dict[str, Any]:
    """Recall@k, MRR and nDCG@k for one ranked list."""
    return {
        "recall_at": {
            str(k): round(recall_at(ranked, relevant, k), 4) for k in cutoffs
        },
        "ndcg_at": {str(k): round(ndcg_at(ranked, relevant, k), 4) for k in cutoffs},
        "mrr": round(mrr(ranked, relevant), 4),
    }


def aggregate_ranking(
    ranked: Sequence[Sequence[int]],
    relevant: Sequence[Sequence[int]],
    *,
    cutoffs: Sequence[int] = RANK_CUTOFFS,
) -> dict[str, Any]:
    """Mean ranking metrics over several (ranked, relevant) observations."""
    events = len(ranked)
    if events == 0:
        return {"events": 0}
    per_event = [
        ranking_metrics(order, wanted, cutoffs=cutoffs)
        for order, wanted in zip(ranked, relevant, strict=True)
    ]
    return {
        "events": events,
        "recall_at": {
            str(k): round(mean([row["recall_at"][str(k)] for row in per_event]), 4)
            for k in cutoffs
        },
        "ndcg_at": {
            str(k): round(mean([row["ndcg_at"][str(k)] for row in per_event]), 4)
            for k in cutoffs
        },
        "mrr": round(mean([row["mrr"] for row in per_event]), 4),
    }
