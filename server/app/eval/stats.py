from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class PairedDiffResult:
    n: int
    n_clusters: int | None
    mean_a: float
    mean_b: float
    mean_diff: float          # B - A
    std_error: float
    ci_low: float             # 95% CI lower bound
    ci_high: float            # 95% CI upper bound
    signal: str               # "improvement" | "regression" | "noise"


@dataclass(frozen=True)
class PercentileDiffResult:
    n_a: int
    n_b: int
    p50_a: float
    p50_b: float
    p50_diff: float
    p95_a: float
    p95_b: float
    p95_diff: float
    p95_pct_change: float | None


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile matching numpy's default."""
    if not values:
        raise ValueError("percentile() requires at least one value")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def paired_diff_stats(
    scores_a: list[float],
    scores_b: list[float],
    group_keys: list[str | None] | None = None,
    z: float = 1.96,
) -> PairedDiffResult:
    """Compute paired B - A difference with optional cluster-robust SE."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have the same length")
    n = len(scores_a)
    if n == 0:
        raise ValueError("At least one paired example is required")

    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    mean_a = sum(scores_a) / n
    mean_b = sum(scores_b) / n
    mean_diff = sum(diffs) / n

    n_clusters: int | None = None
    if n == 1:
        se = 0.0
    elif group_keys and any(group_keys):
        # Cluster-robust SE for the mean difference
        clusters: dict[str, list[float]] = defaultdict(list)
        for idx, (d, g) in enumerate(zip(diffs, group_keys)):
            key = g if g is not None else f"__solo_{idx}"
            clusters[key].append(d - mean_diff)
        g_count = len(clusters)
        n_clusters = g_count
        if g_count <= 1:
            se = 0.0
        else:
            sum_sq_cluster_sums = sum(sum(vals) ** 2 for vals in clusters.values())
            var_mean = (g_count / (g_count - 1)) * (sum_sq_cluster_sums / (n ** 2))
            se = math.sqrt(max(0.0, var_mean))
    else:
        var_d = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var_d / n)

    ci_low = mean_diff - z * se
    ci_high = mean_diff + z * se

    if ci_low > 0:
        signal = "improvement"
    elif ci_high < 0:
        signal = "regression"
    else:
        signal = "noise"

    return PairedDiffResult(
        n=n,
        n_clusters=n_clusters,
        mean_a=round(mean_a, 4),
        mean_b=round(mean_b, 4),
        mean_diff=round(mean_diff, 4),
        std_error=round(se, 4),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        signal=signal,
    )


def distribution_diff(values_a: list[float], values_b: list[float]) -> PercentileDiffResult:
    """Compare p50 and p95 (never just the mean) for cost and latency."""
    p50_a, p50_b = percentile(values_a, 50), percentile(values_b, 50)
    p95_a, p95_b = percentile(values_a, 95), percentile(values_b, 95)
    pct = ((p95_b - p95_a) / p95_a * 100.0) if p95_a > 0 else None
    return PercentileDiffResult(
        n_a=len(values_a),
        n_b=len(values_b),
        p50_a=round(p50_a, 6),
        p50_b=round(p50_b, 6),
        p50_diff=round(p50_b - p50_a, 6),
        p95_a=round(p95_a, 6),
        p95_b=round(p95_b, 6),
        p95_diff=round(p95_b - p95_a, 6),
        p95_pct_change=round(pct, 2) if pct is not None else None,
    )