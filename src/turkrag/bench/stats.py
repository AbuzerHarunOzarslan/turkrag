"""Statistical tests for benchmark results: paired bootstrap and confidence intervals.

Both functions resample *queries* with replacement, so they answer "how much would the
mean change on another sample of questions like these?". They say nothing about other
datasets.

Examples:
    >>> a = {"q1": 1.0, "q2": 0.5, "q3": 0.0, "q4": 1.0}
    >>> b = {"q1": 0.5, "q2": 0.5, "q3": 0.0, "q4": 0.5}
    >>> res = paired_bootstrap(a, b, n_resamples=2000, seed=0)
    >>> res.diff
    0.25
    >>> res.ci_low <= res.diff <= res.ci_high
    True
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["CompareResult", "bootstrap_ci", "holm", "paired_bootstrap"]

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 20261130
_CHUNK = 1000  # resamples per batch, bounds memory to _CHUNK x n_queries


@dataclass(frozen=True)
class CompareResult:
    """Outcome of a paired bootstrap comparison of system A against system B.

    Attributes:
        n: Number of shared queries.
        mean_a: Mean score of A.
        mean_b: Mean score of B.
        diff: ``mean_a - mean_b``.
        ci_low: Lower bound of the confidence interval of ``diff``.
        ci_high: Upper bound of the confidence interval of ``diff``.
        p_value: Two-sided p-value for "no difference".
        confidence: Confidence level of the interval (e.g. 0.95).
        n_resamples: Number of bootstrap resamples.
    """

    n: int
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float
    confidence: float
    n_resamples: int

    @property
    def significant(self) -> bool:
        """Whether the interval excludes zero (p < 1 - confidence)."""
        return self.ci_low > 0 or self.ci_high < 0


def _resampled_means(values: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(values)
    out = np.empty(n_resamples)
    for start in range(0, n_resamples, _CHUNK):
        size = min(_CHUNK, n_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        out[start : start + size] = values[idx].mean(axis=1)
    return out


def _check(n_resamples: int, confidence: float) -> None:
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")


def bootstrap_ci(
    scores: Sequence[float] | Mapping[str, float],
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of a mean score.

    Args:
        scores: Per-query scores (a sequence, or a mapping query id -> score).
        n_resamples: Number of resamples.
        seed: Random seed (results are reproducible).
        confidence: Confidence level.

    Returns:
        ``(low, high)``.

    Raises:
        ValueError: If ``scores`` is empty or the parameters are invalid.

    Examples:
        >>> low, high = bootstrap_ci([0.0, 1.0] * 50, n_resamples=1000)
        >>> low < 0.5 < high
        True
    """
    _check(n_resamples, confidence)
    values = np.asarray(list(scores.values()) if isinstance(scores, Mapping) else scores, float)
    if values.size == 0:
        raise ValueError("scores must not be empty")
    means = _resampled_means(values, n_resamples, seed)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return float(low), float(high)


def paired_bootstrap(
    a: Mapping[str, float],
    b: Mapping[str, float],
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> CompareResult:
    """Paired bootstrap test of the mean difference between two systems.

    Queries are resampled with replacement and the *same* resample is used for both
    systems, so per-query difficulty cancels out. The interval is the percentile
    interval of the resampled mean difference; the two-sided p-value uses the
    shift method (the bootstrap distribution centred on zero, Efron & Tibshirani
    1993): ``p = (1 + #{|d* - d| >= |d|}) / (1 + B)``.

    Args:
        a: Per-query scores of system A (query id -> score).
        b: Per-query scores of system B.
        n_resamples: Number of resamples ``B``.
        seed: Random seed (results are reproducible).
        confidence: Confidence level of the interval.

    Returns:
        The comparison.

    Raises:
        ValueError: If the systems were evaluated on different queries.
    """
    _check(n_resamples, confidence)
    if set(a) != set(b):
        only_a, only_b = len(set(a) - set(b)), len(set(b) - set(a))
        raise ValueError(
            f"systems must share the same queries ({only_a} only in A, {only_b} only in B)"
        )
    if not a:
        raise ValueError("no queries to compare")
    qids = sorted(a)
    va = np.array([a[q] for q in qids], float)
    vb = np.array([b[q] for q in qids], float)
    d = va - vb
    observed = float(d.mean())
    means = _resampled_means(d, n_resamples, seed)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    extreme = int(np.sum(np.abs(means - observed) >= abs(observed) - 1e-12))
    p = (1 + extreme) / (1 + n_resamples)
    return CompareResult(
        n=len(qids),
        mean_a=float(va.mean()),
        mean_b=float(vb.mean()),
        diff=observed,
        ci_low=float(low),
        ci_high=float(high),
        p_value=min(1.0, p),
        confidence=confidence,
        n_resamples=n_resamples,
    )


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate).

    Args:
        p_values: Raw p-values of a family of tests.

    Returns:
        Adjusted p-values in the input order.

    Examples:
        >>> holm([0.01, 0.04, 0.03])
        [0.03, 0.06, 0.06]
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = round(running, 12)
    return adjusted
