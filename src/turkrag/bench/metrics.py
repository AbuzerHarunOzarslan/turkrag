"""Ranking metrics: Recall@k, MRR@k and nDCG@k.

Conventions follow ``trec_eval`` / MTEB: relevance grades come from qrels,
nDCG uses linear gains ``rel / log2(rank + 1)``, and queries without any relevant
document are skipped by the caller.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

__all__ = ["mrr_at_k", "ndcg_at_k", "recall_at_k"]


def recall_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Fraction of relevant documents found in the top ``k``.

    Args:
        ranked: Retrieved document ids, best first.
        relevant: Relevant document id -> relevance grade (> 0 counts).
        k: Cut-off.

    Returns:
        Recall in ``[0, 1]`` (0 when there is no relevant document).

    Examples:
        >>> recall_at_k(["a", "b", "c"], {"b": 1, "z": 1}, k=2)
        0.5
    """
    positives = {doc for doc, grade in relevant.items() if grade > 0}
    if not positives:
        return 0.0
    return len(positives.intersection(ranked[:k])) / len(positives)


def mrr_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Reciprocal rank of the first relevant document within the top ``k``.

    Args:
        ranked: Retrieved document ids, best first.
        relevant: Relevant document id -> relevance grade.
        k: Cut-off.

    Returns:
        ``1 / rank`` of the first hit, or 0.

    Examples:
        >>> mrr_at_k(["a", "b", "c"], {"c": 1}, k=10)
        0.3333333333333333
    """
    for rank, doc in enumerate(ranked[:k], start=1):
        if relevant.get(doc, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Normalized discounted cumulative gain at ``k`` with linear gains.

    Args:
        ranked: Retrieved document ids, best first.
        relevant: Relevant document id -> relevance grade.
        k: Cut-off.

    Returns:
        nDCG in ``[0, 1]``.

    Examples:
        >>> ndcg_at_k(["a", "b"], {"a": 1}, k=10)
        1.0
    """
    dcg = sum(
        relevant.get(doc, 0) / math.log2(rank + 1)
        for rank, doc in enumerate(ranked[:k], start=1)
        if relevant.get(doc, 0) > 0
    )
    ideal = sorted((g for g in relevant.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0
