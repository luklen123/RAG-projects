import math
import statistics

from rag.models import SearchHit



def _check_k(k) -> None:
    if k <= 0:
        raise ValueError("k must be positive number")


def unique_doc_names(hits: list[SearchHit]) -> list[str]:
    doc_names = [hit.doc_name for hit in hits]

    return list(dict.fromkeys(doc_names))


def first_relevant_rank(ranked: list[str], relevant: set[str]) -> int | None:
    for rank, doc_name in enumerate(ranked, start=1):
        if doc_name in relevant:
            return rank
    return None


def accuracy_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    _check_k(k)

    return 1.0 if first_relevant_rank(ranked[:k], relevant) is not None else 0.0


def mrr_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    _check_k(k)
    rank = first_relevant_rank(ranked[:k], relevant)

    if rank is None:
        return 0.0
    return 1.0 / rank


def dcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    _check_k(k)
    dcg = 0.0
    for i, doc_name in enumerate(ranked[:k], start=1):
        if doc_name in relevant:
            dcg += 1.0 / (math.log2(i + 1))

    return dcg


def idcg_at_k(relevant: set[str], k: int) -> float:
    return sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    _check_k(k)
    idcg = idcg_at_k(relevant, k)
    if idcg == 0.0:
        return 0.0
    
    return dcg_at_k(ranked, relevant, k) / idcg


def percentile(values: list[float], p: int) -> float:
    if not 1 <= p <= 99:
        raise ValueError(f"p must be between 1 and 99, got {p}")
    if not values:
        raise ValueError("values must not be empty")
    if len(values) == 1:
        return float(values[0])
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1]  

