import math

import pytest

from rag.evaluation import (
    accuracy_at_k,
    dcg_at_k,
    first_relevant_rank,
    idcg_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    unique_doc_names,
)
from rag.models import SearchHit


def hits(*names):
    return [SearchHit(doc_name=n, chunk_id=i, text="", score=0.0) for i, n in enumerate(names)]


# --- unique_doc_names -----------------------------------------------------------

def test_unique_doc_names_keeps_first_occurrence_order():
    assert unique_doc_names(hits("b", "a", "b", "c", "a")) == ["b", "a", "c"]


def test_unique_doc_names_empty():
    assert unique_doc_names([]) == []


# --- first_relevant_rank --------------------------------------------------------

def test_first_relevant_rank_counts_from_one():
    assert first_relevant_rank(["x", "y", "r"], {"r"}) == 3
    assert first_relevant_rank(["r", "y"], {"r"}) == 1


def test_first_relevant_rank_none_when_missing():
    assert first_relevant_rank(["x", "y"], {"r"}) is None
    assert first_relevant_rank([], {"r"}) is None


# --- accuracy_at_k --------------------------------------------------------------

def test_accuracy_hit_inside_k():
    assert accuracy_at_k(["x", "r", "y"], {"r"}, k=2) == 1.0


def test_accuracy_hit_just_outside_k():
    assert accuracy_at_k(["x", "y", "r"], {"r"}, k=2) == 0.0


def test_accuracy_any_of_several_relevant_counts():
    assert accuracy_at_k(["x", "r2"], {"r1", "r2", "r3"}, k=2) == 1.0


# --- mrr_at_k ---------------------------------------------------------------------

@pytest.mark.parametrize("ranked,expected", [
    (["r", "x", "y"], 1.0),
    (["x", "r", "y"], 0.5),
    (["x", "y", "r"], 1 / 3),
    (["x", "y", "z"], 0.0),
])
def test_mrr_values(ranked, expected):
    assert mrr_at_k(ranked, {"r"}, k=3) == pytest.approx(expected)


def test_mrr_uses_first_relevant_only():
    assert mrr_at_k(["x", "r1", "r2"], {"r1", "r2"}, k=3) == pytest.approx(0.5)


def test_mrr_ignores_relevant_beyond_k():
    assert mrr_at_k(["x", "y", "r"], {"r"}, k=2) == 0.0


# --- dcg / idcg / ndcg ------------------------------------------------------------

def test_dcg_matches_formula():
    # relevant at positions 1 and 3: 1/log2(2) + 1/log2(4) = 1 + 0.5
    assert dcg_at_k(["r1", "x", "r2"], {"r1", "r2"}, k=3) == pytest.approx(1.5)


def test_idcg_depends_only_on_number_of_relevant():
    assert idcg_at_k({"a", "b"}, k=10) == pytest.approx(1 + 1 / math.log2(3))
    assert idcg_at_k({"a", "b", "c", "d"}, k=2) == pytest.approx(1 + 1 / math.log2(3))  # capped by k


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["r1", "r2", "x"], {"r1", "r2"}, k=10) == pytest.approx(1.0)


def test_ndcg_one_of_five_relevant_found_is_not_perfect():
    # 5 relevant passages, only one retrieved at rank 1:
    # DCG = 1, IDCG = 1 + 1/log2(3) + 1/log2(4) + 1/log2(5) + 1/log2(6) ~ 2.948
    relevant = {"r1", "r2", "r3", "r4", "r5"}
    expected = 1 / sum(1 / math.log2(i + 1) for i in range(1, 6))
    assert ndcg_at_k(["r1", "x", "y"], relevant, k=10) == pytest.approx(expected)
    assert expected == pytest.approx(0.339, abs=1e-3)


def test_ndcg_lower_rank_scores_lower():
    high = ndcg_at_k(["r", "x", "y"], {"r"}, k=3)
    low = ndcg_at_k(["x", "y", "r"], {"r"}, k=3)
    assert 0 < low < high == pytest.approx(1.0)


def test_ndcg_no_relevant_found_is_zero():
    assert ndcg_at_k(["x", "y"], {"r"}, k=10) == 0.0


def test_ndcg_empty_relevant_set_is_zero_not_division_error():
    assert ndcg_at_k(["x", "y"], set(), k=10) == 0.0


def test_ndcg_between_zero_and_one():
    relevant = {"r1", "r2", "r3"}
    for ranked in (["r3", "x", "r1"], ["x", "x2", "r2"], ["r1", "r2", "r3"]):
        assert 0.0 <= ndcg_at_k(ranked, relevant, k=10) <= 1.0


# --- k validation -----------------------------------------------------------------

@pytest.mark.parametrize("metric", [accuracy_at_k, mrr_at_k, dcg_at_k, ndcg_at_k])
@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_raises(metric, k):
    with pytest.raises(ValueError):
        metric(["r"], {"r"}, k)


# --- percentile -------------------------------------------------------------------

def test_percentile_median():
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 50) == pytest.approx(5.5)


def test_percentile_never_exceeds_the_data():
    values = list(range(1, 11))
    assert min(values) <= percentile(values, 95) <= max(values)


def test_percentile_single_value():
    assert percentile([42.0], 95) == 42.0


@pytest.mark.parametrize("p", [0, 100, -5])
def test_percentile_invalid_p(p):
    with pytest.raises(ValueError):
        percentile([1, 2, 3], p)