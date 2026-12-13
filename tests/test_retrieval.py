import pytest
from qdrant_client import QdrantClient

from rag.models import Chunk, SearchHit
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.semantic import SemanticRetriever
from rag.stores.keyword_store import KeywordStore
from rag.stores.vector_store import VectorStore


def hit(doc: str, chunk_id: int, text: str = "", score: float = 0.0) -> SearchHit:
    return SearchHit(doc_name=doc, chunk_id=chunk_id, text=text or f"{doc}#{chunk_id}", score=score)


def keys(hits):
    return [(h.doc_name, h.chunk_id) for h in hits]


class FakeRetriever:
    """Returns a fixed ranking and records the limit it was asked for."""

    def __init__(self, name, ranking):
        self.name = name
        self.ranking = ranking
        self.calls = []

    def search(self, query, limit):
        self.calls.append((query, limit))
        return self.ranking[:limit]


# --- BM25Retriever ------------------------------------------------------------

def test_bm25_retriever_delegates_to_keyword_store():
    with KeywordStore(":memory:") as store:
        store.add_chunks([
            Chunk("story", 0, "Bohater spał cały dzień."),
            Chunk("story", 1, "Pogoda była ładna."),
            Chunk("story", 2, "Kot siedział na oknie."),
        ])
        retriever = BM25Retriever(store)
        assert retriever.name == "bm25"
        assert keys(retriever.search("bohater", limit=5)) == [("story", 0)]


# --- SemanticRetriever --------------------------------------------------------

class FakeEmbedder:
    """Maps a few known words to fixed 3-d vectors."""

    VECTORS = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}

    def __init__(self):
        self.queries = []

    def encode_query(self, text):
        self.queries.append(text)
        return self.VECTORS[text]


@pytest.fixture
def semantic():
    store = VectorStore(QdrantClient(":memory:"), "chunks", 3)
    store.add_chunks(
        [Chunk("doc", 0, "about x"), Chunk("doc", 1, "about y"), Chunk("doc", 2, "about z")],
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    )
    return SemanticRetriever(store=store, embedder=FakeEmbedder())


def test_semantic_returns_nearest_chunk(semantic):
    assert semantic.name == "semantic"
    assert keys(semantic.search("y", limit=1)) == [("doc", 1)]


def test_semantic_uses_query_encoding_and_strips_whitespace(semantic):
    semantic.search("  x  ", limit=1)
    assert semantic.embedder.queries == ["x"]


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_semantic_empty_query_does_not_call_model(semantic, query):
    assert semantic.search(query, limit=3) == []
    assert semantic.embedder.queries == []


@pytest.mark.parametrize("limit", [0, -1])
def test_semantic_non_positive_limit(semantic, limit):
    assert semantic.search("x", limit=limit) == []


# --- HybridRetriever: exact RRF values ----------------------------------------

def test_rrf_scores_match_formula():
    a = FakeRetriever("a", [hit("d", 0), hit("d", 1)])
    b = FakeRetriever("b", [hit("d", 1), hit("d", 2)])
    hybrid = HybridRetriever([a, b], rrf_k=60)

    scores = {(h.doc_name, h.chunk_id): h.score for h in hybrid.search("q", limit=10)}

    assert scores[("d", 0)] == pytest.approx(1 / 61)            # 1st in a only
    assert scores[("d", 1)] == pytest.approx(1 / 62 + 1 / 61)   # 2nd in a, 1st in b
    assert scores[("d", 2)] == pytest.approx(1 / 62)            # 2nd in b only


def test_chunk_in_both_rankings_wins():
    a = FakeRetriever("a", [hit("d", 0), hit("d", 1)])
    b = FakeRetriever("b", [hit("d", 1), hit("d", 2)])
    assert keys(HybridRetriever([a, b]).search("q", limit=10))[0] == ("d", 1)


def test_results_sorted_by_score_descending():
    a = FakeRetriever("a", [hit("d", i) for i in range(5)])
    b = FakeRetriever("b", [hit("d", i) for i in reversed(range(5))])
    scores = [h.score for h in HybridRetriever([a, b]).search("q", limit=10)]
    assert scores == sorted(scores, reverse=True)


def test_rrf_k_changes_scores():
    a = FakeRetriever("a", [hit("d", 0)])
    assert HybridRetriever([a], rrf_k=0).search("q", 1)[0].score == pytest.approx(1.0)
    assert HybridRetriever([a], rrf_k=9).search("q", 1)[0].score == pytest.approx(0.1)


# --- HybridRetriever: identity of chunks ---------------------------------------

def test_same_chunk_id_in_different_documents_is_not_merged():
    a = FakeRetriever("a", [hit("story", 0)])
    b = FakeRetriever("b", [hit("notes", 0)])
    result = HybridRetriever([a, b]).search("q", limit=10)

    assert set(keys(result)) == {("story", 0), ("notes", 0)}
    assert all(h.score == pytest.approx(1 / 61) for h in result)


def test_text_comes_from_the_original_hit():
    a = FakeRetriever("a", [hit("d", 0, text="Bohater spał.", score=12.3)])
    [result] = HybridRetriever([a]).search("q", limit=1)
    assert result.text == "Bohater spał."
    assert result.score == pytest.approx(1 / 61)  # RRF score, not the original 12.3


# --- HybridRetriever: limits and candidates -------------------------------------

def test_candidates_passed_to_every_retriever():
    a = FakeRetriever("a", [])
    b = FakeRetriever("b", [])
    HybridRetriever([a, b], candidates=37).search("pytanie", limit=5)
    assert a.calls == [("pytanie", 37)]
    assert b.calls == [("pytanie", 37)]


def test_limit_caps_results():
    a = FakeRetriever("a", [hit("d", i) for i in range(20)])
    assert len(HybridRetriever([a]).search("q", limit=3)) == 3


def test_chunk_beyond_limit_in_each_ranking_can_still_win():
    # ("d", 99) is 4th in both rankings; with limit=1 it must still beat chunks
    # that are 1st in only one ranking - this is why candidates > limit.
    a = FakeRetriever("a", [hit("a", 1), hit("a", 2), hit("a", 3), hit("d", 99)])
    b = FakeRetriever("b", [hit("b", 1), hit("b", 2), hit("b", 3), hit("d", 99)])
    # 1/64 + 1/64 = 0.03125 > 1/61 = 0.01639
    assert keys(HybridRetriever([a, b], candidates=10).search("q", limit=1)) == [("d", 99)]


@pytest.mark.parametrize("limit", [0, -1, -5])
def test_non_positive_limit_returns_empty(limit):
    a = FakeRetriever("a", [hit("d", 0), hit("d", 1)])
    assert HybridRetriever([a]).search("q", limit=limit) == []


def test_no_results_from_any_retriever():
    assert HybridRetriever([FakeRetriever("a", []), FakeRetriever("b", [])]).search("q", 5) == []


# --- HybridRetriever: determinism ---------------------------------------------

def test_ties_broken_deterministically_regardless_of_retriever_order():
    a = FakeRetriever("a", [hit("x", 0)])
    b = FakeRetriever("b", [hit("w", 0)])
    first = keys(HybridRetriever([a, b]).search("q", limit=10))
    second = keys(HybridRetriever([b, a]).search("q", limit=10))
    assert first == second == [("w", 0), ("x", 0)]


# --- End to end: hybrid over the real stores ------------------------------------

def test_hybrid_over_real_stores(semantic):
    with KeywordStore(":memory:") as kw:
        kw.add_chunks([Chunk("doc", 0, "about x"), Chunk("doc", 1, "about y"), Chunk("doc", 2, "about z")])
        hybrid = HybridRetriever([BM25Retriever(kw), semantic])
        # Both retrievers put ("doc", 1) first for the query "y".
        assert keys(hybrid.search("y", limit=1)) == [("doc", 1)]