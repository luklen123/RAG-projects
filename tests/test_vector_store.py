import pytest
from qdrant_client import QdrantClient

from rag.models import Chunk
from rag.stores.vector_store import POINT_BATCH_SIZE, VectorStore



DIM = 3


@pytest.fixture
def client():
    c = QdrantClient(":memory:")
    yield c
    c.close()


@pytest.fixture
def store(client):
    s = VectorStore(client, "chunks", DIM)
    s.add_chunks(
        [Chunk("a", 0, "x-axis"), Chunk("b", 0, "y-axis"), Chunk("a", 1, "z-axis")],
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    )
    return s


def ids(hits):
    return [(h.doc_name, h.chunk_id) for h in hits]


def test_count_after_add(store):
    assert store.count() == 3


def test_same_chunk_id_in_different_documents_does_not_overwrite(store):
    # ("a", 0) and ("b", 0) share chunk_id 0 but must be separate points.
    assert {("a", 0), ("b", 0)} <= set(ids(store.search([1, 1, 0], limit=3)))


def test_nearest_vector_is_first(store):
    hits = store.search([0.9, 0.1, 0], limit=3)
    assert ids(hits)[:2] == [("a", 0), ("b", 0)]


def test_scores_sorted_descending_and_in_cosine_range(store):
    scores = [h.score for h in store.search([0.9, 0.1, 0], limit=3)]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 + 1e-6 for s in scores)


def test_identical_vector_has_score_close_to_one(store):
    assert store.search([1, 0, 0], limit=1)[0].score == pytest.approx(1.0, abs=1e-5)


def test_hit_carries_payload(store):
    hit = store.search([0, 0, 1], limit=1)[0]
    assert (hit.doc_name, hit.chunk_id, hit.text) == ("a", 1, "z-axis")


def test_limit_caps_number_of_results(store):
    assert len(store.search([1, 0, 0], limit=2)) == 2


def test_doc_name_filter(store):
    hits = store.search([1, 0, 0], limit=10, doc_name="b")
    assert ids(hits) == [("b", 0)]


def test_filter_for_unknown_document_returns_empty(store):
    assert store.search([1, 0, 0], limit=10, doc_name="missing") == []


def test_re_adding_same_chunks_does_not_duplicate(store):
    store.add_chunks([Chunk("a", 0, "x-axis"), Chunk("a", 1, "z-axis")], [[1, 0, 0], [0, 0, 1]])
    assert store.count() == 3


def test_re_adding_updates_text(store):
    store.add_chunks([Chunk("a", 0, "new text")], [[1, 0, 0]])
    assert store.search([1, 0, 0], limit=1)[0].text == "new text"


def test_add_more_than_one_batch(client):
    store = VectorStore(client, "big", DIM)
    n = 2 * POINT_BATCH_SIZE + 17  # two full batches + a remainder
    store.add_chunks([Chunk("doc", i, f"t{i}") for i in range(n)], [[1, 1, 0]] * n)
    assert store.count() == n


def test_add_fewer_than_one_batch(client):
    store = VectorStore(client, "small", DIM)
    store.add_chunks([Chunk("doc", 0, "t")], [[1, 0, 0]])
    assert store.count() == 1


def test_add_empty_list_is_noop(store):
    store.add_chunks([], [])
    assert store.count() == 3


def test_delete_document_removes_only_that_document(store):
    store.delete_document("a")
    assert store.count() == 1
    assert ids(store.search([1, 0, 0], limit=10)) == [("b", 0)]


def test_delete_missing_document_is_noop(store):
    store.delete_document("missing")
    assert store.count() == 3


def test_chunks_and_vectors_length_mismatch_raises(store):
    with pytest.raises(ValueError):
        store.add_chunks([Chunk("a", 5, "t"), Chunk("a", 6, "t")], [[1, 0, 0]])


def test_wrong_vector_dimension_on_add_raises(store):
    with pytest.raises(ValueError):
        store.add_chunks([Chunk("a", 5, "t")], [[1, 0]])


def test_wrong_query_dimension_raises(store):
    with pytest.raises(ValueError):
        store.search([1, 0], limit=1)


def test_reopening_collection_with_same_size_keeps_data(client, store):
    assert VectorStore(client, "chunks", DIM).count() == 3


def test_reopening_collection_with_different_size_raises(client, store):
    with pytest.raises(ValueError):
        VectorStore(client, "chunks", DIM + 1)


@pytest.mark.parametrize("size", [0, -1])
def test_non_positive_vector_size_raises(client, size):
    with pytest.raises(ValueError):
        VectorStore(client, "bad", size)