import pytest

from rag.models import Chunk
from rag.stores.keyword_store import KeywordStore



CORPUS = [
    Chunk("story", 0, "Bohater spał cały dzień w domu."),
    Chunk("story", 1, "Las był ciemny, a bohater bohater szedł dalej."),
    Chunk("story", 2, "Żaba siedziała w stawie."),
    Chunk("story", 3, "Pogoda była ładna."),
    Chunk("story", 4, "Kot spał na oknie."),
    Chunk("story", 5, "Rano padał deszcz."),
    Chunk("notes", 0, "Wieczorem zrobiło się zimno."),
    Chunk("notes", 1, "Nic ciekawego tutaj."),
]


@pytest.fixture
def store():
    with KeywordStore(":memory:") as s:
        s.add_chunks(CORPUS)
        yield s


def ids(hits):
    return [(h.doc_name, h.chunk_id) for h in hits]


def test_count_after_add(store):
    assert store.count() == len(CORPUS)


def test_finds_chunks_containing_word(store):
    hits = store.search("bohater", limit=10)
    assert set(ids(hits)) == {("story", 0), ("story", 1)}


def test_does_not_return_chunks_without_word(store):
    hits = store.search("bohater", limit=10)
    assert all("bohater" in h.text.lower() for h in hits)


def test_more_occurrences_rank_higher(store):
    hits = store.search("bohater", limit=10)
    assert ids(hits)[0] == ("story", 1)


def test_results_sorted_by_score_descending(store):
    hits = store.search("bohater spał", limit=10)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_scores_are_positive(store):
    hits = store.search("bohater", limit=10)
    assert hits and all(h.score > 0 for h in hits)


def test_rarer_word_scores_higher():
    with KeywordStore(":memory:") as s:
        s.add_chunks(CORPUS)
        common = s.search("spał", limit=1)[0].score
        rare = s.search("żaba", limit=1)[0].score
    assert rare > common


def test_limit_caps_number_of_results(store):
    assert len(store.search("bohater spał", limit=1)) == 1


def test_natural_language_question(store):
    hits = store.search("Co robił bohater?", limit=10)
    assert ("story", 1) in ids(hits)


@pytest.mark.parametrize("query", ['Co? AND -bohater* "x', "NOT bohater", "bohater:", "(bohater"])
def test_fts5_special_syntax_does_not_raise(store, query):
    store.search(query, limit=5)


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_query_returns_empty_list(store, query):
    assert store.search(query, limit=5) == []


def test_punctuation_only_query_returns_empty_list(store):
    assert store.search("?!", limit=5) == []


def test_word_without_polish_diacritics_matches(store):
    hits = store.search("zaba", limit=5)
    assert ids(hits) == [("story", 2)]


def test_no_match_returns_empty_list(store):
    assert store.search("samochód", limit=5) == []


def test_delete_document_removes_only_that_document(store):
    store.delete_document("story")
    assert store.count() == 2
    assert store.search("bohater", limit=10) == []
    assert ids(store.search("zimno", limit=10)) == [("notes", 0)]


def test_delete_missing_document_is_noop(store):
    store.delete_document("does-not-exist")
    assert store.count() == len(CORPUS)


def test_persists_on_disk(tmp_path):
    path = str(tmp_path / "index.db")
    with KeywordStore(path) as s:
        s.add_chunks(CORPUS[:2])
    with KeywordStore(path) as s:
        assert s.count() == 2