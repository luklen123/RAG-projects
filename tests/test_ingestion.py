import pytest
from qdrant_client import QdrantClient

from rag.ingest import Ingestor
from rag.stores.keyword_store import KeywordStore
from rag.stores.vector_store import VectorStore

DIM = 3


class FakeEmbedder:
    """Deterministic 3-d vectors, token = word, no model download."""

    max_tokens = 512

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls = 0

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("embedding failed")
        return [[1.0, float(len(t) % 7), float(len(t.split()))] for t in texts]


@pytest.fixture
def stores():
    with KeywordStore(":memory:") as kw:
        yield kw, VectorStore(QdrantClient(":memory:"), "chunks", DIM)


def make_ingestor(stores, embedder=None, max_tokens=10, overlap=0):
    kw, vs = stores
    return Ingestor(kw, vs, embedder or FakeEmbedder(), max_tokens=max_tokens, overlap=overlap)


def sentences(n: int) -> str:
    # n sentences of 5 words -> with max_tokens=10 and no overlap, n/2 chunks
    return " ".join(f"Zdanie numer {i} ma tekst." for i in range(n))


def doc_chunk_ids(kw: KeywordStore, doc: str) -> set[int]:
    rows = kw.conn.execute("SELECT chunk_id FROM docs WHERE doc_name = ?", (doc,)).fetchall()
    return {r[0] for r in rows}


# --- ingest_text ------------------------------------------------------------------

def test_both_stores_get_the_same_number_of_chunks(stores):
    kw, vs = stores
    n = make_ingestor(stores).ingest_text("doc", sentences(6))
    assert n == 3
    assert kw.count() == vs.count() == 3


def test_reingesting_does_not_duplicate(stores):
    kw, vs = stores
    ingestor = make_ingestor(stores)
    ingestor.ingest_text("doc", sentences(6))
    ingestor.ingest_text("doc", sentences(6))
    assert kw.count() == vs.count() == 3


def test_shorter_new_version_leaves_no_stale_chunks(stores):
    kw, vs = stores
    ingestor = make_ingestor(stores)
    ingestor.ingest_text("doc", sentences(20))  # 10 chunks
    ingestor.ingest_text("doc", sentences(14))  # 7 chunks
    assert kw.count() == vs.count() == 7
    assert doc_chunk_ids(kw, "doc") == set(range(7))


def test_other_documents_are_untouched(stores):
    kw, vs = stores
    ingestor = make_ingestor(stores)
    ingestor.ingest_text("a", sentences(4))
    ingestor.ingest_text("b", sentences(6))
    ingestor.ingest_text("a", sentences(2))
    assert doc_chunk_ids(kw, "b") == {0, 1, 2}
    assert kw.count() == vs.count() == 4


def test_embedding_failure_keeps_the_old_version(stores):
    kw, vs = stores
    make_ingestor(stores).ingest_text("doc", sentences(6))

    with pytest.raises(RuntimeError):
        make_ingestor(stores, embedder=FakeEmbedder(fail=True)).ingest_text("doc", sentences(2))

    assert kw.count() == vs.count() == 3


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_empty_document_removes_the_old_version(stores, text):
    kw, vs = stores
    ingestor = make_ingestor(stores)
    ingestor.ingest_text("doc", sentences(6))
    assert ingestor.ingest_text("doc", text) == 0
    assert kw.count() == vs.count() == 0


def test_chunks_are_searchable_after_ingest(stores):
    kw, _ = stores
    make_ingestor(stores).ingest_text("doc", "Bohater spał cały dzień. Kot siedział na oknie. Padał deszcz.")
    assert [h.doc_name for h in kw.search("bohater", limit=5)] == ["doc"]


# --- files and directories ----------------------------------------------------------

def test_ingest_file_uses_file_name_by_default(stores, tmp_path):
    kw, _ = stores
    path = tmp_path / "opowiadanie.txt"
    path.write_text(sentences(4), encoding="utf-8")
    assert make_ingestor(stores).ingest_file(path) == 2
    assert doc_chunk_ids(kw, "opowiadanie.txt") == {0, 1}


def test_ingest_file_handles_utf8_bom(stores, tmp_path):
    kw, _ = stores
    path = tmp_path / "bom.txt"
    path.write_text("Żaba siedziała w stawie.", encoding="utf-8-sig")
    make_ingestor(stores).ingest_file(path)
    [hit] = kw.search("żaba", limit=1)
    assert hit.text.startswith("Żaba")


def test_same_file_name_in_different_folders_is_two_documents(stores, tmp_path):
    kw, vs = stores
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "notatki.txt").write_text(sentences(2), encoding="utf-8")
    (tmp_path / "b" / "notatki.txt").write_text(sentences(4), encoding="utf-8")

    result = make_ingestor(stores).ingest_dir(tmp_path)

    assert result == {"a/notatki.txt": 1, "b/notatki.txt": 2}
    assert kw.count() == vs.count() == 3


def test_ingest_dir_respects_pattern_and_skips_directories(stores, tmp_path):
    (tmp_path / "doc.txt").write_text(sentences(2), encoding="utf-8")
    (tmp_path / "skip.md").write_text(sentences(2), encoding="utf-8")
    (tmp_path / "folder.txt").mkdir()  # a directory whose name matches the pattern
    assert make_ingestor(stores).ingest_dir(tmp_path) == {"doc.txt": 1}


# --- parameters ------------------------------------------------------------------------

@pytest.mark.parametrize("max_tokens", [0, -1, 512, 10_000])
def test_max_tokens_outside_model_limit_raises(stores, max_tokens):
    with pytest.raises(ValueError):
        make_ingestor(stores, max_tokens=max_tokens)


@pytest.mark.parametrize("overlap", [10, 11, -1])
def test_invalid_overlap_raises_at_construction(stores, overlap):
    with pytest.raises(ValueError):
        make_ingestor(stores, max_tokens=10, overlap=overlap)


# --- ingest_many ---------------------------------------------------------------------

def docs(n: int, sentences_each: int = 2) -> list[tuple[str, str]]:
    return [(f"doc{i}", sentences(sentences_each)) for i in range(n)]


def test_ingest_many_indexes_all_documents(stores):
    kw, vs = stores
    n = make_ingestor(stores).ingest_many(docs(10), batch_size=4)
    assert n == 10  # 2 sentences of 5 words -> 1 chunk per document
    assert kw.count() == vs.count() == 10


def test_ingest_many_calls_the_model_once_per_batch(stores):
    embedder = FakeEmbedder()
    make_ingestor(stores, embedder=embedder).ingest_many(docs(10), batch_size=4)
    assert embedder.calls == 3  # batches of 4, 4 and 2 documents


def test_ingest_many_matches_ingest_text(stores):
    kw, vs = stores
    with KeywordStore(":memory:") as kw2:
        vs2 = VectorStore(QdrantClient(":memory:"), "chunks", DIM)
        one_by_one = make_ingestor((kw2, vs2))
        for name, text in docs(5, sentences_each=6):
            one_by_one.ingest_text(name, text)
        make_ingestor(stores).ingest_many(docs(5, sentences_each=6), batch_size=2)
        for i in range(5):
            assert doc_chunk_ids(kw, f"doc{i}") == doc_chunk_ids(kw2, f"doc{i}")
        assert kw.count() == kw2.count() and vs.count() == vs2.count()


def test_ingest_many_replaces_existing_documents(stores):
    kw, vs = stores
    ingestor = make_ingestor(stores)
    ingestor.ingest_text("doc0", sentences(20))  # 10 chunks
    ingestor.ingest_many(docs(3), batch_size=2)  # doc0 now has 1 chunk
    assert doc_chunk_ids(kw, "doc0") == {0}
    assert kw.count() == vs.count() == 3


def test_ingest_many_without_replace_skips_deleting(stores):
    kw, _ = stores
    deleted = []
    kw.delete_document = lambda name: deleted.append(name)
    make_ingestor(stores).ingest_many(docs(3), replace=False)
    assert deleted == []


def test_ingest_many_embedding_failure_keeps_the_batch_untouched(stores):
    kw, vs = stores
    make_ingestor(stores).ingest_many(docs(3))
    with pytest.raises(RuntimeError):
        make_ingestor(stores, embedder=FakeEmbedder(fail=True)).ingest_many(docs(3, sentences_each=4))
    assert kw.count() == vs.count() == 3


def test_ingest_many_empty_list(stores):
    assert make_ingestor(stores).ingest_many([]) == 0


@pytest.mark.parametrize("batch_size", [0, -1])
def test_ingest_many_invalid_batch_size(stores, batch_size):
    with pytest.raises(ValueError):
        make_ingestor(stores).ingest_many(docs(2), batch_size=batch_size)