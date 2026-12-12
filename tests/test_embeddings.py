import math
import numpy as np
import pytest

from rag.embeddings import Embedder

# ---------------------------------------------------------------------------
# Fast tests: a fake model stands in for SentenceTransformer, so nothing is
# downloaded. They check how Embedder talks to the model, not model quality.
# ---------------------------------------------------------------------------

FAKE_DIM = 4


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=True):
        ids = [hash(w) % 1000 for w in text.split()]
        if add_special_tokens:
            ids = [0] + ids + [2]
        return {"input_ids": ids}


class FakeModel:
    def __init__(self):
        self.calls = []
        self.tokenizer = FakeTokenizer()
        self.max_seq_length = 512

    def encode(self, sentences, **kwargs):
        self.calls.append((list(sentences), kwargs))
        return np.ones((len(sentences), FAKE_DIM)) / math.sqrt(FAKE_DIM)

    def get_embedding_dimension(self):
        return FAKE_DIM


@pytest.fixture
def fake():
    embedder = Embedder.__new__(Embedder)
    embedder.model = FakeModel()
    embedder.model_name = "fake"
    return embedder


def test_queries_get_query_prefix(fake):
    fake.encode_queries(["Kto wygrał?", "Gdzie?"])
    texts, _ = fake.model.calls[0]
    assert texts == ["query: Kto wygrał?", "query: Gdzie?"]


def test_passages_get_passage_prefix(fake):
    fake.encode_passages(["Bohater spał."])
    texts, _ = fake.model.calls[0]
    assert texts == ["passage: Bohater spał."]


def test_model_receives_a_list_not_a_generator(fake):
    fake.encode_passages(["a", "b"])
    sentences, _ = fake.model.calls[0]
    assert isinstance(sentences, list)


def test_embeddings_are_normalized_by_the_model(fake):
    fake.encode_queries(["x"])
    _, kwargs = fake.model.calls[0]
    assert kwargs.get("normalize_embeddings") is True


def test_returns_plain_python_lists(fake):
    vectors = fake.encode_passages(["a", "b", "c"])
    assert isinstance(vectors, list)
    assert len(vectors) == 3
    assert all(isinstance(v, list) and len(v) == FAKE_DIM for v in vectors)
    assert all(isinstance(x, float) for x in vectors[0])


@pytest.mark.parametrize("method", ["encode_queries", "encode_passages"])
def test_empty_input_returns_empty_list_without_calling_model(fake, method):
    assert getattr(fake, method)([]) == []
    assert fake.model.calls == []


def test_count_tokens_excludes_special_tokens(fake):
    assert fake.count_tokens("jeden dwa trzy") == 3


def test_count_tokens_is_a_method(fake):
    assert callable(fake.count_tokens)


def test_dimension_and_max_tokens_are_properties(fake):
    assert fake.dimension == FAKE_DIM
    assert fake.max_tokens == 512


# ---------------------------------------------------------------------------
# Slow tests: load the real model (downloaded once, ~1 GB).
# Run with:  pytest -m slow     Skip with:  pytest -m "not slow"
# ---------------------------------------------------------------------------

MODEL = "intfloat/multilingual-e5-base"


@pytest.fixture(scope="module")
def real():
    return Embedder(MODEL)


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))  # vectors are normalized


@pytest.mark.slow
def test_real_vector_has_declared_dimension(real):
    [vector] = real.encode_passages(["Bohater spał cały dzień."])
    assert len(vector) == real.dimension


@pytest.mark.slow
def test_real_vectors_have_unit_length(real):
    for v in real.encode_passages(["Krótki tekst.", "Trochę dłuższy tekst o czymś innym."]):
        assert math.sqrt(sum(x * x for x in v)) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.slow
def test_real_question_is_closer_to_answer_than_to_unrelated_text(real):
    [query] = real.encode_queries(["Jaki kolor włosów ma Maja?"])
    answer, unrelated = real.encode_passages(
        ["Maja jest blondynką.", "Karolina chodzi do szkoły podstawowej."]
    )
    assert cosine(query, answer) > cosine(query, unrelated)


@pytest.mark.slow
def test_real_count_tokens_grows_with_text(real):
    assert real.count_tokens("Bohater spał.") < real.count_tokens(
        "Bohater spał cały dzień w domu, a wieczorem poszedł do lasu."
    )


@pytest.mark.slow
def test_real_count_tokens_is_not_capped_at_max_tokens(real):
    long_text = "słowo " * 2000
    assert real.count_tokens(long_text) > real.max_tokens