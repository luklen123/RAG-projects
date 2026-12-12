import random
import pytest

from rag.chunking import chunk_text



def count_words(text: str) -> int:
    return len(text.split())


def test_short_text_gives_one_chunk():
    chunks = chunk_text("Ala ma kota. Pies szczeka.", "doc", count_words, max_tokens=10, overlap=3)
    assert [c.text for c in chunks] == ["Ala ma kota. Pies szczeka."]


def test_no_sentence_is_lost():
    text = "S1 a b c. S2 a b c. S3 a b c. S4 a b c. S5 a b c."
    chunks = chunk_text(text, "doc", count_words, max_tokens=8, overlap=4)
    joined = " ".join(c.text for c in chunks)
    for s in ["S1", "S2", "S3", "S4", "S5"]:
        assert s in joined
    assert all(count_words(c.text) <= 8 for c in chunks)


def test_without_overlap_chunks_rebuild_the_text():
    text = "Jeden dwa trzy. Cztery pięć. Sześć siedem osiem dziewięć. Dziesięć."
    chunks = chunk_text(text, "doc", count_words, max_tokens=5, overlap=0)
    assert " ".join(c.text for c in chunks) == text


def test_chunk_ids_and_doc_name():
    text = "A a a. B b b. C c c. D d d."
    chunks = chunk_text(text, "story", count_words, max_tokens=6, overlap=0)
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    assert all(c.doc_name == "story" for c in chunks)


def test_long_sentence_is_split_not_truncated():
    text = " ".join(f"w{i}" for i in range(25)) + "."
    chunks = chunk_text(text, "doc", count_words, max_tokens=10, overlap=0)
    assert all(count_words(c.text) <= 10 for c in chunks)
    assert " ".join(c.text for c in chunks) == text


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_empty_text_gives_no_chunks(text):
    assert chunk_text(text, "doc", count_words, max_tokens=10, overlap=3) == []


@pytest.mark.parametrize("max_tokens,overlap", [(10, 10), (10, 12)])
def test_invalid_parameters_raise(max_tokens, overlap):
    with pytest.raises(ValueError):
        chunk_text("Ala ma kota.", "doc", count_words, max_tokens=max_tokens, overlap=overlap)


@pytest.mark.parametrize("seed", range(500))
def test_random(seed):
    rng=random.Random(seed); mx=rng.randint(1,30); ov=rng.randint(0,mx-1)
    sents=[" ".join(f"s{k}w{j}" for j in range(rng.randint(1,mx+5)))+"." for k in range(rng.randint(0,20))]
    text=" ".join(sents)
    ch=chunk_text(text,"d",count_words,mx,ov)
    assert all(count_words(c.text)<=mx for c in ch)
    words=set(text.split()); got=set(" ".join(c.text for c in ch).split())
    assert words==got
    assert [c.chunk_id for c in ch]==list(range(len(ch)))
    for a,b in zip(ch,ch[1:]):
        aw=a.text.split(); bw=b.text.split()
        assert bw[-1]!=aw[-1]