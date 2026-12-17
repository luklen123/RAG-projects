# RAG-projects

Retrieval for Polish-language RAG: BM25 keyword search, dense semantic search and a hybrid of both, with an evaluation harness on the [PolQA](https://huggingface.co/datasets/ipipan/polqa) benchmark.

The main finding so far: on PolQA, dense retrieval with `multilingual-e5-base` beats BM25 by a wide margin, and a plain equal-weight hybrid (Reciprocal Rank Fusion) is **worse** than dense retrieval alone. Details in [Evaluation](#evaluation).

## How it works

```
document ─► chunking ─► embeddings ─► Qdrant (vectors)  ─┐
                    └─────────────► SQLite FTS5 (BM25) ─┴─► retrievers ─► ranked passages
```

| Module | What it does |
|---|---|
| `rag/chunking.py` | Splits text into sentences, packs them greedily into chunks of at most `max_tokens` (counted with the embedding model's tokenizer), with optional overlap of whole sentences. Sentences longer than the limit are split into words. |
| `rag/embeddings.py` | Wraps a SentenceTransformer model. Separate `encode_queries` / `encode_passages` methods add the `query:` / `passage:` prefixes that e5 models require; vectors are L2-normalised. |
| `rag/stores/keyword_store.py` | SQLite FTS5 index with BM25 ranking and accent-insensitive tokenisation (`remove_diacritics 2`). |
| `rag/stores/vector_store.py` | Qdrant collection with cosine distance; point ids are deterministic UUIDs of `doc_name:chunk_id`, so re-indexing a document overwrites instead of duplicating. |
| `rag/retrieval/` | `BM25Retriever`, `SemanticRetriever` and `HybridRetriever` behind one `Retriever` interface. The hybrid fuses rankings with Reciprocal Rank Fusion, `score(d) = Σ 1 / (k + rank(d))`, `k = 60`. |
| `rag/ingest.py` | Document → chunks → embeddings → both stores. Embeddings are computed before old versions are deleted, so a failure leaves the previous version intact. `ingest_many` encodes in batches. |
| `rag/evaluation.py` | Accuracy@k, MRR@k, nDCG@k and latency percentiles. |

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env     # only needed for the LLM proxy keys
uv run pytest -m "not slow"   # fast tests, no model download
uv run pytest -m slow         # tests that load the real embedding model (~1 GB)
```

## Evaluation

### Data

[PolQA](https://huggingface.co/datasets/ipipan/polqa) (IPI PAN, CC BY-SA 4.0) contains Polish trivia questions with passages from Polish Wikipedia that annotators marked as relevant or not. The full corpus has over 7 M passages, which is too large to embed on a laptop, so the evaluation uses a subset built from the test split:

| | |
|---|---|
| Questions | 956 of 1000 (44 have no relevant passage with a corpus id and are skipped) |
| Corpus | 50 883 passages: all 10 883 labeled passages of the test questions (relevant and hard negatives) + 40 000 random passages from the full corpus (seed 42) |
| Relevant passages per question | 4.67 on average (1–14) |
| Passage length | median 109, p95 157, max 324 tokens |

Each passage is indexed as one chunk (`max_tokens = 350`, no passage is split), with the article title prepended: `"{title}. {text}"`.

### Results

Test split, 956 questions, `intfloat/multilingual-e5-base`, Qdrant in local mode, measured on a laptop CPU. Latency is wall-clock time of one `search` call, including encoding the question for dense retrieval.

| Retriever | Acc@1 | Acc@5 | Acc@10 | MRR@10 | nDCG@10 | p50 [ms] | p95 [ms] |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.504 | 0.803 | 0.861 | 0.628 | 0.498 | 20.2 | 38.0 |
| Semantic | **0.673** | **0.932** | **0.978** | **0.781** | **0.684** | 36.0 | 50.7 |
| Hybrid (RRF, k = 60) | 0.639 | 0.895 | 0.960 | 0.747 | 0.634 | 67.9 | 102.5 |

Acc@k is the share of questions with at least one relevant passage in the top k (the "accuracy@k" used by the PolQA authors). nDCG@10 uses binary relevance and rewards finding several relevant passages, not just the first one.

**Observations**

- BM25 is much weaker on Polish: SQLite FTS5 has no Polish stemmer, so inflected forms ("Bombaju" vs "Bombaj") do not match.
- Equal-weight RRF lets the weaker ranking push good dense results down, so the hybrid loses to dense retrieval on every metric. Fusion helps when both retrievers are of similar quality and fail on different questions; here they are not.
- The hybrid's latency is the sum of both retrievers because they run one after the other.

**Caveats**

- The subset is easier than the full 7 M-passage corpus, so the numbers are not directly comparable with results reported on full PolQA.
- The 40 000 random passages were not annotated; a random passage that happens to answer a question counts as a miss.
- Qdrant runs in local mode (exact search over all vectors, no HNSW index), so dense-search latency is higher than with a Qdrant server.

### Reproduce

```bash
uv run python eval/download_polqa.py    # test.csv + passages.jsonl (~3.3 GB) into eval/data/
uv run python eval/build_subset.py      # corpus.jsonl + queries.jsonl
uv run python eval/index_corpus.py      # builds the SQLite and Qdrant index in eval/index/
uv run python eval/run_eval.py          # prints the table above
```

## Limitations

- No Polish stemming or lemmatisation for BM25.
- Writing to SQLite and Qdrant is not atomic; if indexing stops halfway, the stores can disagree. Re-indexing a document is idempotent and repairs it.
- Sentence splitting is a regex on `.`, `!`, `?`, so abbreviations such as "np." split sentences too early.

## Roadmap

- Weighted RRF (`w_r / (k + rank)`) tuned on the PolQA validation split, then reported once on the test split.
- Per question-type breakdown and error analysis: on which questions does BM25 find the answer and dense retrieval does not?
- Polish stemmer for BM25 and a re-run of the comparison.
- Paired bootstrap confidence intervals for the differences between retrievers.
- Move the FastAPI model-routing proxy into the package and add a CLI.

## Citation

Rybak, P., Przybyła, P., Ogrodniczuk, M. (2024). *PolQA: Polish Question Answering Dataset.* LREC-COLING 2024.