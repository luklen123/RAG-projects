"""Evaluates BM25, semantic and hybrid retrieval on the PolQA test subset.

Run index_corpus.py first, then:
    uv run python eval/run_eval.py --max-queries 50   # quick check
    uv run python eval/run_eval.py                    # full run
"""

import argparse
import json
import time
from pathlib import Path

from qdrant_client import QdrantClient
from tabulate import tabulate

from rag.config import settings
from rag.embeddings import Embedder
from rag.evaluation import (
    accuracy_at_k,
    first_relevant_rank,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    unique_doc_names,
)
from rag.retrieval.base import Retriever
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.semantic import SemanticRetriever
from rag.stores.keyword_store import KeywordStore
from rag.stores.vector_store import VectorStore

EVAL_DIR = Path(__file__).parent
QUERIES_FILE = EVAL_DIR / "data" / "queries.jsonl"
INDEX_DIR = EVAL_DIR / "index"
DB_PATH = INDEX_DIR / "polqa.db"
INFO_PATH = INDEX_DIR / "index_info.json"
COLLECTION = "polqa"
FETCH = 30   # results requested from a retriever
K = 10       # cut-off for the metrics
RRF_K = 60
CANDIDATES = 50


def load_queries(path: Path) -> list[dict]:
    queries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            query = json.loads(line)
            query["relevant_ids"] = set(query["relevant_ids"])
            queries.append(query)
    return queries


def open_index(embedder: Embedder, client: QdrantClient) -> tuple[KeywordStore, VectorStore]:
    if not INFO_PATH.exists():
        raise SystemExit(f"{INFO_PATH} not found. Run eval/index_corpus.py first.")
    info = json.loads(INFO_PATH.read_text(encoding="utf-8"))

    if info["embedding_model"] != embedder.model_name:
        raise SystemExit(
            f"Embedding model mismatch: index was built with {info['embedding_model']}, "
            f"current model is {embedder.model_name}. Rerun eval/index_corpus.py."
        )

    keyword_store = KeywordStore(str(DB_PATH))
    vector_store = VectorStore(client, COLLECTION, embedder.dimension)

    expected = info["chunks"]
    n_keyword, n_vector = keyword_store.count(), vector_store.count()
    if not n_keyword == n_vector == expected:
        raise SystemExit(
            f"Index is inconsistent: sqlite {n_keyword}, qdrant {n_vector}, index_info {expected}. "
            "Rerun eval/index_corpus.py."
        )
    return keyword_store, vector_store


def evaluate(retriever: Retriever, queries: list[dict]) -> list[dict]:
    if queries:
        retriever.search(queries[0]["question"], limit=FETCH)  # warm-up, not measured

    results = []
    for q in queries:
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], limit=FETCH)
        latency_ms = (time.perf_counter() - t0) * 1000

        relevant = q["relevant_ids"]
        ranked = unique_doc_names(hits)[:K]
        results.append({
            "qid": q["qid"],
            "question_type": q["question_type"],
            "entity_type": q["entity_type"],
            "rank": first_relevant_rank(ranked, relevant),
            "acc@1": accuracy_at_k(ranked, relevant, 1),
            "acc@5": accuracy_at_k(ranked, relevant, 5),
            f"acc@{K}": accuracy_at_k(ranked, relevant, K),
            f"mrr@{K}": mrr_at_k(ranked, relevant, K),
            f"ndcg@{K}": ndcg_at_k(ranked, relevant, K),
            "latency_ms": latency_ms,
            "top3": ranked[:3],
        })
    return results


def summarize(records: list[dict]) -> dict:
    if not records:
        raise ValueError("no records to summarize")

    n = len(records)
    latencies = [r["latency_ms"] for r in records]
    summary = {"queries": n}
    for metric in ("acc@1", "acc@5", f"acc@{K}", f"mrr@{K}", f"ndcg@{K}"):
        summary[metric] = sum(r[metric] for r in records) / n
    summary["p50"] = percentile(latencies, 50)
    summary["p95"] = percentile(latencies, 95)
    return summary


def print_table(summaries: dict[str, dict]) -> None:
    headers = ["Retriever", "Queries", "Acc@1", "Acc@5", f"Acc@{K}", f"MRR@{K}", f"nDCG@{K}", "p50 [ms]", "p95 [ms]"]
    rows = [
        [
            name,
            s["queries"],
            f"{s['acc@1']:.3f}",
            f"{s['acc@5']:.3f}",
            f"{s[f'acc@{K}']:.3f}",
            f"{s[f'mrr@{K}']:.3f}",
            f"{s[f'ndcg@{K}']:.3f}",
            f"{s['p50']:.1f}",
            f"{s['p95']:.1f}",
        ]
        for name, s in summaries.items()
    ]
    print(tabulate(rows, headers=headers, tablefmt="github"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-queries", type=int, default=None, help="evaluate only the first N queries")
    args = parser.parse_args()

    queries = load_queries(QUERIES_FILE)
    if args.max_queries is not None:
        queries = queries[: args.max_queries]
    if not queries:
        raise SystemExit("No queries to evaluate.")

    embedder = Embedder(settings.embedding_model)
    client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    keyword_store, vector_store = open_index(embedder, client)

    bm25 = BM25Retriever(keyword_store)
    semantic = SemanticRetriever(store=vector_store, embedder=embedder)
    hybrid = HybridRetriever([bm25, semantic], rrf_k=RRF_K, candidates=CANDIDATES)

    summaries = {}
    for retriever in (bm25, semantic, hybrid):
        print(f"Evaluating {retriever.name} on {len(queries)} queries...")
        records = evaluate(retriever, queries)
        summaries[retriever.name] = summarize(records)

    print()
    print_table(summaries)
    keyword_store.close()


if __name__ == "__main__":
    main()