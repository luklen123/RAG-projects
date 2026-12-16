import json
import logging
from pathlib import Path
from datetime import datetime, timezone
from qdrant_client import QdrantClient

from src.rag.ingest import Ingestor
from src.rag.config import settings
from src.rag.embeddings import Embedder
from src.rag.stores.vector_store import VectorStore
from src.rag.stores.keyword_store import KeywordStore



EVAL_DIR = Path(__file__).parent
CORPUS_FILE = Path(__file__).parent / "data" / "corpus.jsonl"
INDEX_DIR = Path(__file__).parent / "index"
DB_PATH = INDEX_DIR / "polqa.db"
INFO_PATH = INDEX_DIR / "index_info.json"
COLLECTION = "polqa"
MAX_TOKENS = 350
OVERLAP = 0


def reset_index(client: QdrantClient) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    for suffix in ["", "-wal", "-shm"]:
        Path(f"{DB_PATH}{suffix}").unlink(missing_ok=True)

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)


def load_corpus(path: Path) -> list[tuple[str, str]]:
    passages = []
    with open(CORPUS_FILE, encoding="utf-8") as f:
        for line in f:
            passage = json.loads(line)
            passages.append((passage["id"], f"{passage['title']}. {passage['text']}"))

    return passages 


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    
    qdrant_client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
    reset_index(qdrant_client)

    keyword_store = KeywordStore(str(DB_PATH))
    embedder = Embedder(settings.embedding_model)
    vector_store = VectorStore(qdrant_client, COLLECTION, embedder.dimension)
    ingestor = Ingestor(keyword_store, vector_store, embedder, max_tokens=MAX_TOKENS, overlap=OVERLAP)

    documents = load_corpus(CORPUS_FILE)
    n_chunks = ingestor.ingest_many(documents, batch_size=256, replace=False)

    n_keyword, n_vector = keyword_store.count(), vector_store.count()
    print(f"documents: {len(documents)}, chunks: {n_chunks}, sqlite: {n_keyword}, qdrant: {n_vector}")
    if not n_keyword == n_vector == n_chunks:
        raise SystemExit("Stores are inconsistent.")

    INFO_PATH.write_text(json.dumps({
        "embedding_model": settings.embedding_model,
        "max_tokens": MAX_TOKENS,
        "overlap": OVERLAP,
        "documents": len(documents),
        "chunks": n_chunks,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    keyword_store.close()    


if __name__ == "__main__":
    main()