from pathlib import Path
import logging

from rag.chunking import chunk_text
from rag.embeddings import Embedder
from rag.models import Chunk
from rag.stores.keyword_store import KeywordStore
from rag.stores.vector_store import VectorStore



TOKEN_MARGIN = 16

logger = logging.getLogger(__name__)

class Ingestor:

    def __init__(self, keyword_store: KeywordStore, vector_store: VectorStore, embedder: Embedder, max_tokens: int, overlap: int):
        limit = embedder.max_tokens - TOKEN_MARGIN
        if not 0 < max_tokens <= limit:
            raise ValueError(f"max_tokens must be between 1 and {limit}, got {max_tokens}")
        if not 0 <= overlap < max_tokens:
            raise ValueError(f"overlap must be between 0 and {max_tokens - 1}, got {overlap}")

        self.keyword_store = keyword_store
        self.vector_store = vector_store
        self.embedder = embedder
        self.max_tokens = max_tokens
        self.overlap = overlap


    def ingest_text(self, doc_name: str, text: str) -> int:
        chunks = chunk_text(text, doc_name, self.embedder.count_tokens, self.max_tokens, self.overlap)

        chunk_texts = [c.text for c in chunks]
        embeddings = self.embedder.encode_passages(chunk_texts)
        
        self.keyword_store.delete_document(doc_name)
        self.vector_store.delete_document(doc_name)

        if chunks:
            self.keyword_store.add_chunks(chunks)
            self.vector_store.add_chunks(chunks, embeddings)
            logger.info("Ingested %s: %d chunks", doc_name, len(chunks))
        return len(chunks)

    def ingest_many(self, documents: list[tuple[str, str]], batch_size: int = 256, replace: bool = True) -> int:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
    
        total_chunks = 0
        for start in range(0, len(documents), batch_size):
            batch = documents[start:start + batch_size]

            chunks = []
            for doc_name, text in batch:
                chunks.extend(chunk_text(text, doc_name, self.embedder.count_tokens, self.max_tokens, self.overlap))

            embeddings = self.embedder.encode_passages([c.text for c in chunks])

            if replace:
                for doc_name, _ in batch:
                    self.keyword_store.delete_document(doc_name)
                    self.vector_store.delete_document(doc_name)

            if chunks:
                self.keyword_store.add_chunks(chunks)
                self.vector_store.add_chunks(chunks, embeddings)

            
            total_chunks += len(chunks)
            logger.info("Ingested %d / %d documents", min(start + batch_size, len(documents)), len(documents))

        return total_chunks

                



 


    def ingest_file(self, path: str | Path, doc_name: str | None = None) -> int:
        path = Path(path)
        if doc_name is None:
            doc_name = path.name

        text = path.read_text(encoding="utf-8-sig")
        return self.ingest_text(doc_name, text) 


    def ingest_dir(self, root: str | Path, pattern: str = "**/*.txt") -> dict[str, int]:
        root = Path(root)
        result: dict[str, int] = {}

        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue

            doc_name = path.relative_to(root).as_posix()
            result[doc_name] = self.ingest_file(path, doc_name)

        return result
