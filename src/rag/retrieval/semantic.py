from rag.retrieval.semantic_store import VectorStore
from rag.embeddings import Embedder
from rag.models import SearchHit



class SemanticRetriever:
    name = "semantic"

    def __init__(self, embedder: Embedder, store: VectorStore):
        self.store = store
        self.embedder = embedder

    def search(self, query: str, limit: int) -> list[SearchHit]:
        query = query.strip()

        if not query or limit <= 0:
            return []

        query_vector = self.embedder.encode_query(query)
        return self.store.search(query_vector, limit)