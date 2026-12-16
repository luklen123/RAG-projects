from rag.models import SearchHit
from rag.stores.keyword_store import KeywordStore



class BM25Retriever:
    name = "bm25"

    def __init__(self, store: KeywordStore):
        self.store = store 

    def search(self, query: str, limit: int) -> list[SearchHit]:
        return self.store.search(query, limit)