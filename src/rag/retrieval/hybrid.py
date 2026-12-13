from rag.models import SearchHit
from rag.retrieval.base import Retriever



class HybridRetriever:
    name = "hybrid"
    
    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, candidates: int = 50):
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.candidates = candidates


    def search(self, query: str, limit: int) -> list[SearchHit]:
        if limit <= 0:
            return []
        
        scores: dict[tuple[str, int], float] = {}
        first_hit: dict[tuple[str, int], SearchHit] = {}

        for retriever in self.retrievers:
            for rank, hit in enumerate(retriever.search(query, self.candidates), start=1):
                key = (hit.doc_name, hit.chunk_id)
                scores[key] = scores.get(key, 0.0) + 1 / (self.rrf_k + rank)
                first_hit.setdefault(key, hit)

        ranked = sorted(scores, key=lambda key: (-scores[key], key))
        return [
            SearchHit(doc_name=key[0], chunk_id=key[1], text=first_hit[key].text, score=scores[key])
            for key in ranked[:limit]
        ]
