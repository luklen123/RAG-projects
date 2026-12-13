from typing import Protocol

from rag.models import Chunk, SearchHit


class Retriever(Protocol):
    name: str

    def search(self, query: str, limit: int) -> list[SearchHit]: ...
        