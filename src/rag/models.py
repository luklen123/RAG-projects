from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chunk:
    doc_name: str
    chunk_id: int
    text: str


@dataclass(frozen=True, slots=True)
class SearchHit:
    doc_name: str
    chunk_id: int
    text: str
    score: float