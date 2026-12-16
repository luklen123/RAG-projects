import uuid
from qdrant_client import QdrantClient, models
from qdrant_client.models import PointStruct, VectorParams

from rag.models import Chunk, SearchHit
from src.rag.config import settings



INSERT_BATCH_SIZE = settings.insert_batch_size
NAMESPACE = uuid.UUID("6f1c2b7e-4d3a-4c8e-9b2f-1a5d7e9c0b34")


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, vector_size: int):
        if vector_size <= 0:
            raise ValueError("Vector size must be greater than 0.")

        if not client.collection_exists(collection):
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=vector_size, distance=models.Distance.COSINE)
            )
        else:
            existing_size = client.get_collection(collection).config.params.vectors.size
            if existing_size != vector_size:
                raise ValueError(f"Existing collection '{collection}' has a different vector size ({existing_size}) than the provided vector size ({vector_size}).")

        client.create_payload_index(
            collection_name=collection,
            field_name="doc_name",
            field_schema=models.PayloadSchemaType.KEYWORD
        )

        self.client = client
        self.vector_size = vector_size
        self.collection = collection

        
    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        point_batch = []

        if len(chunks) != len(vectors):
            raise ValueError("The number of chunks and vectors must be the same.")

        for chunk, vector in zip(chunks, vectors):
            if len(vector) != self.vector_size:
                raise ValueError(f"Vector size mismatch for chunk '{chunk.chunk_id}'. Expected {self.vector_size}, got {len(vector)}.")

            point_batch.append(
                PointStruct(
                    id=uuid.uuid5(NAMESPACE, f"{chunk.doc_name}:{chunk.chunk_id}"),
                    vector=vector,
                    payload={
                        "doc_name": chunk.doc_name,
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text
                    }
                )
            )

            if len(point_batch) >= INSERT_BATCH_SIZE:
                self.client.upsert(
                    collection_name=self.collection,
                    points=point_batch
                )
                point_batch = []

        if point_batch:
            self.client.upsert(
                collection_name=self.collection,
                points=point_batch
            )


    def _doc_filter(self, doc_name: str) -> models.Filter:
        return models.Filter(
            must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=doc_name))]
        )

    def delete_document(self, doc_name: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(filter=self._doc_filter(doc_name))
        )


    def search(self, query_vector: list[float], limit: int, doc_name: str | None = None) -> list[SearchHit]:
        if len(query_vector) != self.vector_size:
            raise ValueError(f"Query vector size mismatch. Expected {self.vector_size}, got {len(query_vector)}.")

        query_filter = self._doc_filter(doc_name) if doc_name else None
        
        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=limit,
            with_payload=True,
            query_filter=query_filter,
        )

        search_hits = []
        for point in response.points:
            payload = point.payload
            search_hits.append(
                SearchHit(
                    doc_name=payload["doc_name"],
                    chunk_id=payload["chunk_id"],
                    text=payload["text"],
                    score=point.score
                )
            )

        return search_hits


    def count(self) -> int:
        return self.client.count(collection_name=self.collection, exact=True).count


    def close(self) -> None:
        self.client.close()


    def __enter__(self):
        return self


    def __exit__(self, exc_type, exc, tb):
        self.close()
