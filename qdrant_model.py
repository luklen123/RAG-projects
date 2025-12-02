from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.models import VectorParams, Distance, PointStruct

class QdrantDB:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.client = QdrantClient(host=self.host, port=self.port)

    def create_collection(self, collection_name, vector_size):
        if vector_size <= 0:
            raise ValueError()
        
        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=models.Distance.COSINE)
            )
    
    def add_records(self, collection_name, emb_vectors):
        if not self.client.collection_exists(collection_name):
            return 
        self.client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=idx,
                    vector=vec,
                    payload={
                        "document_name": collection_name,
                        "chunk_id": idx,
                    }
                )
                for idx, vec in enumerate(emb_vectors)
            ]
        )

    def get_records(self, collection_name, idx):
        if not self.client.collection_exists(collection_name):
            return
        
        if not isinstance(idx, list):
            idx = [idx]

        results = self.client.query_points(
            collection_name=collection_name,
            ids=idx,
            with_vectors=True
        )
        return results
    
    def get_sim_points(self, collection_name, query_vector, limit=5, with_payload=True, with_vectors=False):
        if not self.client.collection_exists(collection_name):
            return
        results = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=limit,
            with_payload=with_payload,
            with_vectors=with_vectors
        )
        return results



