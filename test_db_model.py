from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.models import VectorParams, Distance, PointStruct
import numpy as np
from faker import Faker
from pprint import pprint

# zrobić z tego klase VectorDBModel


# instance client
client = QdrantClient(host="localhost", port=6333)

my_collection = "first_collection1"

# checking if collection already exists, if not creating new one
if not client.collection_exists(my_collection):
    client.create_collection(
        collection_name=my_collection,
        vectors_config=VectorParams(size=100, distance=models.Distance.COSINE)
    )

# generating sample data
data = np.random.uniform(low=-1.0, high=1.0, size=(100, 100))
fake_something = Faker()

# inserting data to collection
client.upsert(
    collection_name=my_collection,
    points=[
        PointStruct(
            id=idx,
            vector=vec,
            payload={
                "artist": fake_something.name(),
                "song": " ".join(fake_something.words()),
                "url_song": fake_something.url(),
                "year": fake_something.year(),
                "country": fake_something.country(),                
            }
        )
        for idx, vec in enumerate(data)
    ]
)

# taking some vectors
result = client.retrieve(
    collection_name=my_collection,
    ids=[10,14,50],
    with_vectors=True
)
print("Sample points:")
pprint(result)

query_vector = np.random.uniform(low=-1.0, high=1.0, size=(1, 100)).tolist()

result = client.query_points(
    collection_name=my_collection,
    query=query_vector[0],
    limit=5,
    with_payload=True,
    with_vectors=True
)
print("Points from query:")
pprint(result)

print(len(result.points))



