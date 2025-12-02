# Testing all classes correctnesss
from chunking_model import ChunkingModel
from db_model import DBModel
from embedding_model import EmbeddingModel
from qdrant_model import QdrantDB

import os
from pprint import pprint


def insert_docs(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read() 

    file_name = os.path.splitext(os.path.basename(file_path))[0]
    chunk_model = ChunkingModel()


    chunks = chunk_model.sentence(text, file_name, 300, 0)
    tuple_chunks = [tuple(chunk.values()) for chunk in chunks]


    db_model = DBModel(file_name)
    db_model.add_records(tuple_chunks)

    chunk_text = [chunk['content'] for chunk in chunks]
    emb_model = EmbeddingModel()
    emb_chunks = emb_model.encode(chunk_text)

    qdrant_model = QdrantDB("localhost", 6333)
    qdrant_model.create_collection(file_name, 768)
    qdrant_model.add_records(file_name, emb_chunks)
    
    #add embedding and vector database

def find_context(query, doc_name):
    db_model = DBModel(doc_name)
    qdrant = QdrantDB("localhost", 6333)
    emb_model = EmbeddingModel()
    emb_query = emb_chunks = emb_model.encode(query, True).tolist()
    k_results = db_model.bm25(query)
    s_results = qdrant.get_sim_points(doc_name, emb_query, 10, True)
    print("Keyword Search")
    pprint(k_results)
    print("Semantic Search")
    pprint(s_results)    




file = input()
insert_docs(file)
find_context("Co robił bohater 24 dnia?", "opowiadanie")




