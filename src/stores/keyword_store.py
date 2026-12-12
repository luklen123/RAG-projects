import sqlite3

from rag.models import Chunk, SearchHit



class KeywordStore:
    def __init__(self, path: str):
        self.path = path
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("pragma journal_mode=WAL;")
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(
                doc_name UNINDEXED,
                chunk_id UNINDEXED, 
                text, 
                tokenize = 'unicode61 remove_diacritics 2'
            );
            """
        )
        self.conn.commit()


    def add_chunks(self, chunks: list[Chunk]) -> None:
        self.conn.executemany(
            "INSERT INTO docs(doc_name, chunk_id, text) VALUES (?, ?, ?);",
            [(chunk.doc_name, chunk.chunk_id, chunk.text) for chunk in chunks]
        )
        self.conn.commit()


    def delete_document(self, doc_name: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM docs WHERE doc_name = ?;", (doc_name,))


    def search(self, query: str, limit: int) -> list[SearchHit]:
        if not query.strip():
            return []
        
        fts5_query = self._process_query(query)
        rows = self.conn.execute(
            """
            SELECT doc_name, chunk_id, text, -bm25(docs) AS score
            FROM docs 
            WHERE docs MATCH ? 
            ORDER BY score DESC
            LIMIT ?
            """, 
            (fts5_query, limit)
        ).fetchall()

        return [SearchHit(doc_name=row['doc_name'], chunk_id=row['chunk_id'], text=row['text'], score=row['score']) for row in rows]

    
    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]


    def close(self) -> None:
        self.conn.close()


    def __enter__(self):
        return self


    def __exit__(self, exc_type, exc, tb):
        self.close()


    def _process_query(self, query: str) -> str:
        words = query.split()
        return " OR ".join('"' + w.replace('"', '""') + '"' for w in words)

