from dbm import sqlite3

from models.chunk import Chunk, SearchHit



class KeywordStore:
    def __init__(self, path: str):
        self.path = path
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("pragma journal_mode=WAL;")
        self.conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS docs
            USING fts5(
                doc_name UNINDEXED,
                chunk_id UNINDEXED, 
                text
            );
        """)
        self.conn.tokenizer = 'unicode61 remove_diacritics 2'
        self.conn.commit()


    def add_chunks(self, chunks: list[Chunk]) -> None:
        self.conn.executemany(
            "INSERT INTO docs(doc_name, chunk_id, text) VALUES (?, ?, ?);",
            [(chunk.doc_name, chunk.chunk_id, chunk.text) for chunk in chunks]
        )
        self.conn.commit()


    def delete_doument(self, doc_name: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM docs WHERE doc_name = ?;", (doc_name,))


    def search(self, query: str, limit: int) -> list[SearchHit]:
        pass


    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]


    def close(self) -> None:
        self.conn.close()


    