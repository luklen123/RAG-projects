import sqlite3
import re

class DBModel:
    def __init__(self, name):
        pattern = r'\.db$' 
        if re.search(pattern, name):
            self.db_name = name
        else:
            self.db_name = f"{name}.db"
        self.conn = sqlite3.connect(self.db_name)
        self.conn.enable_load_extension(True)
        self.conn.execute("pragma journal_mode=WAL;")
        self.conn.execute("""
CREATE VIRTUAL TABLE IF NOT EXISTS docs
USING fts5(
    doc_name UNINDEXED,
    chunk_id UNINDEXED, 
    text
);
""")
        self.conn.commit()
        self.conn.close()

    def add_records(self, records):
        self.conn = sqlite3.connect(self.db_name)
        self.cur = self.conn.cursor()
        self.cur.executemany("INSERT INTO docs(doc_name, chunk_id, text) VALUES (?, ?, ?);", records)
        self.conn.commit()
        self.conn.close()

    def search(self, query, limit=10):
        self.conn = sqlite3.connect(self.db_name)
        self.cur = self.conn.cursor()        
        self.cur.execute(f"""
SELECT 
    doc_name,
    chunk_id,
    text
FROM docs
WHERE docs MATCH ?
LIMIT {limit};
""", (query,))
        result = self.cur.fetchall()
        for r in result:
            print(r)
        self.conn.close()
        
    def searchbm25(self, query):
        self.conn = sqlite3.connect(self.db_name)
        self.cur = self.conn.cursor()
        safe_query = re.sub(r'[^a-zA-Z0-9ąćęłńóśżźĄĆĘŁŃÓŚŻŹ\s]', '', query)
        self.cur.execute(f"""
SELECT 
    doc_name,
    chunk_id,
    text,
    bm25(docs, 1.0, 0.75) AS score
FROM docs
WHERE docs MATCH '{safe_query}'
ORDER BY score DESC;
""")
        results = self.cur.fetchall()
        print(len(results))
        for doc, id, text, score in results:
            print(f"{doc}, {id}, {text}, SCORE:{score}")

        # zrobić funkcje roboczą która wyszukuje pojedyncze słowo w bazie
        # funkcja główna będzie odpalać tą roboczą i sumować wyniki z poszczególnych 
        # 
        # do zastanowienia się jest co robić z ujemnymi scorami dla dopasowan bo psuje to wszystko    


 