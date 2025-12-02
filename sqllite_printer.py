import sqlite3
from pprint import pprint

conn = sqlite3.connect("opowiadanie.db")
cursor = conn.cursor()

cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
print("Tabele:", cursor.fetchall())

cursor.execute("SELECT * FROM docs;")
rows = cursor.fetchall()
pprint(rows)

conn.close()
