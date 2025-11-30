from db_model import DBModel

model = DBModel("texts")

chunks = [
    ("plik1.pdf", 0, "fragment"),
    ("plik1.pdf", 1, "fragment drugi"),
    ("plik2.pdf", 2, "drugi"),
]

model.add_records(chunks)
model.search("fragment")
print("-------------")
model.searchbm25("fragment")
model.searchbm25("drugi")
model.searchbm25("drugi fragment")

