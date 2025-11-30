from embedding_model import EmbeddingModel
from chunking_model import ChunkingModel
from pprint import pprint

text = '''
W małym miasteczku nad rzeką mieszkała pani Irena, znana wszystkim jako lokalna zielarka. Od ponad trzydziestu lat zajmowała się zbieraniem ziół, przygotowywaniem naparów oraz pomaganiem mieszkańcom w drobnych dolegliwościach. Każdego ranka można ją było zobaczyć z wiklinowym koszem, jak wędrowała na łąki za miastem, gdzie rosły najcenniejsze rośliny lecznicze.

Jednak w ostatnich miesiącach pani Irena zaczęła przygotowywać coś nowego — mieszankę ziół, która miała wspierać odporność w okresie jesiennym. Mieszkańcy byli bardzo zaciekawieni, ale zielarka uparła się, że najpierw dokładnie ją przetestuje. Codziennie zapisywała swoje obserwacje w zeszycie: które zioła najlepiej się uzupełniają, jakie proporcje są najskuteczniejsze i jak wpływają na samopoczucie.

Po kilku tygodniach badań zaprosiła mieszkańców na małą prezentację przed swoim domem. Wyjaśniła, w jaki sposób powstawała mieszanka, i rozdawała każdemu po małej buteleczce. Ludzie docenili jej staranność i zaangażowanie. Wkrótce mieszanka stała się tak popularna, że zaczęto o niej mówić w sąsiednich miejscowościach.
'''

ch_model = ChunkingModel()
em_model = EmbeddingModel()
chunks = ch_model.sentence(text, "Tekst#1", 60)
pprint(chunks)
chunks_emb = []
for c in chunks:
    temp = c['content']
    chunks_emb.append(em_model.encode(temp))

query = "Dlaczego mieszkańcy byli zainteresowani nową mieszanką ziół?"
em_query = em_model.encode(query, True)

for i, c in enumerate(chunks):
    print(f"SCORE: {em_model.cos_sim(em_query, chunks_emb[i])}")
    print(f"Text: {chunks[i]['content']}")
    print("------------------")

