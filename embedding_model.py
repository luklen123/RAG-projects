from sentence_transformers import SentenceTransformer
import torch
import torch.nn.functional as F


class EmbeddingModel:
    def __init__(self, model_name="intfloat/e5-base-v2"):
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as e:
            print(f"Error initializing model '{model_name}': {e}")
            print("Falling back to default model: intfloat/e5-base-v2")
            self.model = SentenceTransformer("intfloat/e5-base-v2")

    def cos_sim(self, vec1, vec2):
        return F.cosine_similarity(vec1, vec2, dim=0)

    def encode(self, text, query=False):
        # works for str and arr[str]
        if query:
            if isinstance(text, str):
                text = f"passage: {text}"
            else:
                text = [f"passage: {t}" for t in text]
        else:
            if isinstance(text, str):
                text = f"query: {text}"
            else:
                text = [f"query: {t}" for t in text]            

        return self.model.encode(text, convert_to_tensor=True)

"""
model = EmbeddingModel("intfloat/e5-base-v2")

text1 = "Jaki kolor włosów ma Maja?"
text2 = "Maja jest blondynką"
text3 = "Karolina chodzi do szkoły podstawowej"

emb1 = model.encode(text1)
emb2 = model.encode(text2)
emb3 = model.encode(text3)
print(emb1.shape)

print("sim(1,2):", model.cos_sim(emb1, emb2).item())
print("sim(1,3):", model.cos_sim(emb1, emb3).item())
"""

