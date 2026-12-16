import torch
from sentence_transformers import SentenceTransformer



class Embedder:
    def __init__(self, model_name: str, device: str | None = None):

        if device is None:
            if torch.cuda.is_available(): 
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name


    def _encode(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts: return []

        return self.model.encode(
            [prefix + text for text in texts],
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True
        ).tolist()
    

    def encode_query(self, texts: str) -> list[float]:
        return self.encode_queries([texts])[0]

    def encode_queries(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, prefix="query: ")


    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, prefix="passage: ")


    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer(text, add_special_tokens=False)["input_ids"])
    

    @property
    def dimension(self) -> int:
        return self.model.get_embedding_dimension()


    @property
    def max_tokens(self) -> int:
        return self.model.max_seq_length

