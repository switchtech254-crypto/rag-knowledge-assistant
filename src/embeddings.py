from sentence_transformers import SentenceTransformer
import numpy as np

class BGEEmbedder:
    """load BGE-M3 and generate normalized query embeddings"""

    def __init__(self, model_name: str="BAAI/bge-m3", device: str = "cpu"):
        self.model_name=model_name
        self.device=device

        self.model=SentenceTransformer(self.model_name, device=self.device)

        self.dimension = self.model.get_embedding_dimension()

    
    def encode_query(self, query: str) -> np.ndarray:
        """Encode one query into a normalized embedding vector"""

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        embedding = self.model.encode([query], batch_size=1,normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

        return np.asarray(embedding[0], dtype=np.float32)

