
import json
from pathlib import Path

import numpy as np


class DenseVectorStore:
    """Search a precomputed normalized dense embedding matrix."""

    def __init__(
        self,
        embeddings: np.ndarray,
        chunk_ids: list[str],
    ):
        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix.")

        if len(chunk_ids) != embeddings.shape[0]:
            raise ValueError(
                "Number of chunk IDs must match embedding rows."
            )

        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Chunk IDs must be unique.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain non-finite values.")

        norms = np.linalg.norm(embeddings, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError(
                "Document embeddings must be normalized."
            )

        self.embeddings = embeddings
        self.chunk_ids = chunk_ids
        self.dimension = embeddings.shape[1]

    @classmethod
    def from_artifacts(
        cls,
        artifact_dir: str | Path = "data/artifacts",
    ):
        """Load the saved embedding matrix and its chunk ordering."""

        artifact_dir = Path(artifact_dir)

        embeddings = np.load(
            artifact_dir / "bge_m3_enriched_embeddings.npy"
        )

        chunk_ids = json.loads(
            (artifact_dir / "chunk_ids.json").read_text()
        )

        return cls(
            embeddings=embeddings,
            chunk_ids=chunk_ids,
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        """Return the highest-scoring chunks for a query vector."""

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if query_embedding.ndim != 1:
            raise ValueError("Query embedding must be 1D.")

        if query_embedding.shape[0] != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, "
                f"received {query_embedding.shape[0]}."
            )

        if not np.isfinite(query_embedding).all():
            raise ValueError("Query embedding contains non-finite values.")

        query_norm = np.linalg.norm(query_embedding)

        if not np.isclose(query_norm, 1.0, atol=1e-4):
            raise ValueError("Query embedding must be normalized.")

        scores = self.embeddings @ query_embedding

        ranked_indices = np.argsort(
            -scores,
            kind="stable",
        )[:min(top_k, len(self.chunk_ids))]

        results = []

        for rank, index in enumerate(ranked_indices, start=1):
            results.append(
                {
                    "rank": rank,
                    "chunk_id": self.chunk_ids[index],
                    "score": float(scores[index]),
                    "index": int(index),
                }
            )

        return results
