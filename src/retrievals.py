
import json
import re
from pathlib import Path

import joblib
import numpy as np

from src.vector_store import DenseVectorStore


class HybridRetriever:
    """Combine BGE-M3 dense retrieval with a saved BM25 index."""

    def __init__(
        self,
        embedder,
        vector_store: DenseVectorStore,
        bm25_index,
        chunks: list[dict],
        metadata: list[dict],
        chunk_ids: list[str],
        bm25_config: dict,
        retrieval_config: dict,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.chunk_ids = chunk_ids

        self.chunks_by_id = {
            chunk["chunk_id"]: chunk for chunk in chunks
        }

        self.metadata_by_id = {
            item["chunk_id"]: item for item in metadata
        }

        self.token_pattern = re.compile(
            bm25_config["tokenizer_pattern"],
            flags=bm25_config["tokenizer_flags"],
        )

        self.k1 = bm25_config["k1"]
        self.b = bm25_config["b"]

        fusion = retrieval_config["hybrid_fusion"]
        self.dense_weight = fusion["dense_weight"]
        self.bm25_weight = fusion["bm25_weight"]

        if not np.isclose(
            self.dense_weight + self.bm25_weight, 1.0
        ):
            raise ValueError("Hybrid weights must sum to 1.")

        self._validate_artifacts()

    @classmethod
    def from_artifacts(
        cls,
        embedder,
        artifact_dir: str | Path = "data/artifacts",
    ):
        """Load all saved retrieval artifacts."""

        artifact_dir = Path(artifact_dir)

        chunks = json.loads(
            (artifact_dir / "chunks.json").read_text()
        )

        metadata = json.loads(
            (artifact_dir / "chunk_metadata.json").read_text()
        )

        chunk_ids = json.loads(
            (artifact_dir / "chunk_ids.json").read_text()
        )

        bm25_config = json.loads(
            (artifact_dir / "bm25_config.json").read_text()
        )

        retrieval_config = json.loads(
            (artifact_dir / "retrieval_config.json").read_text()
        )

        bm25_index = joblib.load(
            artifact_dir / "bm25_index.joblib"
        )

        vector_store = DenseVectorStore.from_artifacts(
            artifact_dir
        )

        return cls(
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
            chunks=chunks,
            metadata=metadata,
            chunk_ids=chunk_ids,
            bm25_config=bm25_config,
            retrieval_config=retrieval_config,
        )

    def _validate_artifacts(self):
        """Ensure all retrieval artifacts refer to the same corpus."""

        if self.chunk_ids != self.vector_store.chunk_ids:
            raise ValueError(
                "Chunk ordering differs from vector store ordering."
            )

        if len(self.chunks_by_id) != len(self.chunk_ids):
            raise ValueError("Chunk records are missing or duplicated.")

        if len(self.metadata_by_id) != len(self.chunk_ids):
            raise ValueError("Metadata records are missing or duplicated.")

        if set(self.chunks_by_id) != set(self.chunk_ids):
            raise ValueError("Chunk IDs do not match corpus IDs.")

        if set(self.metadata_by_id) != set(self.chunk_ids):
            raise ValueError("Metadata IDs do not match corpus IDs.")

        if len(self.bm25_index.doc_len) != len(self.chunk_ids):
            raise ValueError("BM25 index size does not match corpus.")

        if self.vector_store.dimension != self.embedder.dimension:
            raise ValueError("Embedder and vector dimensions differ.")

    def tokenize(self, text: str) -> list[str]:
        """Apply the original BM25 tokenizer."""

        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        return self.token_pattern.findall(text.lower())

    @staticmethod
    def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
        """Normalize one query's scores to the range [0, 1]."""

        minimum = np.min(scores)
        maximum = np.max(scores)

        if np.isclose(maximum, minimum):
            return np.zeros_like(scores, dtype=np.float32)

        return (
            (scores - minimum) / (maximum - minimum)
        ).astype(np.float32)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        """Perform dense, lexical, and hybrid retrieval."""

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        # 1. Encode the query.
        query_embedding = self.embedder.encode_query(query)

        # 2. Calculate dense scores against every document.
        dense_scores = (
            self.vector_store.embeddings @ query_embedding
        )

        # 3. Calculate BM25 scores against every document.
        query_tokens = self.tokenize(query)

        bm25_scores = np.asarray(
            self.bm25_index.get_scores(query_tokens),
            dtype=np.float32,
        )

        if len(dense_scores) != len(self.chunk_ids):
            raise ValueError("Unexpected dense score count.")

        if len(bm25_scores) != len(self.chunk_ids):
            raise ValueError("Unexpected BM25 score count.")

        # 4. Normalize each retrieval method independently.
        dense_normalized = self._min_max_normalize(dense_scores)
        bm25_normalized = self._min_max_normalize(bm25_scores)

        # 5. Apply the evaluated hybrid fusion formula.
        hybrid_scores = (
            self.dense_weight * dense_normalized
            + self.bm25_weight * bm25_normalized
        )

        # 6. Rank the entire corpus.
        ranked_indices = np.argsort(
            -hybrid_scores,
            kind="stable",
        )[:min(top_k, len(self.chunk_ids))]

        results = []

        for rank, index in enumerate(ranked_indices, start=1):
            chunk_id = self.chunk_ids[index]

            results.append(
                {
                    "rank": rank,
                    "chunk_id": chunk_id,
                    "score": float(hybrid_scores[index]),
                    "dense_score": float(dense_scores[index]),
                    "bm25_score": float(bm25_scores[index]),
                    "dense_normalized": float(
                        dense_normalized[index]
                    ),
                    "bm25_normalized": float(
                        bm25_normalized[index]
                    ),
                    "chunk": self.chunks_by_id[chunk_id],
                    "metadata": self.metadata_by_id[chunk_id],
                }
            )

        return results
