
import json
from pathlib import Path


def evaluate_retriever(
    retriever,
    benchmark_path: str | Path = "data/evaluation/retrieval_benchmark_v2.json",
    k_values: tuple[int, ...] = (1, 3, 5, 10),
) -> dict:
    """
    Evaluate a retriever against a benchmark of relevant chunk IDs.

    Metrics:
        MRR: Mean Reciprocal Rank of the first relevant result.
        Hit@K: Fraction of queries with at least one relevant result in top K.
        Recall@K: Mean fraction of relevant chunks retrieved in top K.
    """

    benchmark_path = Path(benchmark_path)

    if not benchmark_path.exists():
        raise FileNotFoundError(
            f"Benchmark file not found: {benchmark_path}"
        )

    if not k_values or any(k < 1 for k in k_values):
        raise ValueError("All k values must be positive integers.")

    if len(set(k_values)) != len(k_values):
        raise ValueError("K values must be unique.")

    benchmark = json.loads(benchmark_path.read_text())

    if not isinstance(benchmark, list) or not benchmark:
        raise ValueError("Benchmark must be a non-empty list.")

    corpus_ids = set(retriever.chunk_ids)

    query_results = []
    reciprocal_ranks = []
    first_relevant_ranks = []

    hits = {k: [] for k in k_values}
    recalls = {k: [] for k in k_values}

    seen_query_ids = set()
    total_relevance_labels = 0

    for record in benchmark:
        query_id = record["query_id"]
        query = record["query"]
        relevant_ids = set(record["relevant_chunk_ids"])

        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate query ID: {query_id}")

        seen_query_ids.add(query_id)

        if not query.strip():
            raise ValueError(f"Empty query: {query_id}")

        if not relevant_ids:
            raise ValueError(
                f"Query {query_id} has no relevant chunk IDs."
            )

        unknown_ids = relevant_ids - corpus_ids

        if unknown_ids:
            raise ValueError(
                f"Query {query_id} references unknown chunks: "
                f"{sorted(unknown_ids)}"
            )

        total_relevance_labels += len(relevant_ids)

        # Retrieve the complete corpus so all K metrics are valid.
        results = retriever.retrieve(
            query,
            top_k=len(retriever.chunk_ids),
        )

        ranked_ids = [
            result["chunk_id"] for result in results
        ]

        if len(ranked_ids) != len(corpus_ids):
            raise ValueError(
                f"Incomplete ranking returned for {query_id}."
            )

        relevant_ranks = [
            rank
            for rank, chunk_id in enumerate(ranked_ids, start=1)
            if chunk_id in relevant_ids
        ]

        if not relevant_ranks:
            raise ValueError(
                f"No relevant chunks retrieved for {query_id}."
            )

        first_rank = relevant_ranks[0]
        reciprocal_rank = 1.0 / first_rank

        reciprocal_ranks.append(reciprocal_rank)
        first_relevant_ranks.append(first_rank)

        query_metrics = {
            "query_id": query_id,
            "query": query,
            "relevant_count": len(relevant_ids),
            "first_relevant_rank": first_rank,
            "reciprocal_rank": reciprocal_rank,
            "top_10": ranked_ids[:10],
        }

        for k in k_values:
            retrieved_relevant = len(
                set(ranked_ids[:k]) & relevant_ids
            )

            hits[k].append(
                1.0 if retrieved_relevant > 0 else 0.0
            )

            recalls[k].append(
                retrieved_relevant / len(relevant_ids)
            )

            query_metrics[f"hit_at_{k}"] = (
                retrieved_relevant > 0
            )

            query_metrics[f"recall_at_{k}"] = (
                retrieved_relevant / len(relevant_ids)
            )

        query_results.append(query_metrics)

        print(
            f"Evaluated {query_id}: "
            f"first relevant rank = {first_rank}"
        )

    summary = {
        "num_queries": len(benchmark),
        "total_relevance_labels": total_relevance_labels,
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "mean_first_relevant_rank": (
            sum(first_relevant_ranks) / len(first_relevant_ranks)
        ),
    }

    for k in k_values:
        summary[f"hit_at_{k}"] = (
            sum(hits[k]) / len(hits[k])
        )

        summary[f"recall_at_{k}"] = (
            sum(recalls[k]) / len(recalls[k])
        )

    return {
        "summary": summary,
        "query_results": query_results,
    }
