
import argparse
from pathlib import Path

from transformers import AutoTokenizer

from src.embeddings import BGEEmbedder
from src.generation import GeminiGenerator, answer_question
from src.ingestion.pipeline import run_ingestion
from src.retrievals import HybridRetriever


PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_ROOT / "data" / "artifacts"

TOKENIZER_NAME = "Qwen/Qwen3-4B-Instruct-2507"

CANDIDATE_DEPTH = 20
CONTEXT_BUDGET = 2000



def print_answer(result):
    """Display an answer, supporting sources, and available execution metrics."""

    print("\n" + "=" * 75)
    print("ANSWER")
    print("=" * 75)

    print(result["answer"])

    print("\n" + "-" * 75)
    print("CITATION VALIDATION")
    print("-" * 75)

    print(f"Answer type: {result.get('answer_type', 'Not available')}")
    print(
        f"Citation integrity: "
        f"{result.get('citation_integrity_passed', 'Not available')}"
    )

    invalid_citations = result.get("invalid_citations", [])
    if invalid_citations:
        print(f"Invalid citations: {invalid_citations}")

    print("\n" + "-" * 75)
    print("SUPPORTING SOURCES")
    print("-" * 75)

    source_map = result.get("source_map") or {}

    if not source_map:
        print("No supporting sources were included.")
    else:
        for source_id, source in source_map.items():
            document = source.get("document_name") or "Unknown document"
            section = source.get("section") or "Unspecified section"

            pages = source.get("pages") or []
            if isinstance(pages, (int, str)):
                pages = [pages]

            page_text = (
                ", ".join(str(page) for page in pages)
                if pages
                else "Not recorded"
            )

            print(
                f"[{source_id}] {document}\n"
                f"    Section: {section}\n"
                f"    Pages: {page_text}"
            )

    retrieval_results = result.get("retrieval_results") or []
    evidence = result.get("evidence") or result.get("selected_evidence") or []

    context_tokens = result.get(
        "token_count",
        result.get(
            "context_token_count",
            result.get("context_tokens", "Not available")
        )
    )

    context_budget = result.get("context_budget", "Not available")

    print("\n" + "-" * 75)
    print("EXECUTION DETAILS")
    print("-" * 75)

    print(f"Retrieval candidates: {len(retrieval_results)}")
    print(f"Evidence chunks included: {len(evidence)}")
    print(f"Context tokens: {context_tokens}/{context_budget}")

    timings = result.get("timings") or {}

    timing_aliases = {
        "Retrieval": ("retrieval", "retrieval_seconds", "retrieval_time"),
        "Context construction": ("context", "context_seconds", "context_time"),
        "Generation": ("generation", "generation_seconds", "generation_time"),
        "Total": ("total", "total_seconds", "total_time"),
    }

    for label, aliases in timing_aliases.items():
        value = next(
            (timings[key] for key in aliases if key in timings),
            None
        )

        if value is None:
            continue

        print(f"{label}: {value:.3f}s")

    # Also display timing fields if the implementation returns them
    # directly instead of inside a nested timings dictionary.
    for label, key in (
        ("Generation", "generation_seconds"),
        ("Tokens per second", "tokens_per_second"),
    ):
        if key in result:
            print(f"{label}: {result[key]:.3f}" +
                  (" tokens/s" if key == "tokens_per_second" else "s"))

    print("=" * 75)



def run_assistant():
    """Initialize the RAG system and start the interactive question loop."""

    print("\n" + "=" * 75)
    print("RAG KNOWLEDGE ASSISTANT")
    print("=" * 75)

    print("\n[1/4] Loading BGE-M3 embedding model...")

    embedder = BGEEmbedder()

    print("[2/4] Loading hybrid retrieval artifacts...")

    retriever = HybridRetriever.from_artifacts(
        embedder=embedder,
        artifact_dir=ARTIFACT_DIR
    )

    print("[3/4] Loading context-budget tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    print("[4/4] Initializing Gemini generator...")

    with GeminiGenerator() as generator:

        print("\nAssistant ready.")
        print("Ask questions about your indexed documents.")
        print("Enter 'exit' or 'quit' to stop.")

        try:
            while True:
                try:
                    query = input("\nYou: ").strip()

                except EOFError:
                    print("\nInput stream closed.")
                    break

                if not query:
                    continue

                if query.lower() in {"exit", "quit"}:
                    break

                try:
                    result = answer_question(
                        query=query,
                        retriever=retriever,
                        tokenizer=tokenizer,
                        generator=generator,
                        candidate_depth=CANDIDATE_DEPTH,
                        context_budget=CONTEXT_BUDGET
                    )

                    print_answer(result)

                except Exception as exc:
                    print("\n[ERROR] Unable to process this question.")
                    print(f"Details: {exc}")

        except KeyboardInterrupt:
            print("\n\nAssistant interrupted.")

    print("\nGemini client closed.")
    print("RAG Knowledge Assistant stopped.")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Knowledge Assistant"
    )

    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Run document ingestion instead of starting the assistant."
    )

    args = parser.parse_args()

    if args.ingest:
        print("Starting document ingestion...")
        run_ingestion()
        return 0

    run_assistant()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
