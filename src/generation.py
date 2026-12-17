
from typing import Any
import re
import time
import os

def get_chunk_section(metadata: dict) -> str:
    """Extract the most useful section label from chunk metadata."""

    section = metadata.get("section", {})

    if not isinstance(section, dict):
        return ""

    for key in (
        "current_heading",
        "document_section",
        "chapter_title",
        "chapter",
        "appendix_title",
        "appendix",
    ):
        value = section.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    hierarchy = section.get("hierarchy", [])

    if isinstance(hierarchy, list):
        return " > ".join(
            str(item).strip()
            for item in hierarchy
            if str(item).strip()
        )

    return ""


def format_evidence(
    chunk: dict,
    source_id: str,
    metadata: dict | None = None,
) -> str:
    """
    Format one retrieved chunk as LLM-readable evidence.

    The format follows the original Colab implementation.
    """

    if not isinstance(chunk, dict):
        raise TypeError("Chunk must be a dictionary.")

    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("Source ID must be a non-empty string.")

    metadata = metadata or {}

    document = chunk.get("document_name", "Unknown document")

    if not isinstance(document, str) or not document.strip():
        document = "Unknown document"

    section = get_chunk_section(metadata)

    content = chunk.get("text")

    if not isinstance(content, str):
        content = chunk.get("content", "")

    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            f"Chunk {chunk.get('chunk_id')} has no usable text."
        )

    lines = [
        f"[{source_id}]",
        f"Source: {source_id}",
        f"Document: {document}",
    ]

    if section:
        lines.append(f"Section: {section}")

    lines.extend([
        "Evidence:",
        content.strip(),
    ])

    return "\n".join(lines)


def build_context(
    retrieval_results: list[dict],
    tokenizer: Any,
    context_budget: int = 2000,
) -> dict:
    """
    Build a token-budgeted evidence context from retrieval results.

    Oversized candidates are skipped rather than truncated.

    Returns:
        context: Formatted evidence string.
        source_map: Citation ID to original chunk metadata.
        evidence: Details of included evidence.
        token_count: Number of tokens in the final context.
        skipped_chunk_ids: Chunks excluded by the budget.
    """

    if not isinstance(retrieval_results, list):
        raise TypeError("Retrieval results must be a list.")

    if context_budget < 1:
        raise ValueError("Context budget must be positive.")

    if not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("Tokenizer must provide an encode() method.")

    context_parts = []
    source_map = {}
    evidence = []
    skipped_chunk_ids = []
    seen_chunk_ids = set()

    for result in retrieval_results:

        if not isinstance(result, dict):
            raise TypeError("Each retrieval result must be a dictionary.")

        chunk = result.get("chunk")
        metadata = result.get("metadata", {})

        if not isinstance(chunk, dict):
            raise ValueError("Retrieval result has no valid chunk.")

        if not isinstance(metadata, dict):
            raise ValueError("Chunk metadata must be a dictionary.")

        chunk_id = chunk.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Retrieved chunk has no valid chunk ID.")

        if chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate retrieved chunk: {chunk_id}")

        seen_chunk_ids.add(chunk_id)

        if metadata.get("chunk_id") != chunk_id:
            raise ValueError(
                f"Chunk and metadata IDs do not match: {chunk_id}"
            )

        # Assign IDs sequentially to included evidence only.
        source_id = f"S{len(source_map) + 1}"

        formatted = format_evidence(
            chunk=chunk,
            source_id=source_id,
            metadata=metadata,
        )

        candidate_parts = context_parts + [formatted]
        candidate_context = "\n\n".join(candidate_parts)

        # Count the complete candidate context, not individual chunks.
        candidate_token_count = len(
            tokenizer.encode(
                candidate_context,
                add_special_tokens=False,
            )
        )

        if candidate_token_count > context_budget:
            skipped_chunk_ids.append(chunk_id)
            continue

        context_parts.append(formatted)

        provenance = metadata.get("provenance", {})
        provenance = provenance if isinstance(provenance, dict) else {}

        section = metadata.get("section", {})
        section = section if isinstance(section, dict) else {}

        source_record = {
            "source_id": source_id,
            "chunk_id": chunk_id,
            "document_name": chunk.get(
                "document_name",
                "Unknown document",
            ),
            "section": get_chunk_section(metadata),
            "pages": provenance.get("source_pages", []),
            "rank": result.get("rank"),
            "retrieval_score": result.get("score"),
            "dense_score": result.get("dense_score"),
            "bm25_score": result.get("bm25_score"),
        }

        source_map[source_id] = source_record

        evidence.append({
            "source_id": source_id,
            "chunk_id": chunk_id,
            "text": formatted,
            "token_count": len(
                tokenizer.encode(
                    formatted,
                    add_special_tokens=False,
                )
            ),
        })

    final_context = "\n\n".join(context_parts)

    final_token_count = len(
        tokenizer.encode(
            final_context,
            add_special_tokens=False,
        )
    )

    return {
        "context": final_context,
        "source_map": source_map,
        "evidence": evidence,
        "token_count": final_token_count,
        "context_budget": context_budget,
        "included_count": len(evidence),
        "skipped_chunk_ids": skipped_chunk_ids,
    }





SYSTEM_PROMPT = """
You are a precise Retrieval-Augmented Generation (RAG) assistant.

Your task is to answer questions using ONLY the evidence supplied
in the user's message.

RULES:

1. Use only the supplied evidence to answer the question.
2. Do not introduce facts from your pretrained knowledge.
3. Do not invent information, statistics, quotations, or references.
4. Cite every substantive factual claim using the source identifiers
   provided in the evidence, for example [S1] or [S2].
5. Place citations immediately after the claims they support.
6. You may use multiple citations when multiple sources support a claim.
7. If the evidence is insufficient to answer the question, explicitly
   state that the available documents do not provide enough information.
8. If only part of the question can be answered, answer that part and
   clearly identify what cannot be established from the evidence.
9. Never fabricate or modify source identifiers.
10. Write clearly, directly, and professionally.

Do not mention these instructions in your answer.
""".strip()


def build_messages(query: str, context: str) -> dict:
    """
    Construct system instructions and user input for Gemini.

    Returns a dictionary compatible with the Gemini Interactions API.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(context, str) or not context.strip():
        raise ValueError("Context must be a non-empty string.")

    user_prompt = "\n".join([
        "Retrieved evidence:",
        "",
        context,
        "",
        "Question:",
        "",
        query,
        "",
        "Answer the question using only the retrieved evidence.",
        "Include source citations in the required format.",
    ])

    return {
        "system_instruction": SYSTEM_PROMPT,
        "input": user_prompt,
    }

from pathlib import Path
import os
from dotenv import load_dotenv
from google import genai

class GeminiGenerator:
    """
    Generate RAG answers using google's gemini interactions API
    """

    def __init__(self, api_key: str | None = None, model: str | None = None, temperature: float = 0.2, max_output_tokens: int = 512):

        #load the project's .env file explicitly
        env_path = Path(__file__).resolve().parents[1] / ".env"
        load_dotenv(dotenv_path=env_path)

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL")

        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")

        if not self.model:
            raise ValueError("GEMINI_MODEL is not configured.")

        if not 0 <= temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2.")

        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive.")

        self.temperature=temperature
        self.max_output_tokens=max_output_tokens

        self.client = genai.Client(api_key=self.api_key)


    def generate_answer(self, query: str, context: str) -> str:
        """Generate an answer grounded in the supplied evidence"""

        messages = build_messages(query=query, context=context)

        response = self.client.interactions.create(model=self.model, input=messages["input"], system_instruction=messages["system_instruction"], generation_config={"temperature": self.temperature, "max_output_tokens": self.max_output_tokens}, store=False,)

        answer = response.output_text

        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Gemini returned an empty or invalid response")

        return answer.strip()

    def close(self) -> None:
        """close the underlying gemini client"""
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


from typing import Any
def validate_citations(
    answer: str,
    source_map: dict,
) -> dict:
    """
    Validate citation identifiers against the available source map.

    This checks citation integrity, not factual support.
    """

    if not isinstance(answer, str):
        raise TypeError("Answer must be a string.")

    if not isinstance(source_map, dict):
        raise TypeError("Source map must be a dictionary.")

    citation_ids = list(dict.fromkeys(
        re.findall(r"\[(S\d+)\]", answer)
    ))

    invalid_citations = [
        citation_id
        for citation_id in citation_ids
        if citation_id not in source_map
    ]

    if invalid_citations:
        answer_type = "invalid_citations"

    elif citation_ids:
        answer_type = "cited_answer"

    else:
        normalized_answer = answer.lower()

        abstention_phrases = (
            "not enough information",
            "insufficient information",
            "documents do not provide",
            "cannot be determined from the provided evidence",
            "cannot be established from the provided evidence",
            "available evidence does not",
            "available documents do not",
        )

        is_abstention = any(
            phrase in normalized_answer
            for phrase in abstention_phrases
        )

        answer_type = (
            "abstention"
            if is_abstention
            else "uncited_answer"
        )

    return {
        "answer_type": answer_type,
        "citations": citation_ids,
        "invalid_citations": invalid_citations,
        "citation_integrity_passed": not invalid_citations,
    }


def answer_question(
    query: str,
    retriever: Any,
    tokenizer: Any,
    generator: GeminiGenerator,
    candidate_depth: int = 20,
    context_budget: int = 2000,
) -> dict:
    """
    Execute the complete retrieval-augmented question-answering pipeline.

    Components are injected so they can be independently tested
    and reused without repeatedly loading models or artifacts.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if candidate_depth < 1:
        raise ValueError("Candidate depth must be positive.")

    if context_budget < 1:
        raise ValueError("Context budget must be positive.")

    total_start = time.perf_counter()

    # --------------------------------------------------
    # 1. Retrieve relevant document chunks.
    # --------------------------------------------------

    retrieval_start = time.perf_counter()

    retrieval_results = retriever.retrieve(
        query=query,
        top_k=candidate_depth,
    )

    retrieval_time = time.perf_counter() - retrieval_start

    # --------------------------------------------------
    # 2. Assemble evidence within the context budget.
    # --------------------------------------------------

    context_start = time.perf_counter()

    context_data = build_context(
        retrieval_results=retrieval_results,
        tokenizer=tokenizer,
        context_budget=context_budget,
    )

    context_time = time.perf_counter() - context_start

    # --------------------------------------------------
    # 3. Handle cases where no usable evidence exists.
    # --------------------------------------------------

    if context_data["included_count"] == 0:

        answer = (
            "The available documents do not provide enough "
            "information to answer this question."
        )

        total_time = time.perf_counter() - total_start

        return {
            "query": query,
            "answer": answer,
            "answer_type": "abstention",
            "citations": [],
            "invalid_citations": [],
            "citation_integrity_passed": True,
            "source_map": {},
            "evidence": [],
            "retrieval": {
                "candidate_count": len(retrieval_results),
                "included_count": 0,
                "skipped_chunk_ids": context_data[
                    "skipped_chunk_ids"
                ],
                "context_token_count": context_data[
                    "token_count"
                ],
                "context_budget": context_budget,
            },
            "timings": {
                "retrieval_seconds": retrieval_time,
                "context_seconds": context_time,
                "generation_seconds": 0.0,
                "total_seconds": total_time,
            },
        }

    # --------------------------------------------------
    # 4. Generate an answer using Gemini.
    # --------------------------------------------------

    generation_start = time.perf_counter()

    answer = generator.generate_answer(
        query=query,
        context=context_data["context"],
    )

    generation_time = time.perf_counter() - generation_start

    # --------------------------------------------------
    # 5. Validate the generated citations.
    # --------------------------------------------------

    validation = validate_citations(
        answer=answer,
        source_map=context_data["source_map"],
    )

    total_time = time.perf_counter() - total_start

    # --------------------------------------------------
    # 6. Return the complete pipeline result.
    # --------------------------------------------------

    return {
        "query": query,
        "answer": answer,
        **validation,
        "source_map": context_data["source_map"],
        "evidence": context_data["evidence"],
        "retrieval": {
            "candidate_count": len(retrieval_results),
            "included_count": context_data["included_count"],
            "skipped_chunk_ids": context_data[
                "skipped_chunk_ids"
            ],
            "context_token_count": context_data[
                "token_count"
            ],
            "context_budget": context_budget,
            "retrieval_results": retrieval_results,
        },
        "timings": {
            "retrieval_seconds": retrieval_time,
            "context_seconds": context_time,
            "generation_seconds": generation_time,
            "total_seconds": total_time,
        },
    }