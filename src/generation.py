
from typing import Any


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

    user_prompt = f"""
        Retrieved evidence:

        {context}

        Question:

        {query}

        Answer the question using only the retrieved evidence.
        Include source citations in the required format.
        """.strip()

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