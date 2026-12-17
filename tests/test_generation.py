from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from src.generation import (
    SYSTEM_PROMPT,
    GeminiGenerator,
    build_messages,
)


def test_build_messages_creates_valid_messages():
    query = "What features are extracted from network flows?"
    context = "[S1]\nEvidence:\nFlow duration and packet counts."

    messages = build_messages(query, context)

    assert messages["system_instruction"] == SYSTEM_PROMPT
    assert query in messages["input"]
    assert context in messages["input"]


@pytest.mark.parametrize(
    ("query", "context"),
    [
        ("", "Some evidence"),
        ("   ", "Some evidence"),
        ("A valid question", ""),
        ("A valid question", "   "),
    ],
)
def test_build_messages_rejects_empty_inputs(query, context):
    with pytest.raises(ValueError):
        build_messages(query, context)


def test_generator_initializes_with_explicit_configuration():
    mock_client = Mock()

    with patch(
        "src.generation.genai.Client",
        return_value=mock_client,
    ) as client_class:

        generator = GeminiGenerator(
            api_key="test-api-key",
            model="test-model",
        )

    client_class.assert_called_once_with(api_key="test-api-key")

    assert generator.api_key == "test-api-key"
    assert generator.model == "test-model"
    assert generator.temperature == 0.2
    assert generator.max_output_tokens == 512

def test_generator_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "test-model")

    with patch("src.generation.load_dotenv"):
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            GeminiGenerator()


def test_generator_rejects_missing_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    with patch("src.generation.load_dotenv"):
        with pytest.raises(ValueError, match="GEMINI_MODEL"):
            GeminiGenerator()




@pytest.mark.parametrize(
    "temperature",
    [-0.1, 2.1],
)
def test_generator_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="Temperature"):
        GeminiGenerator(
            api_key="test-api-key",
            model="test-model",
            temperature=temperature,
        )


def test_generator_rejects_invalid_max_output_tokens():
    with pytest.raises(ValueError, match="max_output_tokens"):
        GeminiGenerator(
            api_key="test-api-key",
            model="test-model",
            max_output_tokens=0,
        )


def test_generate_answer_calls_gemini_and_returns_text():
    expected_answer = (
        "The system extracts flow duration and packet counts [S1]."
    )

    mock_client = Mock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=expected_answer
    )

    query = "Which network traffic features are extracted?"
    context = "[S1]\nEvidence:\nFlow duration and packet counts."

    with patch(
        "src.generation.genai.Client",
        return_value=mock_client,
    ):
        generator = GeminiGenerator(
            api_key="test-api-key",
            model="test-model",
            temperature=0.2,
            max_output_tokens=384,
        )

        answer = generator.generate_answer(query, context)

    assert answer == expected_answer

    mock_client.interactions.create.assert_called_once_with(
        model="test-model",
        input=(
            "Retrieved evidence:\n\n"
            "[S1]\nEvidence:\nFlow duration and packet counts.\n\n"
            "Question:\n\n"
            "Which network traffic features are extracted?\n\n"
            "Answer the question using only the retrieved evidence.\n"
            "Include source citations in the required format."
        ),
        system_instruction=SYSTEM_PROMPT,
        generation_config={
            "temperature": 0.2,
            "max_output_tokens": 384,
        },
        store=False,
    )


@pytest.mark.parametrize(
    "output_text",
    [
        None,
        "",
        "   ",
        123,
    ],
)
def test_generate_answer_rejects_invalid_gemini_response(output_text):
    mock_client = Mock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=output_text
    )

    with patch(
        "src.generation.genai.Client",
        return_value=mock_client,
    ):
        generator = GeminiGenerator(
            api_key="test-api-key",
            model="test-model",
        )

        with pytest.raises(RuntimeError, match="empty or invalid"):
            generator.generate_answer(
                "A valid question",
                "[S1]\nEvidence:\nSome evidence.",
            )


def test_generator_close_closes_client():
    mock_client = Mock()

    with patch(
        "src.generation.genai.Client",
        return_value=mock_client,
    ):
        generator = GeminiGenerator(
            api_key="test-api-key",
            model="test-model",
        )

    generator.close()

    mock_client.close.assert_called_once()


def test_generator_context_manager_closes_client():
    mock_client = Mock()

    with patch(
        "src.generation.genai.Client",
        return_value=mock_client,
    ):
        with GeminiGenerator(
            api_key="test-api-key",
            model="test-model",
        ) as generator:
            assert isinstance(generator, GeminiGenerator)

    mock_client.close.assert_called_once()


# --------------------------------------------------
# Citation validation tests
# --------------------------------------------------

from src.generation import answer_question, validate_citations


def test_validate_citations_accepts_valid_citations():
    answer = "Flow duration is extracted from network traffic [S1]."

    source_map = {
        "S1": {"chunk_id": "chunk-001"},
    }

    result = validate_citations(answer, source_map)

    assert result == {
        "answer_type": "cited_answer",
        "citations": ["S1"],
        "invalid_citations": [],
        "citation_integrity_passed": True,
    }


def test_validate_citations_detects_invalid_citations():
    answer = "Flow duration is extracted [S1]. Packet counts are also extracted [S99]."

    source_map = {
        "S1": {"chunk_id": "chunk-001"},
    }

    result = validate_citations(answer, source_map)

    assert result["answer_type"] == "invalid_citations"
    assert result["citations"] == ["S1", "S99"]
    assert result["invalid_citations"] == ["S99"]
    assert result["citation_integrity_passed"] is False


def test_validate_citations_detects_abstention():
    answer = (
        "The available documents do not provide enough "
        "information to answer this question."
    )

    result = validate_citations(answer, {})

    assert result["answer_type"] == "abstention"
    assert result["citations"] == []
    assert result["citation_integrity_passed"] is True


def test_validate_citations_detects_uncited_answer():
    answer = "The system uses a machine learning model."

    result = validate_citations(answer, {})

    assert result["answer_type"] == "uncited_answer"
    assert result["citations"] == []
    assert result["invalid_citations"] == []
    assert result["citation_integrity_passed"] is True


def test_validate_citations_rejects_invalid_input():
    with pytest.raises(TypeError):
        validate_citations(123, {})

    with pytest.raises(TypeError):
        validate_citations("An answer", [])


# --------------------------------------------------
# Question-answering pipeline test fixtures
# --------------------------------------------------

class SimpleTokenizer:
    """Deterministic tokenizer for orchestration tests."""

    def encode(self, text, add_special_tokens=False):
        return text.split()


def make_retrieval_result(
    chunk_id="chunk-001",
    text="The system extracts flow duration and packet counts.",
):
    chunk = {
        "chunk_id": chunk_id,
        "document_name": "Network Anomaly Detection Thesis",
        "text": text,
    }

    metadata = {
        "chunk_id": chunk_id,
        "section": {
            "current_heading": "Feature Extraction",
        },
        "provenance": {
            "source_pages": [12, 13],
        },
    }

    return {
        "rank": 1,
        "chunk_id": chunk_id,
        "score": 0.95,
        "dense_score": 0.90,
        "bm25_score": 0.80,
        "chunk": chunk,
        "metadata": metadata,
    }


# --------------------------------------------------
# Successful end-to-end pipeline test
# --------------------------------------------------

def test_answer_question_runs_complete_pipeline():
    query = "Which features are extracted from network traffic?"

    retrieval_result = make_retrieval_result()

    mock_retriever = Mock()
    mock_retriever.retrieve.return_value = [retrieval_result]

    mock_generator = Mock()
    mock_generator.generate_answer.return_value = (
        "The system extracts flow duration and packet counts [S1]."
    )

    tokenizer = SimpleTokenizer()

    result = answer_question(
        query=query,
        retriever=mock_retriever,
        tokenizer=tokenizer,
        generator=mock_generator,
    )

    # Retrieval
    mock_retriever.retrieve.assert_called_once_with(
        query=query,
        top_k=20,
    )

    # Generation
    mock_generator.generate_answer.assert_called_once()

    generation_call = mock_generator.generate_answer.call_args.kwargs

    assert generation_call["query"] == query
    assert "[S1]" in generation_call["context"]
    assert "The system extracts flow duration and packet counts" in generation_call["context"]
    # Answer and citation validation
    assert result["answer_type"] == "cited_answer"
    assert result["citations"] == ["S1"]
    assert result["invalid_citations"] == []
    assert result["citation_integrity_passed"] is True

    # Evidence provenance
    assert result["source_map"]["S1"]["chunk_id"] == "chunk-001"
    assert result["source_map"]["S1"]["pages"] == [12, 13]

    # Retrieval metadata
    assert result["retrieval"]["candidate_count"] == 1
    assert result["retrieval"]["included_count"] == 1
    assert result["retrieval"]["context_token_count"] > 0

    # Timing information
    assert result["timings"]["retrieval_seconds"] >= 0
    assert result["timings"]["context_seconds"] >= 0
    assert result["timings"]["generation_seconds"] >= 0
    assert result["timings"]["total_seconds"] >= 0


# --------------------------------------------------
# Abstention and generation safeguards
# --------------------------------------------------

def test_answer_question_abstains_when_retrieval_is_empty():
    mock_retriever = Mock()
    mock_retriever.retrieve.return_value = []

    mock_generator = Mock()

    result = answer_question(
        query="What is the system architecture?",
        retriever=mock_retriever,
        tokenizer=SimpleTokenizer(),
        generator=mock_generator,
    )

    assert result["answer_type"] == "abstention"
    assert result["citations"] == []
    assert result["source_map"] == {}
    assert result["evidence"] == []

    assert result["retrieval"]["candidate_count"] == 0
    assert result["retrieval"]["included_count"] == 0

    assert result["timings"]["generation_seconds"] == 0.0

    # Gemini must not be called without evidence.
    mock_generator.generate_answer.assert_not_called()


def test_answer_question_abstains_when_all_evidence_exceeds_budget():
    retrieval_result = make_retrieval_result()

    mock_retriever = Mock()
    mock_retriever.retrieve.return_value = [retrieval_result]

    mock_generator = Mock()

    result = answer_question(
        query="What features are extracted?",
        retriever=mock_retriever,
        tokenizer=SimpleTokenizer(),
        generator=mock_generator,
        context_budget=1,
    )

    assert result["answer_type"] == "abstention"
    assert result["retrieval"]["candidate_count"] == 1
    assert result["retrieval"]["included_count"] == 0

    assert result["retrieval"]["skipped_chunk_ids"] == [
        "chunk-001"
    ]

    assert result["source_map"] == {}
    assert result["evidence"] == []

    # No usable context means no generation request.
    mock_generator.generate_answer.assert_not_called()


# --------------------------------------------------
# Question-answering input validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123],
)
def test_answer_question_rejects_invalid_query(query):
    with pytest.raises(ValueError):
        answer_question(
            query=query,
            retriever=Mock(),
            tokenizer=SimpleTokenizer(),
            generator=Mock(),
        )


@pytest.mark.parametrize(
    ("candidate_depth", "context_budget"),
    [
        (0, 2000),
        (-1, 2000),
        (20, 0),
        (20, -1),
    ],
)
def test_answer_question_rejects_invalid_configuration(
    candidate_depth,
    context_budget,
):
    with pytest.raises(ValueError):
        answer_question(
            query="A valid question",
            retriever=Mock(),
            tokenizer=SimpleTokenizer(),
            generator=Mock(),
            candidate_depth=candidate_depth,
            context_budget=context_budget,
        )
