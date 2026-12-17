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

