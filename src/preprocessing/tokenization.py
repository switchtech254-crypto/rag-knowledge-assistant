"""
Tokenizer abstraction for document preprocessing

Responsibilities:
- Provide a common interface for different tokenizers
- Support approximate tokenization during development
- Support Hugging face fast tokenizers for model specific tokenization
- Preserve character offsets so text can be split without losing content

Important:
Approximate tokenizer is for development and testing only
Use the selected embedding model's tokenizer for production chuncking

"""

import re
from dataclasses import dataclass
from typing import Protocol

@dataclass(frozen=True)
class TokenSpan:
    """
    Represents the character boundaries of a token in the original text.

    start:inclusive character position
    end:exclusive character position
    """

    start:int
    end:int

class Tokenizer(Protocol):
    """
    Interface that every tokenizer implementation must satisfly
    """

    def spans(self, text: str) -> list[TokenSpan]:
        """Return character offsets for tokens in the supplied text"""
        ...

    def count(self, text: str) -> int:
        """
        Return the number of tokens in the supplied text
        """
        ...

class ApproximateTokenizer:
    """
    A lightweight tokenizer for development and testing

    It identifies:
    -words and numbers
    -individual punction marks and symbols

    this does not reproduce the tokenization behavior of an embedding model. Its token counts are approximate
    """

    TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def spans(self, text:str) -> list[TokenSpan]:
        matches = self.TOKEN_PATTERN.finditer(text)

        return [
            TokenSpan(
                start=match.start(),
                end=match.end()

            )
            for match in matches
        ]

    def count(self, text:str) -> int:
        return len(self.spans(text))


class HuggingFaceTokenizer:
    """
    Adapter for hugging face fast tokenizers

    The tokenizer should belong to the embedding model eventually selected for the RAG system.

    Fast tokenizers provide character offsets, allowing us to preserve the original text when splitting it.

    """

    def __init__(self, model_name:str):
        try:

            from transformers import AutoTokenizer

        except ImportError as exc:
            raise ImportError ("Install Transformers to use HuggingFacetokenizer") from exc

        self.model_name = model_name

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

        if not self.tokenizer.is_fast:
            raise ValueError(
                f"{model_name} does not provide a fast tokenizer"
                "A fast tokenizer is required for character offsets"
            )


    def spans(self, text:str) -> list[TokenSpan]:
        if not text:
            return []

        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False,)

        return [TokenSpan(start=start, end=end) for start, end in encoded["offset_mapping"] if start != end]


    def count(self, text:str) -> int:
        return len(self.spans(text))
