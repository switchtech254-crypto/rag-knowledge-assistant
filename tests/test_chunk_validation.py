
import re

import pytest

from src.preprocessing.chunker import (
    Chunk,
    ChunkingConfig,
    SectionContext,
    TrackedElement,
)
from src.preprocessing.chunk_validation import validate_chunks
from src.preprocessing.tokenization import TokenSpan


class WordTokenizer:
    TOKEN_PATTERN = re.compile(r"\S+")

    def spans(self, text: str) -> list[TokenSpan]:
        return [
            TokenSpan(match.start(), match.end())
            for match in self.TOKEN_PATTERN.finditer(text)
        ]

    def count(self, text: str) -> int:
        return len(self.spans(text))


@pytest.fixture
def tokenizer():
    return WordTokenizer()


@pytest.fixture
def section():
    return SectionContext(
        document_section="Main Body",
        chapter="CHAPTER ONE",
        chapter_title="Introduction",
    )


def make_tracked_element(
    section,
    *,
    element_type="text",
    pages=None,
    blocks=None,
    lines=None,
):
    element = {
        "element_type": element_type,
        "source_pages": [1] if pages is None else pages,
        "source_block_ids": ["block_1"] if blocks is None else blocks,
        "source_line_ids": ["line_1"] if lines is None else lines,
    }

    return TrackedElement(
        element=element,
        section=section,
    )


def make_chunk(
    *,
    chunk_id="chunk_000000",
    chunk_index=0,
    group_index=1,
    content="one two three",
    token_count=None,
    section=None,
    elements=None,
    text=None,
):
    if section is None:
        section = SectionContext()

    if elements is None:
        elements = (
            make_tracked_element(section),
        )

    if text is None:
        text = content

    if token_count is None:
        token_count = len(content.split())

    return Chunk(
        chunk_id=chunk_id,
        chunk_index=chunk_index,
        group_index=group_index,
        content=content,
        text=text,
        token_count=token_count,
        section=section,
        elements=tuple(elements),
    )


def test_validate_chunks_reports_basic_statistics(tokenizer, section):
    chunks = [
        make_chunk(
            chunk_id="chunk_000000",
            chunk_index=0,
            content="one two three",
            token_count=3,
            section=section,
        ),
        make_chunk(
            chunk_id="chunk_000001",
            chunk_index=1,
            content="four five six seven",
            token_count=4,
            section=section,
        ),
    ]

    report = validate_chunks(
        chunks=chunks,
        tokenizer=tokenizer,
        config=ChunkingConfig(
            max_tokens=5,
            overlap_tokens=2,
            min_chunk_tokens=1,
        ),
    )

    assert report.chunk_count == 2
    assert report.total_tokens == 7
    assert report.min_tokens == 3
    assert report.max_tokens == 4
    assert report.mean_tokens == 3.5
    assert report.median_tokens == 3.5
    assert report.within_limit_count == 2
    assert report.over_limit_chunks == ()


def test_validate_chunks_detects_oversized_chunk(tokenizer):
    chunk = make_chunk(
        content="one two three four five",
        token_count=5,
    )

    report = validate_chunks(
        chunks=[chunk],
        tokenizer=tokenizer,
        config=ChunkingConfig(
            max_tokens=3,
            overlap_tokens=1,
            min_chunk_tokens=1,
        ),
    )

    assert len(report.over_limit_chunks) == 1
    assert report.over_limit_chunks[0]["chunk_id"] == "chunk_000000"
    assert report.over_limit_chunks[0]["actual_tokens"] == 5
    assert report.within_limit_count == 0


def test_validate_chunks_detects_token_count_mismatch(tokenizer):
    chunk = make_chunk(
        content="one two three",
        token_count=10,
    )

    report = validate_chunks(
        chunks=[chunk],
        tokenizer=tokenizer,
        config=ChunkingConfig(
            max_tokens=20,
            overlap_tokens=2,
            min_chunk_tokens=1,
        ),
    )

    assert len(report.token_count_mismatches) == 1
    assert report.token_count_mismatches[0] == {
        "chunk_id": "chunk_000000",
        "stored_tokens": 10,
        "actual_tokens": 3,
    }


def test_validate_chunks_detects_exact_overlap(tokenizer, section):
    chunks = [
        make_chunk(
            chunk_id="chunk_000000",
            chunk_index=0,
            content="one two three four",
            token_count=4,
            section=section,
        ),
        make_chunk(
            chunk_id="chunk_000001",
            chunk_index=1,
            content="three four five six",
            token_count=4,
            section=section,
        ),
    ]

    report = validate_chunks(
        chunks=chunks,
        tokenizer=tokenizer,
        config=ChunkingConfig(
            max_tokens=5,
            overlap_tokens=2,
            min_chunk_tokens=1,
        ),
    )

    assert len(report.overlaps) == 1
    assert report.overlaps[0].previous_chunk_id == "chunk_000000"
    assert report.overlaps[0].current_chunk_id == "chunk_000001"
    assert report.overlaps[0].shared_tokens == 2


def test_validate_chunks_does_not_detect_overlap_across_groups(
    tokenizer,
    section,
):
    chunks = [
        make_chunk(
            chunk_id="chunk_000000",
            chunk_index=0,
            group_index=1,
            content="one two three",
            section=section,
        ),
        make_chunk(
            chunk_id="chunk_000001",
            chunk_index=1,
            group_index=2,
            content="two three four",
            section=section,
        ),
    ]

    report = validate_chunks(
        chunks=chunks,
        tokenizer=tokenizer,
        config=ChunkingConfig(
            max_tokens=10,
            overlap_tokens=2,
            min_chunk_tokens=1,
        ),
    )

    assert report.overlaps == ()


def test_validate_chunks_detects_integrity_problems(tokenizer, section):
    other_section = SectionContext(
        document_section="Appendices",
    )

    chunk_1 = make_chunk(
        chunk_id="duplicate_id",
        chunk_index=0,
        content="one two",
        section=section,
        elements=(
            make_tracked_element(
                section,
                pages=[],
                blocks=[],
                lines=[],
            ),
        ),
    )

    chunk_2 = make_chunk(
        chunk_id="duplicate_id",
        chunk_index=2,
        content="",
        token_count=0,
        section=section,
        elements=(
            make_tracked_element(
                other_section,
            ),
        ),
    )

    report = validate_chunks(
        chunks=[chunk_1, chunk_2],
        tokenizer=tokenizer,
        config=ChunkingConfig(
            max_tokens=10,
            overlap_tokens=2,
            min_chunk_tokens=1,
        ),
    )

    assert report.duplicate_chunk_ids == ("duplicate_id",)
    assert report.nonsequential_index_pairs == ((0, 2),)
    assert "duplicate_id" in report.empty_chunk_ids

    assert len(report.missing_provenance) == 1
    assert report.missing_provenance[0]["chunk_id"] == "duplicate_id"
    assert report.missing_provenance[0]["missing_pages"] is True
    assert report.missing_provenance[0]["missing_block_ids"] is True

    assert len(report.mixed_section_chunks) == 1
    assert report.mixed_section_chunks[0] == "duplicate_id"


def test_validate_chunks_handles_empty_input(tokenizer):
    report = validate_chunks(
        chunks=[],
        tokenizer=tokenizer,
        config=ChunkingConfig(),
    )

    assert report.chunk_count == 0
    assert report.total_tokens == 0
    assert report.min_tokens is None
    assert report.max_tokens is None
    assert report.mean_tokens is None
    assert report.median_tokens is None
    assert report.overlaps == ()


def test_validation_report_can_be_converted_to_dictionary(
    tokenizer,
):
    report = validate_chunks(
        chunks=[
            make_chunk(content="one two three"),
        ],
        tokenizer=tokenizer,
        config=ChunkingConfig(),
    )

    result = report.to_dict()

    assert isinstance(result, dict)
    assert result["chunk_count"] == 1
    assert result["total_tokens"] == 3
    assert "over_limit_chunks" in result
    assert "overlaps" in result
