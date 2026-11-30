
from collections import Counter
from dataclasses import asdict, dataclass
from statistics import mean, median
from typing import Any

from .chunker import Chunk, ChunkingConfig
from .tokenization import Tokenizer


@dataclass(frozen=True)
class ChunkOverlap:
    previous_chunk_id: str
    current_chunk_id: str
    shared_tokens: int


@dataclass(frozen=True)
class ChunkValidationReport:
    chunk_count: int
    total_tokens: int
    min_tokens: int | None
    max_tokens: int | None
    mean_tokens: float | None
    median_tokens: float | None

    within_limit_count: int
    over_limit_chunks: tuple[dict[str, Any], ...]

    token_count_mismatches: tuple[dict[str, Any], ...]
    empty_chunk_ids: tuple[str, ...]
    duplicate_chunk_ids: tuple[str, ...]
    nonsequential_index_pairs: tuple[tuple[int, int], ...]

    missing_provenance: tuple[dict[str, Any], ...]
    mixed_section_chunks: tuple[str, ...]

    overlaps: tuple[ChunkOverlap, ...]
    configured_overlap_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_token_values(
    text: str,
    tokenizer: Tokenizer,
) -> list[str]:
    """
    Extract token strings using the tokenizer's character offsets.
    """
    return [
        text[span.start:span.end]
        for span in tokenizer.spans(text)
    ]


def _count_shared_tokens(
    previous_text: str,
    current_text: str,
    tokenizer: Tokenizer,
    max_overlap: int,
) -> int:
    """
    Count the longest exact token suffix/prefix shared by two texts.
    """
    if max_overlap <= 0:
        return 0

    previous_tokens = _extract_token_values(
        previous_text,
        tokenizer,
    )
    current_tokens = _extract_token_values(
        current_text,
        tokenizer,
    )

    maximum = min(
        len(previous_tokens),
        len(current_tokens),
        max_overlap,
    )

    for size in range(maximum, 0, -1):
        if previous_tokens[-size:] == current_tokens[:size]:
            return size

    return 0


def validate_chunks(
    chunks: list[Chunk],
    tokenizer: Tokenizer,
    config: ChunkingConfig,
) -> ChunkValidationReport:
    """
    Inspect assembled chunks and produce a diagnostic report.

    This function does not modify chunks or reject oversized
    atomic units. It reports observations for further inspection.
    """
    if not chunks:
        return ChunkValidationReport(
            chunk_count=0,
            total_tokens=0,
            min_tokens=None,
            max_tokens=None,
            mean_tokens=None,
            median_tokens=None,
            within_limit_count=0,
            over_limit_chunks=(),
            token_count_mismatches=(),
            empty_chunk_ids=(),
            duplicate_chunk_ids=(),
            nonsequential_index_pairs=(),
            missing_provenance=(),
            mixed_section_chunks=(),
            overlaps=(),
            configured_overlap_tokens=config.overlap_tokens,
        )

    actual_counts = []
    over_limit = []
    count_mismatches = []
    empty_chunks = []
    missing_provenance = []
    mixed_sections = []

    chunk_ids = [chunk.chunk_id for chunk in chunks]
    id_counts = Counter(chunk_ids)

    duplicate_ids = tuple(
        chunk_id
        for chunk_id, count in id_counts.items()
        if count > 1
    )

    for chunk in chunks:
        actual_count = tokenizer.count(chunk.text)
        actual_counts.append(actual_count)

        if not chunk.content.strip() or not chunk.text.strip():
            empty_chunks.append(chunk.chunk_id)

        if actual_count > config.max_tokens:
            over_limit.append({
                "chunk_id": chunk.chunk_id,
                "actual_tokens": actual_count,
                "maximum_tokens": config.max_tokens,
                "element_types": chunk.element_types,
                "source_pages": chunk.source_pages,
            })

        if actual_count != chunk.token_count:
            count_mismatches.append({
                "chunk_id": chunk.chunk_id,
                "stored_tokens": chunk.token_count,
                "actual_tokens": actual_count,
            })

        if not chunk.source_pages or not chunk.source_block_ids:
            missing_provenance.append({
                "chunk_id": chunk.chunk_id,
                "missing_pages": not bool(chunk.source_pages),
                "missing_block_ids": not bool(chunk.source_block_ids),
                "missing_line_ids": not bool(chunk.source_line_ids),
            })

        if any(
            tracked.section != chunk.section
            for tracked in chunk.elements
        ):
            mixed_sections.append(chunk.chunk_id)

    nonsequential_pairs = tuple(
        (previous.chunk_index, current.chunk_index)
        for previous, current in zip(chunks, chunks[1:])
        if current.chunk_index != previous.chunk_index + 1
    )

    overlaps = []

    for previous, current in zip(chunks, chunks[1:]):
        # Never evaluate overlap across semantic boundaries.
        if (
            previous.group_index != current.group_index
            or previous.section != current.section
        ):
            continue

        shared_tokens = _count_shared_tokens(
            previous_text=previous.content,
            current_text=current.content,
            tokenizer=tokenizer,
            max_overlap=config.overlap_tokens,
        )

        if shared_tokens:
            overlaps.append(
                ChunkOverlap(
                    previous_chunk_id=previous.chunk_id,
                    current_chunk_id=current.chunk_id,
                    shared_tokens=shared_tokens,
                )
            )

    return ChunkValidationReport(
        chunk_count=len(chunks),
        total_tokens=sum(actual_counts),
        min_tokens=min(actual_counts),
        max_tokens=max(actual_counts),
        mean_tokens=round(mean(actual_counts), 2),
        median_tokens=median(actual_counts),
        within_limit_count=len(chunks) - len(over_limit),
        over_limit_chunks=tuple(over_limit),
        token_count_mismatches=tuple(count_mismatches),
        empty_chunk_ids=tuple(empty_chunks),
        duplicate_chunk_ids=duplicate_ids,
        nonsequential_index_pairs=nonsequential_pairs,
        missing_provenance=tuple(missing_provenance),
        mixed_section_chunks=tuple(mixed_sections),
        overlaps=tuple(overlaps),
        configured_overlap_tokens=config.overlap_tokens,
    )
