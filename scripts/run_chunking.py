
"""
Run the document preprocessing and chunking pipeline.

Supports:
1. Processing one structured document.
2. Discovering and processing an entire document corpus.
3. Independent per-document chunk validation.
4. Globally unique serialized chunk identifiers.
5. Per-document and corpus-level output generation.

The original structured documents are never modified.

Note:
ApproximateTokenizer is used during development.
Replace it with the selected embedding model's tokenizer
before generating production embeddings.
"""

import argparse
import json
import sys

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------
# PROJECT PATH
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------
# PREPROCESSING IMPORTS
# ---------------------------------------------------------

from src.preprocessing.chunker import (
    Chunk,
    ChunkingConfig,
    ContentUnit,
    group_semantic_elements,
    prepare_code_element,
    prepare_command_group,
    prepare_table_element,
    prepare_text_element,
    track_document_sections,
    assemble_chunks,
)

from src.preprocessing.chunk_validation import validate_chunks

from src.preprocessing.tokenization import ApproximateTokenizer


# ---------------------------------------------------------
# DEFAULT PATHS
# ---------------------------------------------------------

DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_DOCUMENT_OUTPUT_DIR = DEFAULT_OUTPUT_DIR / "chunks"


# ---------------------------------------------------------
# DISCOVER STRUCTURED DOCUMENTS
# ---------------------------------------------------------

def discover_structured_documents(
    input_dir: Path,
) -> list[Path]:
    """
    Discover all structured document JSON files.

    Only files ending in '_structured.json' are considered.
    Raw extraction files and other JSON artifacts are ignored.
    """

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}"
        )

    if not input_dir.is_dir():
        raise NotADirectoryError(
            f"Input path is not a directory: {input_dir}"
        )

    document_paths = sorted(
        input_dir.glob("*_structured.json")
    )

    if not document_paths:
        raise FileNotFoundError(
            f"No structured documents found in: {input_dir}"
        )

    return document_paths


# ---------------------------------------------------------
# LOAD STRUCTURED DOCUMENT
# ---------------------------------------------------------

def load_structured_document(
    input_path: Path,
) -> dict[str, Any]:
    """
    Load and validate a structured document.

    Validates:
    - JSON root type.
    - Document identity.
    - Document name.
    - Elements collection.
    - Individual element structure.
    """

    if not input_path.exists():
        raise FileNotFoundError(
            f"Structured document not found: {input_path}"
        )

    if not input_path.is_file():
        raise ValueError(
            f"Input path is not a file: {input_path}"
        )

    try:
        with input_path.open("r", encoding="utf-8") as file:
            document = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {input_path}: {error}"
        ) from error

    if not isinstance(document, dict):
        raise ValueError(
            "The structured document root must be a JSON object."
        )

    document_id = document.get("document_id")
    document_name = document.get("document_name")

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError(
            f"Document has an invalid document_id: {input_path}"
        )

    if not isinstance(document_name, str) or not document_name.strip():
        raise ValueError(
            f"Document has an invalid document_name: {input_path}"
        )

    elements = document.get("elements")

    if not isinstance(elements, list):
        raise ValueError(
            "The structured document must contain an elements list."
        )

    if not elements:
        raise ValueError(
            "The structured document contains no elements."
        )

    for index, element in enumerate(elements):

        if not isinstance(element, dict):
            raise ValueError(
                f"Element at index {index} is not an object."
            )

        if "element_type" not in element:
            raise ValueError(
                f"Element at index {index} has no element_type."
            )

    return document


# ---------------------------------------------------------
# PREPARE SEMANTIC GROUPS
# ---------------------------------------------------------

def prepare_group_content_units(
    groups,
) -> list[ContentUnit]:
    """
    Convert semantic groups into content units.

    Headings provide section context and are not
    independently prepared as content.

    TOC entries are already excluded during grouping.
    """

    content_units: list[ContentUnit] = []

    supported_types = {
        "text",
        "table",
        "command_group",
        "code",
    }

    for group in groups:

        next_unit_index = 0

        for tracked in group.elements:

            if tracked.ignored_as_toc:
                continue

            element_type = tracked.element.get("element_type")

            if element_type == "heading":
                continue

            if element_type not in supported_types:
                raise ValueError(
                    f"Unsupported element type "
                    f"'{element_type}' in semantic group "
                    f"{group.group_index}."
                )

            if element_type == "text":

                units = prepare_text_element(
                    tracked_element=tracked,
                    group_index=group.group_index,
                    start_unit_index=next_unit_index,
                )

            elif element_type == "table":

                units = prepare_table_element(
                    tracked_element=tracked,
                    group_index=group.group_index,
                    start_unit_index=next_unit_index,
                )

            elif element_type == "command_group":

                units = prepare_command_group(
                    tracked_element=tracked,
                    group_index=group.group_index,
                    start_unit_index=next_unit_index,
                )

            elif element_type == "code":

                units = prepare_code_element(
                    tracked_element=tracked,
                    group_index=group.group_index,
                    start_unit_index=next_unit_index,
                )

            else:
                raise ValueError(
                    f"Unexpected element type: {element_type}"
                )

            content_units.extend(units)

            next_unit_index += len(units)

    return content_units


# ---------------------------------------------------------
# SERIALIZE SECTION CONTEXT
# ---------------------------------------------------------

def serialize_section(section) -> dict[str, Any]:
    """
    Convert SectionContext into JSON-compatible data.
    """

    return {
        "document_section": section.document_section,
        "chapter": section.chapter,
        "chapter_title": section.chapter_title,
        "appendix": section.appendix,
        "appendix_title": section.appendix_title,
        "headings": list(section.headings),
        "hierarchy": list(section.hierarchy),
        "current_heading": section.current_heading,
    }


# ---------------------------------------------------------
# SERIALIZE CHUNK
# ---------------------------------------------------------

def serialize_chunk(
    chunk: Chunk,
    document_id: str,
    document_name: str,
) -> dict[str, Any]:
    """
    Serialize a chunk while preserving its provenance.

    Chunk IDs are prefixed with the complete document ID
    to guarantee corpus-level identity.

    The original in-memory chunk ID is not modified.
    """

    return {
        "chunk_id": f"{document_id}_{chunk.chunk_id}",
        "document_id": document_id,
        "document_name": document_name,

        "chunk_index": chunk.chunk_index,
        "group_index": chunk.group_index,

        "content": chunk.content,
        "text": chunk.text,

        "token_count": chunk.token_count,

        "section": serialize_section(chunk.section),

        "provenance": {
            "source_pages": list(chunk.source_pages),
            "source_block_ids": list(chunk.source_block_ids),
            "source_line_ids": list(chunk.source_line_ids),
            "element_types": list(chunk.element_types),
        },
    }


# ---------------------------------------------------------
# SAVE JSON
# ---------------------------------------------------------

def save_json(
    output_path: Path,
    data: Any,
) -> None:
    """
    Save JSON using UTF-8 encoding.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Saved: {output_path}")


# ---------------------------------------------------------
# PROCESS ONE DOCUMENT
# ---------------------------------------------------------

def process_document(
    input_path: Path,
    tokenizer: ApproximateTokenizer,
    config: ChunkingConfig,
) -> dict[str, Any]:
    """
    Process one structured document.

    Processing stages:
    1. Load document.
    2. Track sections.
    3. Group semantic elements.
    4. Prepare content units.
    5. Assemble chunks.
    6. Validate chunks.

    No output files are written here.

    Returns both the original in-memory Chunk objects
    and their serialized representations.
    """

    print("\n" + "=" * 65)
    print("DOCUMENT CHUNKING PIPELINE")
    print("=" * 65)

    # ---------------------------------------------
    # 1. LOAD DOCUMENT
    # ---------------------------------------------

    print("\n[1/6] Loading structured document...")

    document = load_structured_document(input_path)

    document_id = document["document_id"]
    document_name = document["document_name"]

    elements = document["elements"]

    print(f"Document: {document_name}")
    print(f"Document ID: {document_id}")
    print(f"Original elements: {len(elements)}")

    element_distribution = Counter(
        element.get("element_type")
        for element in elements
    )

    print("\nOriginal element distribution:")

    for element_type, count in sorted(element_distribution.items()):
        print(f"  {element_type:<20} {count}")

    # ---------------------------------------------
    # 2. TRACK SECTIONS
    # ---------------------------------------------

    print("\n[2/6] Tracking document sections...")

    tracked_elements = track_document_sections(elements)

    toc_count = sum(
        tracked.ignored_as_toc
        for tracked in tracked_elements
    )

    heading_count = sum(
        tracked.element.get("element_type") == "heading"
        and not tracked.ignored_as_toc
        for tracked in tracked_elements
    )

    print(f"Tracked elements: {len(tracked_elements)}")
    print(f"TOC entries excluded: {toc_count}")
    print(f"Body headings: {heading_count}")

    # ---------------------------------------------
    # 3. GROUP SEMANTIC ELEMENTS
    # ---------------------------------------------

    print("\n[3/6] Grouping semantic elements...")

    groups = group_semantic_elements(tracked_elements)

    grouped_element_count = sum(
        group.element_count
        for group in groups
    )

    print(f"Semantic groups: {len(groups)}")
    print(f"Grouped elements: {grouped_element_count}")

    # ---------------------------------------------
    # 4. PREPARE CONTENT UNITS
    # ---------------------------------------------

    print("\n[4/6] Preparing content units...")

    content_units = prepare_group_content_units(groups)

    unit_distribution = Counter(
        unit.element_type
        for unit in content_units
    )

    print(f"Content units: {len(content_units)}")

    print("\nContent-unit distribution:")

    for element_type, count in sorted(unit_distribution.items()):
        print(f"  {element_type:<20} {count}")

    # ---------------------------------------------
    # 5. ASSEMBLE CHUNKS
    # ---------------------------------------------

    print("\n[5/6] Assembling chunks...")

    chunks = assemble_chunks(
        content_units=content_units,
        tokenizer=tokenizer,
        config=config,
    )

    print(f"Chunks created: {len(chunks)}")

    # ---------------------------------------------
    # 6. VALIDATE CHUNKS
    # ---------------------------------------------

    print("\n[6/6] Validating chunks...")

    validation_report = validate_chunks(
        chunks=chunks,
        tokenizer=tokenizer,
        config=config,
    )

    # ---------------------------------------------
    # BUILD STATISTICS
    # ---------------------------------------------

    statistics = {
        "original_element_count": len(elements),
        "tracked_element_count": len(tracked_elements),
        "toc_entries_excluded": toc_count,
        "body_heading_count": heading_count,
        "semantic_group_count": len(groups),
        "grouped_element_count": grouped_element_count,
        "content_unit_count": len(content_units),
        "chunk_count": len(chunks),
        "total_tokens": validation_report.total_tokens,
    }

    # ---------------------------------------------
    # SERIALIZE CHUNKS
    # ---------------------------------------------

    serialized_chunks = [
        serialize_chunk(
            chunk=chunk,
            document_id=document_id,
            document_name=document_name,
        )
        for chunk in chunks
    ]

    chunks_output = {
        "document_id": document_id,
        "document_name": document_name,

        "tokenizer": {
            "type": "approximate",
            "production_ready": False,
        },

        "chunking_config": asdict(config),

        "statistics": statistics,

        "chunks": serialized_chunks,
    }

    # ---------------------------------------------
    # BUILD VALIDATION OUTPUT
    # ---------------------------------------------

    validation_output = {
        "document_id": document_id,
        "document_name": document_name,

        "tokenizer": "ApproximateTokenizer",

        "chunking_config": asdict(config),

        "min_chunk_tokens_enforced": False,

        "validation": validation_report.to_dict(),
    }

    # ---------------------------------------------
    # RETURN PROCESSING RESULT
    # ---------------------------------------------

    return {
        "input_path": input_path,
        "document_id": document_id,
        "document_name": document_name,

        "chunks": chunks,
        "serialized_chunks": serialized_chunks,

        "statistics": statistics,

        "validation_report": validation_report,

        "chunks_output": chunks_output,
        "validation_output": validation_output,
    }


# ---------------------------------------------------------
# PRINT DOCUMENT VALIDATION SUMMARY
# ---------------------------------------------------------

def print_document_summary(
    result: dict[str, Any],
) -> None:
    """
    Print the validation summary for one document.
    """

    report = result["validation_report"]

    print("\n" + "=" * 65)
    print(f"CHUNKING SUMMARY: {result['document_name']}")
    print("=" * 65)

    print(f"Semantic groups: {result['statistics']['semantic_group_count']}")
    print(f"Content units: {result['statistics']['content_unit_count']}")
    print(f"Chunks: {report.chunk_count}")

    print(f"Total tokens: {report.total_tokens}")
    print(f"Minimum tokens: {report.min_tokens}")
    print(f"Maximum tokens: {report.max_tokens}")
    print(f"Mean tokens: {report.mean_tokens:.2f}")
    print(f"Median tokens: {report.median_tokens}")

    print(f"Within token limit: {report.within_limit_count}")
    print(f"Over-limit chunks: {len(report.over_limit_chunks)}")
    print(f"Token-count mismatches: {len(report.token_count_mismatches)}")
    print(f"Empty chunks: {len(report.empty_chunk_ids)}")
    print(f"Duplicate chunk IDs: {len(report.duplicate_chunk_ids)}")
    print(f"Missing provenance: {len(report.missing_provenance)}")
    print(f"Mixed-section chunks: {len(report.mixed_section_chunks)}")
    print(f"Detected overlaps: {len(report.overlaps)}")


# ---------------------------------------------------------
# SAVE ONE DOCUMENT'S OUTPUTS
# ---------------------------------------------------------

def save_document_outputs(
    result: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    """
    Save one document's chunks and validation report.
    """

    document_id = result["document_id"]

    chunks_path = output_dir / f"{document_id}_chunks.json"
    validation_path = output_dir / f"{document_id}_validation.json"

    save_json(
        chunks_path,
        result["chunks_output"],
    )

    save_json(
        validation_path,
        result["validation_output"],
    )

    return chunks_path, validation_path


# ---------------------------------------------------------
# CORPUS VALIDATION
# ---------------------------------------------------------

def validate_corpus(
    document_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Validate corpus-level integrity.

    Per-document token and overlap validation has already
    been performed independently by validate_chunks().

    This function checks:
    - Duplicate document IDs.
    - Globally duplicate serialized chunk IDs.
    - Chunk/document membership.
    - Per-document serialized chunk counts.
    - Aggregate chunk counts and token totals.
    """

    errors: list[str] = []

    document_ids = [
        result["document_id"]
        for result in document_results
    ]

    duplicate_document_ids = [
        document_id
        for document_id, count in Counter(document_ids).items()
        if count > 1
    ]

    if duplicate_document_ids:
        errors.append(
            "Duplicate document IDs: "
            + ", ".join(duplicate_document_ids)
        )

    all_serialized_chunks = [
        chunk
        for result in document_results
        for chunk in result["serialized_chunks"]
    ]

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in all_serialized_chunks
    ]

    duplicate_chunk_ids = [
        chunk_id
        for chunk_id, count in Counter(chunk_ids).items()
        if count > 1
    ]

    if duplicate_chunk_ids:
        errors.append(
            f"Duplicate serialized chunk IDs: {duplicate_chunk_ids}"
        )

    # ---------------------------------------------
    # CHECK DOCUMENT MEMBERSHIP
    # ---------------------------------------------

    # membership_errors = []

    # for result in document_results:

    #     expected_document_id = result["document_id"]

    #     for chunk in result["serialized_chunks"]:

    #         if chunk.get("document_id") != expected_document_id:
    #             membership_errors.append(
    #                 {
    #                     "chunk_id": chunk.get("chunk_id"),
    #                     "expected_document_id": expected_document_id,
    #                     "actual_document_id": chunk.get("document_id"),
    #                 }
    #             )

    # if membership_errors:
    #     errors.append(
    #         f"{len(membership_errors)} chunks have incorrect document membership."
    #     )


    # ---------------------------------------------
    # CHECK DOCUMENT MEMBERSHIP AND CHUNK ID PREFIX
    # ---------------------------------------------

    membership_errors = []
    chunk_id_prefix_errors = []

    for result in document_results:

        expected_document_id = result["document_id"]

        for chunk in result["serialized_chunks"]:

            chunk_id = chunk.get("chunk_id", "")

            # Verify document membership.
            if chunk.get("document_id") != expected_document_id:
                membership_errors.append(
                    {
                        "chunk_id": chunk_id,
                        "expected_document_id": expected_document_id,
                        "actual_document_id": chunk.get("document_id"),
                    }
                )

            # Verify globally unique ID convention.
            expected_prefix = f"{expected_document_id}_"

            if not chunk_id.startswith(expected_prefix):
                chunk_id_prefix_errors.append(
                    {
                        "chunk_id": chunk_id,
                        "expected_prefix": expected_prefix,
                    }
                )

    if membership_errors:
        errors.append(
            f"{len(membership_errors)} chunks have incorrect document membership."
        )

    if chunk_id_prefix_errors:
        errors.append(
            f"{len(chunk_id_prefix_errors)} chunks have invalid document ID prefixes."
        )
    # ---------------------------------------------
    # CHECK PER-DOCUMENT CHUNK COUNTS
    # ---------------------------------------------

    document_statistics = []

    for result in document_results:

        expected_count = result["statistics"]["chunk_count"]
        actual_count = len(result["serialized_chunks"])

        count_matches = expected_count == actual_count

        if not count_matches:
            errors.append(
                f"Chunk count mismatch for document "
                f"{result['document_id']}: "
                f"expected {expected_count}, got {actual_count}."
            )

        document_statistics.append(
            {
                "document_id": result["document_id"],
                "document_name": result["document_name"],
                "chunk_count": actual_count,
                "total_tokens": result["statistics"]["total_tokens"],
                "chunk_count_matches": count_matches,
            }
        )

    # ---------------------------------------------
    # AGGREGATE STATISTICS
    # ---------------------------------------------

    total_chunks = len(all_serialized_chunks)

    total_document_chunks = sum(
        result["statistics"]["chunk_count"]
        for result in document_results
    )

    total_tokens = sum(
        result["validation_report"].total_tokens
        for result in document_results
    )

    aggregate_count_matches = (
        total_chunks == total_document_chunks
    )

    if not aggregate_count_matches:
        errors.append(
            "Aggregate chunk count does not match the sum "
            "of individual document chunk counts."
        )

    return {
        "valid": len(errors) == 0,

        "document_count": len(document_results),
        "chunk_count": total_chunks,
        "total_tokens": total_tokens,

        "unique_document_ids": len(set(document_ids)),
        "unique_chunk_ids": len(set(chunk_ids)),

        "duplicate_document_ids": duplicate_document_ids,
        "duplicate_chunk_ids": duplicate_chunk_ids,

        "membership_errors": membership_errors,

        "chunk_id_prefix_errors": chunk_id_prefix_errors,

        "aggregate_chunk_count_matches": aggregate_count_matches,

        "documents": document_statistics,

        "errors": errors,
    }


# ---------------------------------------------------------
# RUN ONE DOCUMENT
# ---------------------------------------------------------

def run_chunking(
    input_path: Path,
    output_dir: Path,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
) -> dict[str, Any]:
    """
    Process one document and preserve the original
    single-document output filenames.
    """

    tokenizer = ApproximateTokenizer()

    config = ChunkingConfig(
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )

    result = process_document(
        input_path=input_path,
        tokenizer=tokenizer,
        config=config,
    )

    print_document_summary(result)

    document_output_dir = output_dir / "chunks"

    chunks_path, validation_path = save_document_outputs(
        result=result,
        output_dir=document_output_dir,
    )

    print("\nSaved outputs:")
    print(f"  Chunks:    {chunks_path}")
    print(f"  Validation: {validation_path}")

    print("\nSingle-document chunking completed.")

    return result


# ---------------------------------------------------------
# RUN ENTIRE CORPUS
# ---------------------------------------------------------

def run_corpus_chunking(
    input_dir: Path,
    output_dir: Path,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
) -> dict[str, Any]:
    """
    Discover and process every structured document.

    Each document is processed and validated independently.

    Individual outputs are saved under output_dir/chunks/.
    Combined corpus outputs are saved directly under output_dir.
    """

    print("\n" + "=" * 70)
    print("MULTI-DOCUMENT RAG CHUNKING PIPELINE")
    print("=" * 70)

    # ---------------------------------------------
    # 1. DISCOVER DOCUMENTS
    # ---------------------------------------------

    print("\n[1/5] Discovering structured documents...")

    document_paths = discover_structured_documents(input_dir)

    print(f"Documents discovered: {len(document_paths)}")

    for path in document_paths:
        print(f"  {path.name}")

    # ---------------------------------------------
    # 2. INITIALIZE SHARED CONFIGURATION
    # ---------------------------------------------

    print("\n[2/5] Initializing tokenizer and configuration...")

    tokenizer = ApproximateTokenizer()

    config = ChunkingConfig(
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )

    print(f"Tokenizer: {type(tokenizer).__name__}")
    print(f"Maximum tokens: {config.max_tokens}")
    print(f"Overlap tokens: {config.overlap_tokens}")

    # ---------------------------------------------
    # 3. PROCESS EACH DOCUMENT
    # ---------------------------------------------

    print("\n[3/5] Processing documents...")

    document_results = []

    for index, input_path in enumerate(document_paths, start=1):

        print("\n" + "#" * 70)
        print(
            f"DOCUMENT {index}/{len(document_paths)}: "
            f"{input_path.name}"
        )
        print("#" * 70)

        result = process_document(
            input_path=input_path,
            tokenizer=tokenizer,
            config=config,
        )

        document_results.append(result)

        print_document_summary(result)

    # ---------------------------------------------
    # 4. VALIDATE CORPUS
    # ---------------------------------------------

    print("\n[4/5] Validating combined corpus...")

    corpus_validation = validate_corpus(document_results)

    print(f"Documents: {corpus_validation['document_count']}")
    print(f"Chunks: {corpus_validation['chunk_count']}")
    print(f"Total tokens: {corpus_validation['total_tokens']}")
    print(f"Unique chunk IDs: {corpus_validation['unique_chunk_ids']}")

    print(
        "Corpus validation: "
        + ("PASSED" if corpus_validation["valid"] else "FAILED")
    )

    if corpus_validation["errors"]:
        for error in corpus_validation["errors"]:
            print(f"  ERROR: {error}")

        raise ValueError(
            "Corpus validation failed. No combined corpus outputs were saved."
        )

    # ---------------------------------------------
    # 5. SAVE ALL OUTPUTS
    # ---------------------------------------------

    print("\n[5/5] Saving document and corpus outputs...")

    document_output_dir = output_dir / "chunks"

    document_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    document_output_paths = []

    for result in document_results:

        paths = save_document_outputs(
            result=result,
            output_dir=document_output_dir,
        )

        document_output_paths.append(paths)

    # ---------------------------------------------
    # BUILD COMBINED CORPUS
    # ---------------------------------------------

    combined_chunks = [
        chunk
        for result in document_results
        for chunk in result["serialized_chunks"]
    ]

    total_original_elements = sum(
        result["statistics"]["original_element_count"]
        for result in document_results
    )

    total_content_units = sum(
        result["statistics"]["content_unit_count"]
        for result in document_results
    )

    combined_chunks_output = {
        "corpus": {
            "document_count": len(document_results),
            "document_ids": [
                result["document_id"]
                for result in document_results
            ],
        },

        "tokenizer": {
            "type": "approximate",
            "production_ready": False,
        },

        "chunking_config": asdict(config),

        "statistics": {
            "document_count": len(document_results),
            "original_element_count": total_original_elements,
            "content_unit_count": total_content_units,
            "chunk_count": len(combined_chunks),
            "total_tokens": corpus_validation["total_tokens"],
        },

        "chunks": combined_chunks,
    }

    # ---------------------------------------------
    # BUILD COMBINED VALIDATION REPORT
    # ---------------------------------------------

    combined_validation_output = {
        "corpus": {
            "document_count": len(document_results),
            "document_ids": [
                result["document_id"]
                for result in document_results
            ],
        },

        "tokenizer": "ApproximateTokenizer",

        "chunking_config": asdict(config),

        "min_chunk_tokens_enforced": False,

        "corpus_validation": corpus_validation,

        "document_validation": [
            result["validation_output"]
            for result in document_results
        ],
    }

    # ---------------------------------------------
    # SAVE CORPUS FILES
    # ---------------------------------------------

    combined_chunks_path = output_dir / "chunks.json"
    combined_validation_path = output_dir / "chunk_validation.json"

    save_json(
        combined_chunks_path,
        combined_chunks_output,
    )

    save_json(
        combined_validation_path,
        combined_validation_output,
    )

    # ---------------------------------------------
    # FINAL CORPUS SUMMARY
    # ---------------------------------------------

    print("\n" + "=" * 70)
    print("CORPUS CHUNKING SUMMARY")
    print("=" * 70)

    print(f"Documents processed: {len(document_results)}")
    print(f"Original elements: {total_original_elements}")
    print(f"Content units: {total_content_units}")
    print(f"Total chunks: {len(combined_chunks)}")
    print(f"Total tokens: {corpus_validation['total_tokens']}")
    print(f"Unique chunk IDs: {corpus_validation['unique_chunk_ids']}")

    print("\nDocument breakdown:")

    for document in corpus_validation["documents"]:
        print(
            f"  {document['document_name']}: "
            f"{document['chunk_count']} chunks, "
            f"{document['total_tokens']} tokens"
        )

    print("\nCorpus validation: PASSED")

    print("\nCombined outputs:")
    print(f"  {combined_chunks_path}")
    print(f"  {combined_validation_path}")

    print("\nPer-document outputs:")

    for chunks_path, validation_path in document_output_paths:
        print(f"  {chunks_path}")
        print(f"  {validation_path}")

    print("\nMulti-document chunking pipeline completed.")

    return {
        "document_results": document_results,
        "corpus_validation": corpus_validation,
        "chunks_output": combined_chunks_output,
        "validation_output": combined_validation_output,
    }


# ---------------------------------------------------------
# COMMAND-LINE ENTRY POINT
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run document semantic chunking "
            "for one document or an entire corpus."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Optional path to one structured document JSON. "
            "If omitted, all structured documents are processed."
        ),
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing *_structured.json files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated chunk files.",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=500,
        help="Maximum target tokens per chunk.",
    )

    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=50,
        help="Target overlap between adjacent chunks.",
    )

    args = parser.parse_args()

    input_dir = (
        args.input_dir
        if args.input_dir.is_absolute()
        else PROJECT_ROOT / args.input_dir
    )

    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else PROJECT_ROOT / args.output_dir
    )

    if args.input is not None:

        input_path = (
            args.input
            if args.input.is_absolute()
            else PROJECT_ROOT / args.input
        )

        run_chunking(
            input_path=input_path,
            output_dir=output_dir,
            max_tokens=args.max_tokens,
            overlap_tokens=args.overlap_tokens,
        )

    else:

        run_corpus_chunking(
            input_dir=input_dir,
            output_dir=output_dir,
            max_tokens=args.max_tokens,
            overlap_tokens=args.overlap_tokens,
        )


if __name__ == "__main__":
    main()
