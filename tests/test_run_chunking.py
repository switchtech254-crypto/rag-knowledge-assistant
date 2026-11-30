
import json

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.run_chunking import (
    discover_structured_documents,
    load_structured_document,
    validate_corpus,
    serialize_chunk,
    serialize_section,
    prepare_group_content_units,
    save_json,
    save_document_outputs,
    run_chunking,
    run_corpus_chunking,
)
from src.preprocessing.chunker import (
    Chunk,
    SectionContext,
    SemanticGroup,
    TrackedElement,
)
import scripts.run_chunking as chunking_runner

# =========================================================
# TEST HELPERS
# =========================================================

def create_structured_document(
    document_id="document_001",
    document_name="sample.pdf",
):
    """
    Create a minimal valid structured document.
    """

    return {
        "document_id": document_id,
        "document_name": document_name,
        "elements": [
            {
                "element_type": "text",
                "text": "Sample document content.",
                "source_pages": [1],
                "source_block_ids": [1],
                "source_line_ids": [1],
            }
        ],
    }


def create_document_result(
    document_id="document_001",
    document_name="sample.pdf",
    chunks=None,
    expected_chunk_count=None,
    total_tokens=100,
):
    """
    Create a lightweight result resembling process_document().

    This avoids running the complete chunking pipeline
    when testing corpus validation.
    """

    if chunks is None:
        chunks = [
            {
                "chunk_id": f"{document_id}_chunk_000000",
                "document_id": document_id,
                "document_name": document_name,
            }
        ]

    if expected_chunk_count is None:
        expected_chunk_count = len(chunks)

    return {
        "document_id": document_id,
        "document_name": document_name,
        "serialized_chunks": chunks,
        "statistics": {
            "chunk_count": expected_chunk_count,
            "total_tokens": total_tokens,
        },
        "validation_report": SimpleNamespace(
            total_tokens=total_tokens
        ),
    }


def create_tracked_element(
    element,
    section=None,
    ignored_as_toc=False,
):
    """
    Create a TrackedElement with realistic section context.
    """

    if section is None:
        section = SectionContext(
            document_section="CHAPTER ONE",
            chapter="1",
            chapter_title="INTRODUCTION",
            headings=("Background",),
        )

    return TrackedElement(
        element=element,
        section=section,
        ignored_as_toc=ignored_as_toc,
    )


def create_semantic_group(
    group_index,
    elements,
    section=None,
):
    """
    Create a SemanticGroup from structured element dictionaries.

    Elements can also be supplied as existing TrackedElement
    instances when their individual metadata matters.
    """

    if section is None:
        section = SectionContext(
            document_section="CHAPTER ONE",
            chapter="1",
            chapter_title="INTRODUCTION",
            headings=("Background",),
        )

    tracked_elements = tuple(
        element
        if isinstance(element, TrackedElement)
        else create_tracked_element(
            element=element,
            section=section,
        )
        for element in elements
    )

    return SemanticGroup(
        group_index=group_index,
        section=section,
        elements=tracked_elements,
    )


def create_runner_result(
    document_id="document_001",
    document_name="sample.pdf",
    total_tokens=100,
):
    """
    Create a complete lightweight result resembling
    process_document() for runner integration tests.
    """

    serialized_chunks = [
        {
            "chunk_id": f"{document_id}_chunk_000000",
            "document_id": document_id,
            "document_name": document_name,
            "chunk_index": 0,
            "group_index": 0,
            "content": "Sample document content.",
            "text": "Sample document content.",
            "token_count": total_tokens,
        }
    ]

    return {
        "input_path": Path(f"{document_id}.json"),
        "document_id": document_id,
        "document_name": document_name,

        "chunks": [],
        "serialized_chunks": serialized_chunks,

        "statistics": {
            "original_element_count": 10,
            "content_unit_count": 5,
            "chunk_count": 1,
            "total_tokens": total_tokens,
        },

        "validation_report": SimpleNamespace(
            total_tokens=total_tokens,
        ),

        "chunks_output": {
            "document_id": document_id,
            "document_name": document_name,
            "chunks": serialized_chunks,
        },

        "validation_output": {
            "document_id": document_id,
            "document_name": document_name,
            "valid": True,
        },
    }


# =========================================================
# RUNNER INTEGRATION TESTS
# =========================================================

def test_run_chunking_saves_outputs_inside_chunks_directory(
    tmp_path,
    monkeypatch,
):
    """
    Single-document execution must save its outputs
    inside output_dir/chunks/.
    """

    result = create_runner_result()

    monkeypatch.setattr(
        chunking_runner,
        "process_document",
        lambda **kwargs: result,
    )

    monkeypatch.setattr(
        chunking_runner,
        "print_document_summary",
        lambda result: None,
    )

    output_dir = tmp_path / "output"

    returned_result = run_chunking(
        input_path=Path("sample.json"),
        output_dir=output_dir,
    )

    chunks_path = (
        output_dir
        / "chunks"
        / "document_001_chunks.json"
    )

    validation_path = (
        output_dir
        / "chunks"
        / "document_001_validation.json"
    )

    assert returned_result is result

    assert chunks_path.exists()
    assert validation_path.exists()

    chunks_data = json.loads(
        chunks_path.read_text(encoding="utf-8")
    )

    assert chunks_data["document_id"] == "document_001"
    assert len(chunks_data["chunks"]) == 1


def test_run_chunking_preserves_existing_combined_corpus_files(
    tmp_path,
    monkeypatch,
):
    """
    Single-document execution must not overwrite
    existing combined corpus output files.
    """

    result = create_runner_result()

    monkeypatch.setattr(
        chunking_runner,
        "process_document",
        lambda **kwargs: result,
    )

    monkeypatch.setattr(
        chunking_runner,
        "print_document_summary",
        lambda result: None,
    )

    output_dir = tmp_path / "output"
    output_dir.mkdir()

    combined_chunks = output_dir / "chunks.json"
    combined_validation = output_dir / "chunk_validation.json"

    combined_chunks.write_text(
        '{"existing": "corpus chunks"}',
        encoding="utf-8",
    )

    combined_validation.write_text(
        '{"existing": "corpus validation"}',
        encoding="utf-8",
    )

    run_chunking(
        input_path=Path("sample.json"),
        output_dir=output_dir,
    )

    assert json.loads(
        combined_chunks.read_text(encoding="utf-8")
    ) == {"existing": "corpus chunks"}

    assert json.loads(
        combined_validation.read_text(encoding="utf-8")
    ) == {"existing": "corpus validation"}

    assert (
        output_dir
        / "chunks"
        / "document_001_chunks.json"
    ).exists()


def create_valid_corpus_report(document_results):
    """
    Create a valid corpus-level report for runner tests.
    """

    documents = [
        {
            "document_id": result["document_id"],
            "document_name": result["document_name"],
            "chunk_count": result["statistics"]["chunk_count"],
            "total_tokens": result["statistics"]["total_tokens"],
        }
        for result in document_results
    ]

    return {
        "valid": True,
        "document_count": len(document_results),
        "chunk_count": sum(
            document["chunk_count"]
            for document in documents
        ),
        "total_tokens": sum(
            document["total_tokens"]
            for document in documents
        ),
        "unique_chunk_ids": sum(
            len(result["serialized_chunks"])
            for result in document_results
        ),
        "documents": documents,
        "errors": [],
    }

def create_valid_corpus_report(document_results):
    """
    Create a valid corpus-level report for runner tests.
    """

    documents = [
        {
            "document_id": result["document_id"],
            "document_name": result["document_name"],
            "chunk_count": result["statistics"]["chunk_count"],
            "total_tokens": result["statistics"]["total_tokens"],
        }
        for result in document_results
    ]

    return {
        "valid": True,
        "document_count": len(document_results),
        "chunk_count": sum(
            document["chunk_count"]
            for document in documents
        ),
        "total_tokens": sum(
            document["total_tokens"]
            for document in documents
        ),
        "unique_chunk_ids": sum(
            len(result["serialized_chunks"])
            for result in document_results
        ),
        "documents": documents,
        "errors": [],
    }


def test_run_corpus_chunking_saves_individual_and_combined_outputs(
    tmp_path,
    monkeypatch,
):
    """
    Corpus execution must save:
    1. Individual document outputs.
    2. One combined chunks file.
    3. One combined validation file.
    """

    first_result = create_runner_result(
        document_id="document_001",
        document_name="first.pdf",
        total_tokens=100,
    )

    second_result = create_runner_result(
        document_id="document_002",
        document_name="second.pdf",
        total_tokens=200,
    )

    document_paths = [
        Path("first.json"),
        Path("second.json"),
    ]

    results_by_name = {
        "first.json": first_result,
        "second.json": second_result,
    }

    monkeypatch.setattr(
        chunking_runner,
        "discover_structured_documents",
        lambda input_dir: document_paths,
    )

    monkeypatch.setattr(
        chunking_runner,
        "process_document",
        lambda input_path, **kwargs: results_by_name[
            input_path.name
        ],
    )

    monkeypatch.setattr(
        chunking_runner,
        "print_document_summary",
        lambda result: None,
    )

    monkeypatch.setattr(
        chunking_runner,
        "validate_corpus",
        create_valid_corpus_report,
    )

    output_dir = tmp_path / "output"

    returned = run_corpus_chunking(
        input_dir=tmp_path / "input",
        output_dir=output_dir,
    )

    # Combined output files.

    combined_chunks_path = output_dir / "chunks.json"
    combined_validation_path = (
        output_dir / "chunk_validation.json"
    )

    assert combined_chunks_path.exists()
    assert combined_validation_path.exists()

    # Individual document output files.

    for document_id in (
        "document_001",
        "document_002",
    ):
        assert (
            output_dir
            / "chunks"
            / f"{document_id}_chunks.json"
        ).exists()

        assert (
            output_dir
            / "chunks"
            / f"{document_id}_validation.json"
        ).exists()

    # Verify combined chunk output.

    combined_data = json.loads(
        combined_chunks_path.read_text(encoding="utf-8")
    )

    assert combined_data["corpus"]["document_count"] == 2

    assert combined_data["corpus"]["document_ids"] == [
        "document_001",
        "document_002",
    ]

    assert combined_data["statistics"]["chunk_count"] == 2
    assert combined_data["statistics"]["total_tokens"] == 300

    assert len(combined_data["chunks"]) == 2

    # Verify validation output.

    validation_data = json.loads(
        combined_validation_path.read_text(encoding="utf-8")
    )

    assert validation_data["min_chunk_tokens_enforced"] is False

    assert len(validation_data["document_validation"]) == 2

    # Verify returned result.

    assert len(returned["document_results"]) == 2
    assert returned["corpus_validation"]["valid"] is True

    assert returned["chunks_output"] == combined_data
    assert returned["validation_output"] == validation_data



def test_run_corpus_chunking_does_not_save_outputs_when_validation_fails(
    tmp_path,
    monkeypatch,
):
    """
    Failed corpus validation must prevent all output writes.
    """

    result = create_runner_result()

    monkeypatch.setattr(
        chunking_runner,
        "discover_structured_documents",
        lambda input_dir: [Path("sample.json")],
    )

    monkeypatch.setattr(
        chunking_runner,
        "process_document",
        lambda **kwargs: result,
    )

    monkeypatch.setattr(
        chunking_runner,
        "print_document_summary",
        lambda result: None,
    )

    invalid_report = {
        "valid": False,
        "document_count": 1,
        "chunk_count": 1,
        "total_tokens": 100,
        "unique_chunk_ids": 1,
        "documents": [],
        "errors": [
            "Simulated corpus validation failure."
        ],
    }

    monkeypatch.setattr(
        chunking_runner,
        "validate_corpus",
        lambda results: invalid_report,
    )

    output_dir = tmp_path / "output"

    with pytest.raises(
        ValueError,
        match="Corpus validation failed",
    ):
        run_corpus_chunking(
            input_dir=tmp_path / "input",
            output_dir=output_dir,
        )

    # No output directory should have been created.
    assert not output_dir.exists()


# =========================================================
# GROUP CONTENT UNIT PREPARATION TESTS
# =========================================================

def test_prepare_group_content_units_supports_all_element_types():
    """
    Verify that text, tables, command groups and code
    are all converted into ContentUnit objects.
    """

    elements = [
        {
            "element_type": "text",
            "text": "First paragraph.\n\nSecond paragraph.",
            "source_pages": [1],
            "source_block_ids": [1],
            "source_line_ids": [1, 2],
        },
        {
            "element_type": "table",
            "headers": ["Name", "Score"],
            "rows": [
                ["Alice", 90],
                ["Bob", 85],
            ],
            "source_pages": [2],
            "source_block_ids": [2],
            "source_line_ids": [3],
        },
        {
            "element_type": "command_group",
            "text": "Step 1: Start Redis\n$ redis-server",
            "source_pages": [3],
            "source_block_ids": [3],
            "source_line_ids": [4, 5],
        },
        {
            "element_type": "code",
            "text": (
                "import math\n\n"
                "def calculate_area(radius):\n"
                "    return math.pi * radius ** 2\n"
            ),
            "source_pages": [4],
            "source_block_ids": [4],
            "source_line_ids": [6, 7, 8, 9],
        },
    ]

    group = create_semantic_group(
        group_index=5,
        elements=elements,
    )

    units = prepare_group_content_units([group])

    assert units

    assert all(unit.group_index == 5 for unit in units)

    assert [unit.unit_index for unit in units] == list(
        range(len(units))
    )

    assert [unit.element_type for unit in units] == [
        "text",
        "text",
        "table",
        "table",
        "command_group",
        "code",
        "code",
    ]

    assert units[0].text == "First paragraph."
    assert units[1].text == "Second paragraph."

    assert units[2].text == "Name | Score\nAlice | 90"
    assert units[3].text == "Name | Score\nBob | 85"

    assert units[4].text == elements[2]["text"]

    assert units[5].text == "import math\n\n"
    assert units[6].text == (
        "def calculate_area(radius):\n"
        "    return math.pi * radius ** 2\n"
    )

    assert units[0].atomic is False
    assert units[2].atomic is True
    assert units[4].atomic is True
    assert units[5].atomic is True
    assert units[6].atomic is True


def test_prepare_group_content_units_skips_headings_and_toc_entries():
    """
    Headings provide context but do not become content units.

    TOC entries must also be ignored.
    """

    elements = [
        {
            "element_type": "heading",
            "text": "Background",
        },
        create_tracked_element(
            element={
                "element_type": "text",
                "text": "This is a table of contents entry.",
            },
            ignored_as_toc=True,
        ),
        {
            "element_type": "text",
            "text": "This is actual document content.",
        },
    ]

    group = create_semantic_group(
        group_index=1,
        elements=elements,
    )

    units = prepare_group_content_units([group])

    assert len(units) == 1
    assert units[0].text == "This is actual document content."
    assert units[0].element_type == "text"


def test_prepare_group_content_units_resets_indices_per_group():
    """
    Each semantic group starts its unit indexing at zero.
    """

    first_group = create_semantic_group(
        group_index=1,
        elements=[
            {
                "element_type": "text",
                "text": "First group paragraph one.\n\n"
                        "First group paragraph two.",
            }
        ],
    )

    second_group = create_semantic_group(
        group_index=2,
        elements=[
            {
                "element_type": "text",
                "text": "Second group paragraph one.\n\n"
                        "Second group paragraph two.",
            }
        ],
    )

    units = prepare_group_content_units(
        [first_group, second_group]
    )

    first_group_units = [
        unit for unit in units
        if unit.group_index == 1
    ]

    second_group_units = [
        unit for unit in units
        if unit.group_index == 2
    ]

    assert [unit.unit_index for unit in first_group_units] == [
        0, 1
    ]

    assert [unit.unit_index for unit in second_group_units] == [
        0, 1
    ]


def test_prepare_group_content_units_preserves_section_context():
    """
    Every prepared unit must retain its originating
    tracked element's section context.
    """

    section = SectionContext(
        document_section="CHAPTER TWO",
        chapter="2",
        chapter_title="LITERATURE REVIEW",
        headings=("Related Work",),
    )

    group = create_semantic_group(
        group_index=3,
        section=section,
        elements=[
            {
                "element_type": "text",
                "text": "Section-specific content.",
            }
        ],
    )

    units = prepare_group_content_units([group])

    assert len(units) == 1
    assert units[0].section == section
    assert units[0].section.chapter_title == "LITERATURE REVIEW"
    assert units[0].section.current_heading == "Related Work"


def test_prepare_group_content_units_rejects_unsupported_types():
    """
    Unsupported element types must produce a clear error
    rather than being silently discarded.
    """

    group = create_semantic_group(
        group_index=7,
        elements=[
            {
                "element_type": "image",
                "text": "An image description.",
            }
        ],
    )

    with pytest.raises(
        ValueError,
        match="Unsupported element type 'image'",
    ):
        prepare_group_content_units([group])


def test_prepare_group_content_units_handles_empty_content():
    """
    Empty text and command-group elements should not
    produce empty ContentUnit objects.
    """

    group = create_semantic_group(
        group_index=8,
        elements=[
            {
                "element_type": "text",
                "text": "   ",
            },
            {
                "element_type": "command_group",
                "text": "",
            },
        ],
    )

    units = prepare_group_content_units([group])

    assert units == []




# =========================================================
# JSON AND DOCUMENT OUTPUT PERSISTENCE TESTS
# =========================================================

def test_save_json_creates_missing_parent_directories(tmp_path):
    """
    Saving JSON should automatically create missing
    parent directories.
    """

    output_path = (
        tmp_path
        / "nested"
        / "outputs"
        / "document.json"
    )

    data = {
        "document_id": "document_001",
        "chunks": [],
    }

    save_json(output_path, data)

    assert output_path.exists()
    assert output_path.is_file()

    with output_path.open("r", encoding="utf-8") as file:
        result = json.load(file)

    assert result == data


def test_save_json_preserves_unicode_content(tmp_path):
    """
    JSON serialization should preserve Unicode characters
    using UTF-8 encoding.
    """

    output_path = tmp_path / "unicode.json"

    data = {
        "content": "Machine learning in Kenya — teknolojia",
        "swahili": "Habari za asubuhi",
    }

    save_json(output_path, data)

    raw_content = output_path.read_text(encoding="utf-8")

    assert "teknolojia" in raw_content
    assert "Habari za asubuhi" in raw_content
    assert "\\u" not in raw_content

    with output_path.open("r", encoding="utf-8") as file:
        result = json.load(file)

    assert result == data


def test_save_document_outputs_creates_expected_files(tmp_path):
    """
    Each document should receive its own chunks and
    validation JSON files.
    """

    result = {
        "document_id": "document_001",
        "document_name": "sample.pdf",
        "chunks_output": {
            "document_id": "document_001",
            "document_name": "sample.pdf",
            "chunks": [
                {
                    "chunk_id": "document_001_chunk_000000",
                    "content": "Sample content.",
                    "token_count": 3,
                }
            ],
        },
        "validation_output": {
            "valid": True,
            "chunk_count": 1,
            "errors": [],
        },
    }

    output_dir = tmp_path / "chunks"

    chunks_path, validation_path = save_document_outputs(
        result=result,
        output_dir=output_dir,
    )

    assert chunks_path == (
        output_dir / "document_001_chunks.json"
    )

    assert validation_path == (
        output_dir / "document_001_validation.json"
    )

    assert chunks_path.exists()
    assert validation_path.exists()

    with chunks_path.open("r", encoding="utf-8") as file:
        chunks_data = json.load(file)

    with validation_path.open("r", encoding="utf-8") as file:
        validation_data = json.load(file)

    assert chunks_data == result["chunks_output"]
    assert validation_data == result["validation_output"]


def test_save_document_outputs_keeps_documents_separate(tmp_path):
    """
    Saving multiple documents must not overwrite
    another document's output files.
    """

    first_result = {
        "document_id": "document_001",
        "chunks_output": {
            "chunks": [
                {"chunk_id": "document_001_chunk_000000"}
            ]
        },
        "validation_output": {
            "valid": True,
        },
    }

    second_result = {
        "document_id": "document_002",
        "chunks_output": {
            "chunks": [
                {"chunk_id": "document_002_chunk_000000"}
            ]
        },
        "validation_output": {
            "valid": True,
        },
    }

    output_dir = tmp_path / "chunks"

    first_paths = save_document_outputs(
        first_result,
        output_dir,
    )

    second_paths = save_document_outputs(
        second_result,
        output_dir,
    )

    assert first_paths[0] != second_paths[0]
    assert first_paths[1] != second_paths[1]

    assert first_paths[0].exists()
    assert first_paths[1].exists()
    assert second_paths[0].exists()
    assert second_paths[1].exists()

    with first_paths[0].open("r", encoding="utf-8") as file:
        first_chunks = json.load(file)

    with second_paths[0].open("r", encoding="utf-8") as file:
        second_chunks = json.load(file)

    assert first_chunks["chunks"][0]["chunk_id"].startswith(
        "document_001_"
    )

    assert second_chunks["chunks"][0]["chunk_id"].startswith(
        "document_002_"
    )

# =========================================================
# DOCUMENT DISCOVERY TESTS
# =========================================================

def test_discover_structured_documents_returns_sorted_files(
    tmp_path,
):
    """
    Only structured JSON files should be discovered,
    and results should be sorted.
    """

    filenames = [
        "z_document_structured.json",
        "a_document_structured.json",
        "raw_document.json",
        "chunks.json",
    ]

    for filename in filenames:
        (tmp_path / filename).touch()

    result = discover_structured_documents(tmp_path)

    assert [path.name for path in result] == [
        "a_document_structured.json",
        "z_document_structured.json",
    ]


def test_discover_structured_documents_rejects_missing_directory(
    tmp_path,
):
    missing_dir = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        discover_structured_documents(missing_dir)


def test_discover_structured_documents_rejects_file_path(
    tmp_path,
):
    file_path = tmp_path / "not_a_directory.json"
    file_path.touch()

    with pytest.raises(NotADirectoryError):
        discover_structured_documents(file_path)


def test_discover_structured_documents_rejects_empty_directory(
    tmp_path,
):
    with pytest.raises(
        FileNotFoundError,
        match="No structured documents found",
    ):
        discover_structured_documents(tmp_path)


# =========================================================
# STRUCTURED DOCUMENT LOADING TESTS
# =========================================================

def test_load_structured_document_loads_valid_document(
    tmp_path,
):
    document = create_structured_document()

    input_path = tmp_path / "document_structured.json"

    input_path.write_text(
        json.dumps(document),
        encoding="utf-8",
    )

    result = load_structured_document(input_path)

    assert result == document
    assert result["document_id"] == "document_001"
    assert len(result["elements"]) == 1


def test_load_structured_document_rejects_missing_file(
    tmp_path,
):
    input_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_structured_document(input_path)


def test_load_structured_document_rejects_directory(
    tmp_path,
):
    with pytest.raises(ValueError, match="not a file"):
        load_structured_document(tmp_path)


def test_load_structured_document_rejects_invalid_json(
    tmp_path,
):
    input_path = tmp_path / "invalid.json"

    input_path.write_text(
        '{"document_id": ',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_structured_document(input_path)


@pytest.mark.parametrize(
    "invalid_root",
    [
        [],
        "document",
        123,
        None,
    ],
)
def test_load_structured_document_rejects_non_object_root(
    tmp_path,
    invalid_root,
):
    input_path = tmp_path / "invalid_root.json"

    input_path.write_text(
        json.dumps(invalid_root),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="root must be a JSON object"):
        load_structured_document(input_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("document_id", ""),
        ("document_id", None),
        ("document_id", 123),
        ("document_name", ""),
        ("document_name", None),
        ("document_name", 123),
    ],
)
def test_load_structured_document_rejects_invalid_identity(
    tmp_path,
    field,
    value,
):
    document = create_structured_document()
    document[field] = value

    input_path = tmp_path / "invalid_identity.json"

    input_path.write_text(
        json.dumps(document),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid"):
        load_structured_document(input_path)


@pytest.mark.parametrize(
    "elements",
    [
        None,
        {},
        "invalid",
        [],
    ],
)
def test_load_structured_document_rejects_invalid_elements_collection(
    tmp_path,
    elements,
):
    document = create_structured_document()
    document["elements"] = elements

    input_path = tmp_path / "invalid_elements.json"

    input_path.write_text(
        json.dumps(document),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_structured_document(input_path)


def test_load_structured_document_rejects_non_object_element(
    tmp_path,
):
    document = create_structured_document()
    document["elements"] = ["not an object"]

    input_path = tmp_path / "invalid_element.json"

    input_path.write_text(
        json.dumps(document),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="is not an object"):
        load_structured_document(input_path)


def test_load_structured_document_rejects_missing_element_type(
    tmp_path,
):
    document = create_structured_document()
    document["elements"] = [{"text": "Missing element type"}]

    input_path = tmp_path / "missing_element_type.json"

    input_path.write_text(
        json.dumps(document),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no element_type"):
        load_structured_document(input_path)


# =========================================================
# CORPUS VALIDATION TESTS
# =========================================================

def test_validate_corpus_accepts_valid_corpus():
    results = [
        create_document_result(
            document_id="document_001",
            total_tokens=100,
        ),
        create_document_result(
            document_id="document_002",
            total_tokens=200,
        ),
    ]

    report = validate_corpus(results)

    assert report["valid"] is True
    assert report["document_count"] == 2
    assert report["chunk_count"] == 2
    assert report["total_tokens"] == 300
    assert report["unique_document_ids"] == 2
    assert report["unique_chunk_ids"] == 2
    assert report["errors"] == []


def test_validate_corpus_accepts_empty_corpus():
    report = validate_corpus([])

    assert report["valid"] is True
    assert report["document_count"] == 0
    assert report["chunk_count"] == 0
    assert report["total_tokens"] == 0


def test_validate_corpus_detects_duplicate_document_ids():
    results = [
        create_document_result(document_id="document_001"),
        create_document_result(document_id="document_001"),
    ]

    report = validate_corpus(results)

    assert report["valid"] is False
    assert report["duplicate_document_ids"] == [
        "document_001"
    ]


def test_validate_corpus_detects_duplicate_chunk_ids():
    shared_chunk = {
        "chunk_id": "document_001_chunk_000000",
        "document_id": "document_001",
        "document_name": "sample.pdf",
    }

    results = [
        create_document_result(
            document_id="document_001",
            chunks=[shared_chunk],
        ),
        create_document_result(
            document_id="document_002",
            chunks=[shared_chunk],
        ),
    ]

    report = validate_corpus(results)

    assert report["valid"] is False
    assert report["duplicate_chunk_ids"] == [
        "document_001_chunk_000000"
    ]


def test_validate_corpus_detects_membership_errors():
    invalid_chunk = {
        "chunk_id": "document_001_chunk_000000",
        "document_id": "document_002",
        "document_name": "another.pdf",
    }

    results = [
        create_document_result(
            document_id="document_001",
            chunks=[invalid_chunk],
        )
    ]

    report = validate_corpus(results)

    assert report["valid"] is False
    assert len(report["membership_errors"]) == 1


def test_validate_corpus_detects_chunk_id_prefix_errors():
    invalid_chunk = {
        "chunk_id": "wrong_document_chunk_000000",
        "document_id": "document_001",
        "document_name": "sample.pdf",
    }

    results = [
        create_document_result(
            document_id="document_001",
            chunks=[invalid_chunk],
        )
    ]

    report = validate_corpus(results)

    assert report["valid"] is False
    assert len(report["chunk_id_prefix_errors"]) == 1


def test_validate_corpus_detects_per_document_count_mismatch():
    results = [
        create_document_result(
            document_id="document_001",
            chunks=[],
            expected_chunk_count=1,
        )
    ]

    report = validate_corpus(results)

    assert report["valid"] is False
    assert report["documents"][0]["chunk_count_matches"] is False


def test_validate_corpus_detects_aggregate_count_mismatch():
    results = [
        create_document_result(
            document_id="document_001",
            chunks=[],
            expected_chunk_count=1,
        )
    ]

    report = validate_corpus(results)

    assert report["valid"] is False
    assert report["aggregate_chunk_count_matches"] is False



# =========================================================
# SERIALIZATION TESTS
# =========================================================

def create_section_context():
    """
    Create a representative section hierarchy.
    """

    return SectionContext(
        document_section="CHAPTER ONE",
        chapter="1",
        chapter_title="INTRODUCTION",
        appendix=None,
        appendix_title=None,
        headings=(
            "Background",
            "Problem Statement",
        ),
    )


def test_serialize_section_preserves_section_metadata():
    section = create_section_context()

    result = serialize_section(section)

    assert result["document_section"] == "CHAPTER ONE"
    assert result["chapter"] == "1"
    assert result["chapter_title"] == "INTRODUCTION"

    assert result["appendix"] is None
    assert result["appendix_title"] is None

    assert result["headings"] == [
        "Background",
        "Problem Statement",
    ]

    assert result["hierarchy"] == list(section.hierarchy)
    assert result["current_heading"] == section.current_heading


def test_serialize_chunk_prefixes_document_id():
    section = create_section_context()

    chunk = Chunk(
        chunk_id="chunk_000000",
        chunk_index=0,
        group_index=2,
        content="Sample content.",
        text="CHAPTER ONE > INTRODUCTION\n\nSample content.",
        token_count=3,
        section=section,
        elements=(),
    )

    result = serialize_chunk(
        chunk=chunk,
        document_id="document_001",
        document_name="sample.pdf",
    )

    assert result["chunk_id"] == "document_001_chunk_000000"
    assert result["document_id"] == "document_001"
    assert result["document_name"] == "sample.pdf"

    assert result["chunk_index"] == 0
    assert result["group_index"] == 2

    assert result["content"] == "Sample content."
    assert result["token_count"] == 3


def test_serialize_chunk_preserves_section_and_provenance_structure():
    section = create_section_context()

    chunk = Chunk(
        chunk_id="chunk_000001",
        chunk_index=1,
        group_index=3,
        content="Another sample.",
        text="Another sample.",
        token_count=2,
        section=section,
        elements=(),
    )

    result = serialize_chunk(
        chunk=chunk,
        document_id="document_002",
        document_name="another.pdf",
    )

    assert result["section"]["chapter_title"] == "INTRODUCTION"

    assert result["provenance"] == {
        "source_pages": [],
        "source_block_ids": [],
        "source_line_ids": [],
        "element_types": [],
    }


def test_serialize_chunk_does_not_modify_original_chunk_id():
    section = create_section_context()

    chunk = Chunk(
        chunk_id="chunk_000005",
        chunk_index=5,
        group_index=1,
        content="Original content.",
        text="Original content.",
        token_count=2,
        section=section,
        elements=(),
    )

    original_id = chunk.chunk_id

    serialize_chunk(
        chunk=chunk,
        document_id="document_003",
        document_name="document.pdf",
    )

    assert chunk.chunk_id == original_id


