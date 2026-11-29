
"""
Document structural reconstruction.

Transforms raw extracted PDF content blocks into structured elements.

Supported elements:
- Headings
- Text blocks
- Command groups
- Tables
- Source-code files and snippets

Design principles:
- Preserve original extraction data.
- Retain document/page/block/line provenance.
- Use typography, geometry, syntax and context together.
- Reconstruct source files across page boundaries.
- Avoid consuming content that belongs to other structural elements.
"""

import re
from collections import Counter, OrderedDict
from typing import Any
import ast
import io
import textwrap
import tokenize
# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

CODE_FONTS = {
    "courier",
    "couriernew",
    "consolas",
    "liberationmono",
    "dejavusansmono",
    "sourcecodepro",
    "jetbrainsmono",
    "firacode",
    "menlo",
    "monaco",
}

HEADING_PATTERN = re.compile(
    r"^(?:"
    r"appendix\s+[a-z]\s*:"
    r"|"
    r"\d+(?:\.\d+)*\.?\s+[A-Z]"
    r")",
    re.IGNORECASE,
)

ALL_CAPS_HEADING_PATTERN = re.compile(
    r"^[A-Z][A-Z\s/&-]{2,59}$"
)

COMMAND_LABEL_PATTERN = re.compile(
    r"^Command\s+(\d+)\s*:",
    re.IGNORECASE,
)

SHELL_COMMAND_PATTERN = re.compile(
    r"^(?:"
    r"~/"
    r"|/"
    r"|sudo\s+"
    r"|python(?:\d+(?:\.\d+)?)?\s+"
    r"|poetry\s+"
    r"|docker\s+"
    r"|uvicorn\s+"
    r"|gunicorn\s+"
    r"|cd\s+"
    r"|pip\s+"
    r"|git\s+"
    r"|npm\s+"
    r"|node\s+"
    r"|./"
    r")",
    re.IGNORECASE,
)

TABLE_HEADERS = {
    ("item", "cost"),
    ("phase", "activity"),
}

FILENAME_PATTERN = re.compile(
    r"^[A-Za-z0-9_.-]+\.py$",
    re.IGNORECASE,
)

FILE_PATH_PATTERN = re.compile(
    r"^#\s*(?:[\w.-]+/)+[\w.-]+\.py\s*$",
    re.IGNORECASE,
)

COMMENT_CONTINUATION_ENDINGS = {
    "is",
    "are",
    "was",
    "were",
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "for",
    "with",
    "that",
    "which",
    "as",
    "on",
    "in",
    "by",
    "so",
    "if",
    "when",
}


# ---------------------------------------------------------------------
# BASIC HELPERS
# ---------------------------------------------------------------------

def _font_is_code(font_name: str) -> bool:
    """Check whether a font is an explicitly recognized code font."""

    normalized = (
        font_name.lower()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
    )

    return any(
        font.replace("-", "").replace("_", "") in normalized
        for font in CODE_FONTS
    )


def _get_line_fonts(line: dict) -> list[str]:
    """Return distinct fonts used by a line."""

    return list(
        OrderedDict.fromkeys(
            span.get("font", "Unknown")
            for span in line.get("spans", [])
            if span.get("text", "").strip()
        )
    )


def _get_line_font_sizes(line: dict) -> list[float]:
    """Return distinct font sizes used by a line."""

    return list(
        OrderedDict.fromkeys(
            span["size"]
            for span in line.get("spans", [])
            if span.get("text", "").strip()
            and isinstance(span.get("size"), (int, float))
        )
    )


def _is_code_line(line: dict) -> bool:
    """Determine whether a line uses recognized code typography."""

    fonts = _get_line_fonts(line)

    if not fonts:
        return False

    return all(
        _font_is_code(font)
        for font in fonts
        if font.strip()
    )


def _line_y(line: dict) -> float:
    """Return the vertical center of a line."""

    bbox = line["bbox"]

    return (bbox[1] + bbox[3]) / 2


def _line_x(line: dict) -> float:
    """Return the horizontal starting position."""

    return line["bbox"][0]


def _record_sort_key(record: dict) -> tuple:
    """Return a stable reading-order sorting key."""

    bbox = record.get("bbox") or [0, 0, 0, 0]

    return (
        record["page_number"],
        bbox[1],
        bbox[0],
    )


def _is_numeric_footer_candidate(record: dict) -> bool:
    """Check whether a record could be a printed page number."""

    text = record["text"].strip()
    bbox = record.get("bbox")

    if not bbox:
        return False

    if not re.fullmatch(r"\d{1,3}", text):
        return False

    # Printed page numbers in the supplied document are
    # positioned near the lower-left part of the page.
    return (
        bbox[0] <= 130
        and bbox[1] >= 650
    )


# ---------------------------------------------------------------------
# PAGE NUMBER DETECTION
# ---------------------------------------------------------------------

def _detect_page_numbers(
    records: list[dict],
) -> set[str]:
    """
    Identify repeated printed page numbers.

    The detector uses:
    - Numeric-only text.
    - Repeated footer positioning.
    - Sequential page-number offsets.

    It does not remove arbitrary numeric text from the document.
    """

    candidates = [
        record
        for record in records
        if _is_numeric_footer_candidate(record)
    ]

    if len(candidates) < 3:
        return set()

    offsets = Counter()

    for record in candidates:

        printed_number = int(record["text"].strip())

        offset = (
            record["page_number"] - printed_number
        )

        offsets[offset] += 1

    most_common_offset, frequency = offsets.most_common(1)[0]

    if frequency < 3:
        return set()

    footer_ids = set()

    for record in candidates:

        printed_number = int(record["text"].strip())

        if (
            record["page_number"] - printed_number
            == most_common_offset
        ):
            footer_ids.add(record["line_id"])

    return footer_ids


# ---------------------------------------------------------------------
# LINE RECORD CREATION
# ---------------------------------------------------------------------

def _make_line_records(document: dict) -> list[dict]:
    """
    Flatten page content blocks into individual line records.

    Every line retains its original document, page and block
    provenance, together with typography and geometry metadata.
    """

    records = []

    for page in document.get("pages", []):

        page_number = page["page_number"]

        for block in page.get("content_blocks", []):

            block_id = block["block_id"]

            lines = block.get("lines", [])

            for line_index, line in enumerate(lines):

                text = line.get("text", "")

                if not text.strip():
                    continue

                bbox = line.get("bbox")

                if not bbox or len(bbox) != 4:
                    continue

                records.append({
                    "document_id": document["document_id"],
                    "document_name": document["document_name"],
                    "page_number": page_number,
                    "block_id": block_id,
                    "block_type": block.get("content_type", "unknown"),
                    "line_index": line_index,
                    "line_id": f"{block_id}_l{line_index}",
                    "text": text.rstrip(),
                    "bbox": bbox,
                    "fonts": _get_line_fonts(line),
                    "font_sizes": _get_line_font_sizes(line),
                    "is_code": _is_code_line(line),
                })

    return sorted(records, key=_record_sort_key)


# ---------------------------------------------------------------------
# ELEMENT CREATION
# ---------------------------------------------------------------------

def _make_element(
    document: dict,
    element_type: str,
    text: str,
    records: list[dict],
    **extra,
) -> dict:
    """Create a structured element with source provenance."""

    return {
        "document_id": document["document_id"],
        "document_name": document["document_name"],
        "element_type": element_type,
        "content_type": element_type,
        "text": text,
        "source_pages": sorted({
            record["page_number"]
            for record in records
        }),
        "source_block_ids": list(dict.fromkeys(
            record["block_id"]
            for record in records
        )),
        "source_line_ids": [
            record["line_id"]
            for record in records
        ],
        **extra,
    }


# ---------------------------------------------------------------------
# HEADING DETECTION HELPERS
# ---------------------------------------------------------------------

def _is_heading_text(text: str) -> bool:
    """Determine whether a line resembles a structural heading."""

    value = text.strip()

    if not value:
        return False

    if HEADING_PATTERN.match(value):
        return True

    if ALL_CAPS_HEADING_PATTERN.fullmatch(value):
        return True

    return False


# ---------------------------------------------------------------------
# COMMAND RECONSTRUCTION
# ---------------------------------------------------------------------

def _detect_commands(
    document: dict,
    records: list[dict],
) -> tuple[list[dict], set[str]]:
    """
    Reconstruct command groups from user-manual instructions.

    A command group ends when another command label or a strong
    structural boundary is encountered.

    Structural boundaries include:
    - Appendix and numbered headings.
    - Uppercase section headings.
    - Recognized table headers.
    """

    elements = []
    consumed = set()

    ordered = sorted(records, key=_record_sort_key)

    page_records_by_number = {}

    for record in ordered:
        page_records_by_number.setdefault(
            record["page_number"],
            [],
        ).append(record)

    for page_number, page_records in page_records_by_number.items():

        rows = _group_lines_by_y(page_records)

        table_header_ids = {
            record["line_id"]
            for row in rows
            if _is_table_header(row)
            for record in row
        }

        starts = [
            index
            for index, record in enumerate(page_records)
            if COMMAND_LABEL_PATTERN.match(
                record["text"].strip()
            )
        ]

        for position, start in enumerate(starts):

            end = len(page_records)

            for index in range(start + 1, len(page_records)):

                record = page_records[index]

                text = record["text"].strip()

                # Another command begins.
                if COMMAND_LABEL_PATTERN.match(text):
                    end = index
                    break

                # A structural heading begins.
                if _is_heading_text(text):
                    end = index
                    break

                # A table header begins.
                if record["line_id"] in table_header_ids:
                    end = index
                    break

            group = page_records[start:end]

            if not group:
                continue

            label_record = group[0]

            match = COMMAND_LABEL_PATTERN.match(
                label_record["text"].strip()
            )

            explanation = []
            commands = []

            for record in group[1:]:

                text = record["text"].strip()

                if not text:
                    continue

                if SHELL_COMMAND_PATTERN.match(text):
                    commands.append(text)
                else:
                    explanation.append(text)

            label = label_record["text"].strip()

            full_text = "\n".join([
                label,
                *explanation,
                *commands,
            ])

            elements.append(
                _make_element(
                    document,
                    "command_group",
                    full_text,
                    group,
                    command_number=int(match.group(1)),
                    explanation="\n".join(explanation),
                    commands=commands,
                )
            )

            consumed.update(
                record["line_id"]
                for record in group
            )

    return elements, consumed


# ---------------------------------------------------------------------
# TABLE RECONSTRUCTION
# ---------------------------------------------------------------------

def _group_lines_by_y(
    records: list[dict],
    tolerance: float = 2.5,
) -> list[list[dict]]:
    """Group lines that share approximately the same baseline."""

    ordered = sorted(
        records,
        key=lambda record: (
            _line_y({"bbox": record["bbox"]}),
            _line_x({"bbox": record["bbox"]}),
        ),
    )

    groups = []

    for record in ordered:

        y = _line_y({"bbox": record["bbox"]})

        if not groups:
            groups.append([record])
            continue

        previous_y = _line_y({
            "bbox": groups[-1][0]["bbox"]
        })

        if abs(y - previous_y) <= tolerance:
            groups[-1].append(record)
        else:
            groups.append([record])

    return groups


def _is_table_header(row: list[dict]) -> bool:
    """Recognize supported two-column table headers."""

    if len(row) != 2:
        return False

    values = tuple(
        record["text"].strip().lower()
        for record in sorted(row, key=_line_x)
    )

    return values in TABLE_HEADERS


def _compatible_table_row(
    row: list[dict],
    header: list[dict],
) -> bool:
    """
    Check whether a row has two cells with column spacing
    reasonably similar to the header.
    """

    if len(row) != 2:
        return False

    row = sorted(row, key=_line_x)
    header = sorted(header, key=_line_x)

    row_gap = _line_x(row[1]) - _line_x(row[0])
    header_gap = _line_x(header[1]) - _line_x(header[0])

    if header_gap <= 0:
        return False

    ratio = row_gap / header_gap

    return 0.65 <= ratio <= 1.35


def _detect_tables(
    document: dict,
    records: list[dict],
) -> tuple[list[dict], set[str]]:
    """
    Reconstruct two-column tables.

    Supports continuation onto the following page when the
    table begins near the bottom of the previous page.
    """

    page_groups = {}

    for page_number in sorted({
        record["page_number"]
        for record in records
    }):

        page_records = [
            record for record in records
            if record["page_number"] == page_number
        ]

        page_groups[page_number] = _group_lines_by_y(
            page_records
        )

    elements = []
    consumed = set()

    for page_number, rows in page_groups.items():

        for header_index, header in enumerate(rows):

            if not _is_table_header(header):
                continue

            header = sorted(header, key=_line_x)

            headers = [
                record["text"].strip()
                for record in header
            ]

            table_rows = []
            table_records = list(header)

            previous_y = _line_y({
                "bbox": header[0]["bbox"]
            })

            for row in rows[header_index + 1:]:

                row_y = _line_y({
                    "bbox": row[0]["bbox"]
                })

                if row_y - previous_y > 45:
                    break

                if not _compatible_table_row(row, header):
                    break

                sorted_row = sorted(row, key=_line_x)

                cells = [
                    record["text"].strip()
                    for record in sorted_row
                ]

                table_rows.append(cells)
                table_records.extend(sorted_row)

                previous_y = row_y

            # Handle continuation on the next page.
            next_page = page_number + 1

            if (
                table_rows
                and next_page in page_groups
                and previous_y > 600
            ):

                for row in page_groups[next_page]:

                    row_y = _line_y({
                        "bbox": row[0]["bbox"]
                    })

                    if row_y > 250:
                        break

                    if not _compatible_table_row(row, header):
                        break

                    sorted_row = sorted(row, key=_line_x)

                    cells = [
                        record["text"].strip()
                        for record in sorted_row
                    ]

                    table_rows.append(cells)
                    table_records.extend(sorted_row)

            if not table_rows:
                continue

            table_text = "\n".join([
                " | ".join(headers),
                *[
                    " | ".join(row)
                    for row in table_rows
                ],
            ])

            elements.append(
                _make_element(
                    document,
                    "table",
                    table_text,
                    table_records,
                    headers=headers,
                    rows=table_rows,
                )
            )

            consumed.update(
                record["line_id"]
                for record in table_records
            )

    return elements, consumed


# ---------------------------------------------------------------------
# SOURCE FILE DETECTION
# ---------------------------------------------------------------------

def _is_filename_marker(record: dict) -> bool:
    """Identify standalone Python filename labels."""

    return bool(
        FILENAME_PATTERN.fullmatch(
            record["text"].strip()
        )
    )


def _is_file_path_comment(text: str) -> bool:
    """Identify source-file path comments."""

    return bool(
        FILE_PATH_PATTERN.fullmatch(text.strip())
    )


def _find_file_path(records: list[dict]) -> str | None:
    """Recover a source path from comments within a code listing."""

    for record in records:

        text = record["text"].strip()

        if _is_file_path_comment(text):
            return text.lstrip("# ").strip()

    return None


def _language_from_filename(filename: str) -> str:
    """Infer a basic programming language from the filename."""

    extension = filename.rsplit(".", 1)[-1].lower()

    languages = {
        "py": "python",
        "js": "javascript",
        "jsx": "javascript",
        "ts": "typescript",
        "tsx": "typescript",
        "java": "java",
        "cpp": "cpp",
        "c": "c",
        "go": "go",
        "rs": "rust",
        "sql": "sql",
    }

    return languages.get(extension, "unknown")



def _extract_trailing_comment(line: str) -> str | None:
    """
    Extract a Python comment without mistaking # inside a string for a comment.

    Returns:
        Comment text without the leading #, or None if no comment exists.
    """
    try:
        tokens = tokenize.generate_tokens(
            io.StringIO(line).readline
        )

        for token in tokens:
            if token.type == tokenize.COMMENT:
                return token.string[1:].strip()

    except (tokenize.TokenError, IndentationError):
        return None

    return None


def _is_python_parseable(source: str) -> bool:
    """
    Check whether a source fragment can be parsed as Python.

    This does not execute the code. It only checks syntax.
    """
    if not source.strip():
        return False

    try:
        ast.parse(textwrap.dedent(source))
        return True

    except (SyntaxError, ValueError, TypeError):
        return False


def _should_join_comment(previous: str, current: str) -> bool:
    """
    Determine whether the current line continues a comment
    that was visually wrapped during document extraction.

    Supports both standalone and inline comments.
    """
    previous_comment = _extract_trailing_comment(previous)

    if previous_comment is None:
        return False

    current_stripped = current.strip()

    # A new comment is normally a separate comment line.
    if current_stripped.startswith("#"):
        return False

    # The next fragment should not already be valid Python.
    # This helps prevent accidentally swallowing a real statement
    # into the preceding comment.
    if _is_python_parseable(current):
        return False

    comment_words = re.findall(
        r"[A-Za-z_]+",
        previous_comment.lower()
    )

    # A bare "#" indicates that the comment itself was wrapped
    # immediately after the comment marker.
    if not comment_words:
        return True

    last_word = comment_words[-1]

    continuation_words = (
        set(COMMENT_CONTINUATION_ENDINGS)
        | {
            "rough",
            "payload",
        }
    )

    return last_word in continuation_words


def _should_join_python(previous: str, current: str) -> bool:
    """
    Determine whether the current fragment completes an
    incomplete Python expression from the previous line.

    The previous fragment must be syntactically incomplete,
    and joining the two fragments must produce valid Python.
    """
    previous_stripped = previous.strip()
    current_stripped = current.strip()

    if not previous_stripped or not current_stripped:
        return False

    # A colon at the end commonly introduces a Python block:
    #
    # if condition:
    #     do_something()
    #
    # Do not collapse such a block header into the next line.
    if previous_stripped.endswith(":"):
        return False

    # A complete previous statement should remain independent.
    if _is_python_parseable(previous):
        return False

    # Only join when the combined expression becomes parseable.
    combined = (
        previous.rstrip()
        + " "
        + current.lstrip()
    )

    return _is_python_parseable(combined)


def _merge_wrapped_code_lines(records: list[dict]) -> str:
    """
    Reconstruct visually wrapped Python code lines.

    Merging decisions are based on:
    1. Python syntax incompleteness.
    2. Comment continuation evidence.
    3. Whether joining the fragments produces valid Python.

    Complete independent statements are preserved.
    """
    if not records:
        return ""

    result = []

    for record in records:
        current = record["text"].rstrip()

        if not current.strip():
            continue

        if not result:
            result.append(current)
            continue

        previous = result[-1].rstrip()

        should_join = (
            _should_join_comment(previous, current)
            or _should_join_python(previous, current)
        )

        if should_join:
            result[-1] = (
                previous
                + " "
                + current.lstrip()
            )
        else:
            result.append(current)

    return "\n".join(result)


def _has_code_near_marker(
    marker_index: int,
    records: list[dict],
    next_marker_index: int | None,
) -> bool:
    """
    Check whether a filename label is followed by source content.

    This avoids treating ordinary mentions of filenames in prose
    as source-file boundaries.
    """

    stop = (
        next_marker_index
        if next_marker_index is not None
        else min(len(records), marker_index + 25)
    )

    for record in records[marker_index + 1:stop]:

        if record["page_number"] > records[marker_index]["page_number"] + 1:
            break

        text = record["text"].strip()

        if not text:
            continue

        if (
            record["is_code"]
            or _is_file_path_comment(text)
            or text.startswith(("import ", "from ", "def ", "class "))
            or text.startswith("#")
        ):
            return True

    return False


def _detect_source_files(
    document: dict,
    records: list[dict],
    excluded_ids: set[str],
) -> tuple[list[dict], set[str]]:
    """
    Reconstruct source files across page boundaries.

    A standalone filename starts a source-file region.
    The next filename starts a new region.

    Within a source-file region, non-monospace lines are retained
    because PDF source listings sometimes use proportional fonts
    for comments, docstrings and print statements.
    """

    ordered = sorted(records, key=_record_sort_key)

    marker_candidates = [
        index
        for index, record in enumerate(ordered)
        if (
            record["line_id"] not in excluded_ids
            and _is_filename_marker(record)
        )
    ]

    valid_markers = []

    for position, marker_index in enumerate(marker_candidates):

        next_marker_index = (
            marker_candidates[position + 1]
            if position + 1 < len(marker_candidates)
            else None
        )

        if _has_code_near_marker(
            marker_index,
            ordered,
            next_marker_index,
        ):
            valid_markers.append(marker_index)

    elements = []
    consumed = set()

    for position, marker_index in enumerate(valid_markers):

        next_marker_index = (
            valid_markers[position + 1]
            if position + 1 < len(valid_markers)
            else len(ordered)
        )

        marker = ordered[marker_index]

        filename = marker["text"].strip()

        # Everything after the filename belongs to this file until
        # the next recognized filename marker.
        region = ordered[marker_index + 1:next_marker_index]

        file_records = [
            record
            for record in region
            if record["line_id"] not in excluded_ids
        ]

        if not file_records:
            continue

        file_path = _find_file_path(file_records)

        code_text = _merge_wrapped_code_lines(
            file_records
        )

        if not code_text.strip():
            continue

        provenance_records = [
            marker,
            *file_records,
        ]

        elements.append(
            _make_element(
                document,
                "code",
                code_text,
                provenance_records,
                language=_language_from_filename(filename),
                filename=filename,
                file_path=file_path,
                source_kind="file",
            )
        )

        consumed.update(
            record["line_id"]
            for record in provenance_records
        )

    return elements, consumed


# ---------------------------------------------------------------------
# FALLBACK CODE SNIPPET DETECTION
# ---------------------------------------------------------------------

def _detect_code_snippets(
    document: dict,
    records: list[dict],
    excluded_ids: set[str],
) -> tuple[list[dict], set[str]]:
    """
    Detect code snippets that do not have a standalone filename.

    This fallback preserves the earlier monospace-font detection
    for code examples elsewhere in the document.
    """

    code_records = sorted(
        [
            record
            for record in records
            if (
                record["is_code"]
                and record["line_id"] not in excluded_ids
            )
        ],
        key=_record_sort_key,
    )

    if not code_records:
        return [], set()

    groups = []
    current_group = []

    for record in code_records:

        if not current_group:
            current_group.append(record)
            continue

        previous = current_group[-1]

        same_page = (
            record["page_number"]
            == previous["page_number"]
        )

        previous_height = (
            previous["bbox"][3]
            - previous["bbox"][1]
        )

        vertical_gap = (
            record["bbox"][1]
            - previous["bbox"][3]
        )

        continuous = (
            same_page
            and vertical_gap <= previous_height * 2.5
        )

        if continuous:
            current_group.append(record)
        else:
            groups.append(current_group)
            current_group = [record]

    if current_group:
        groups.append(current_group)

    elements = []
    consumed = set()

    for group in groups:

        text = _merge_wrapped_code_lines(group)

        elements.append(
            _make_element(
                document,
                "code",
                text,
                group,
                language="unknown",
                filename=None,
                file_path=None,
                source_kind="snippet",
            )
        )

        consumed.update(
            record["line_id"]
            for record in group
        )

    return elements, consumed


# ---------------------------------------------------------------------
# CODE RECONSTRUCTION COORDINATOR
# ---------------------------------------------------------------------

def _detect_code(
    document: dict,
    records: list[dict],
    excluded_ids: set[str] | None = None,
) -> tuple[list[dict], set[str]]:
    """
    Detect named source files first, then standalone code snippets.
    """

    excluded_ids = excluded_ids or set()

    files, file_ids = _detect_source_files(
        document,
        records,
        excluded_ids,
    )

    snippets, snippet_ids = _detect_code_snippets(
        document,
        records,
        excluded_ids | file_ids,
    )

    return (
        files + snippets,
        file_ids | snippet_ids,
    )


# ---------------------------------------------------------------------
# HEADING RECONSTRUCTION
# ---------------------------------------------------------------------

def _detect_headings(
    document: dict,
    records: list[dict],
    consumed: set[str],
) -> tuple[list[dict], set[str]]:
    """Identify numbered, appendix and uppercase section headings."""

    elements = []
    heading_ids = set()

    for record in records:

        if record["line_id"] in consumed:
            continue

        text = record["text"].strip()

        if not _is_heading_text(text):
            continue

        elements.append(
            _make_element(
                document,
                "heading",
                text,
                [record],
            )
        )

        heading_ids.add(record["line_id"])

    return elements, heading_ids


# ---------------------------------------------------------------------
# REMAINING TEXT
# ---------------------------------------------------------------------

def _make_remaining_elements(
    document: dict,
    records: list[dict],
    consumed: set[str],
) -> list[dict]:
    """Preserve all remaining content as text elements."""

    grouped = OrderedDict()

    for record in records:

        if record["line_id"] in consumed:
            continue

        grouped.setdefault(
            record["block_id"],
            [],
        ).append(record)

    elements = []

    for block_records in grouped.values():

        block_records.sort(
            key=lambda record: record["line_index"]
        )

        text = "\n".join(
            record["text"]
            for record in block_records
        ).strip()

        if not text:
            continue

        elements.append(
            _make_element(
                document,
                "text",
                text,
                block_records,
            )
        )

    return elements


# ---------------------------------------------------------------------
# MAIN RECONSTRUCTION PIPELINE
# ---------------------------------------------------------------------

def reconstruct_document(
    document: dict,
) -> dict[str, Any]:
    """
    Reconstruct a document into structured elements.

    Processing order:
    1. Flatten extraction data into line records.
    2. Detect repeated printed page numbers.
    3. Reconstruct command groups.
    4. Reconstruct tables.
    5. Reconstruct named source files and code snippets.
    6. Detect headings.
    7. Preserve remaining text.

    The original input document is never modified.
    """

    records = _make_line_records(document)

    # Step 1: Remove only confidently identified footer numbers.
    footer_ids = _detect_page_numbers(records)

    records = [
        record
        for record in records
        if record["line_id"] not in footer_ids
    ]

    # Step 2: Reconstruct command groups.
    commands, command_ids = _detect_commands(
        document,
        records,
    )

    # Step 3: Reconstruct tables.
    tables, table_ids = _detect_tables(
        document,
        records,
    )

    # Step 4: Reconstruct source files and code snippets.
    code, code_ids = _detect_code(
        document,
        records,
        excluded_ids=command_ids | table_ids,
    )

    consumed = (
        command_ids
        | table_ids
        | code_ids
        | footer_ids
    )

    # Step 5: Identify headings.
    headings, heading_ids = _detect_headings(
        document,
        records,
        consumed,
    )

    consumed.update(heading_ids)

    # Step 6: Preserve everything not yet classified.
    remaining = _make_remaining_elements(
        document,
        records,
        consumed,
    )

    elements = (
        commands
        + tables
        + code
        + headings
        + remaining
    )

    # Restore original document reading order.
    record_lookup = {
        record["line_id"]: record
        for record in records
    }

    def element_sort_key(element: dict) -> tuple:

        source_records = [
            record_lookup[line_id]
            for line_id in element["source_line_ids"]
            if line_id in record_lookup
        ]

        if not source_records:
            return (float("inf"), float("inf"), float("inf"))

        first = min(
            source_records,
            key=_record_sort_key,
        )

        return _record_sort_key(first)

    elements.sort(key=element_sort_key)

    return {
        "document_id": document["document_id"],
        "document_name": document["document_name"],
        "element_count": len(elements),
        "elements": elements,
    }
