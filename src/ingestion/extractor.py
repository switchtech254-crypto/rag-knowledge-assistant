
"""
PDF and TXT document extraction engine.

Responsibilities:
- Extract PDF text page by page.
- Preserve text blocks, lines, and font-span metadata.
- Conservatively identify probable code and mixed-content blocks.
- Extract embedded images.
- Preserve document metadata.
- Calculate SHA-256 document identifiers.
- Flag pages that may require OCR.
"""

import hashlib
from collections import Counter
from pathlib import Path
import re

import pymupdf

from .config import (
    BASE_DIR,
    IMAGE_OUTPUT_DIR,
    PDF_TEXT_SORT,
)


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def normalize_text(text: str) -> str:
    """
    Normalize general extracted text.

    This function is suitable for plain text documents.
    It strips surrounding whitespace, so it should not be
    used to normalize code blocks where indentation matters.
    """

    text = text.replace("\x00", "")

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_block_text(text: str) -> str:
    """
    Normalize PDF block text without removing leading
    indentation from the first line.

    This is important for preserving source-code structure.
    """

    text = text.replace("\x00", "")

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove trailing whitespace only.
    # Do not remove leading indentation.
    return text.rstrip()


def extract_span_metadata(span: dict) -> dict:
    """Extract useful formatting metadata from a PDF span."""

    return {
        "text": span.get("text", ""),
        "font": span.get("font"),
        "size": span.get("size"),
        "flags": span.get("flags"),
        "color": span.get("color"),
        "bbox": span.get("bbox"),
    }


def extract_line_data(line: dict) -> dict:
    """
    Extract a PDF line while preserving its individual spans.

    A line may contain multiple fonts or formatting styles.
    """

    spans = [
        extract_span_metadata(span)
        for span in line.get("spans", [])
    ]

    line_text = "".join(
        span["text"]
        for span in spans
    )

    return {
        "text": line_text,
        "bbox": line.get("bbox"),
        "spans": spans,
    }


def get_font_metadata(lines: list) -> dict:
    """
    Summarize the fonts used in a block.

    Font frequency is calculated using the number of
    non-whitespace characters, rather than span count.
    """

    font_character_counts = Counter()
    font_sizes = set()
    span_count = 0

    for line in lines:
        for span in line.get("spans", []):

            span_text = span.get("text", "")
            font_name = span.get("font")

            if not span_text.strip() or not font_name:
                continue

            character_count = len(span_text.strip())

            font_character_counts[font_name] += character_count
            span_count += 1

            font_size = span.get("size")

            if font_size is not None:
                font_sizes.add(font_size)

    total_characters = sum(font_character_counts.values())

    dominant_font = None
    font_distribution = {}

    if total_characters:
        dominant_font = font_character_counts.most_common(1)[0][0]

        font_distribution = {
            font: round(count / total_characters, 4)
            for font, count in font_character_counts.items()
        }

    return {
        "dominant_font": dominant_font,
        "font_distribution": font_distribution,
        "font_sizes": sorted(font_sizes),
        "span_count": span_count,
    }


def is_source_code_font(font_name: str) -> bool:
    """
    Identify fonts commonly used for source-code presentation.

    Intentionally excludes generic 'mono' detection because
    the document uses RobotoMono for ordinary database lists.
    """

    normalized_font = re.sub(
        r"[^a-z0-9]",
        "",
        font_name.lower(),
    )

    code_font_indicators = (
        "courier",
        "consolas",
        "liberationmono",
        "dejavusansmono",
        "sourcecodepro",
        "jetbrainsmono",
        "firacode",
        "menlo",
        "monaco",
    )

    return any(
        indicator in normalized_font
        for indicator in code_font_indicators
    )


def classify_text_block(block: dict) -> str:
    """
    Conservatively classify a PDF text block.

    Returns:
    - code: most meaningful text uses a recognized code font.
    - mixed: both code and ordinary text fonts are present.
    - text: no strong source-code font evidence exists.

    This is a preliminary formatting classification.
    Semantic classification happens during preprocessing.
    """

    total_characters = 0
    code_characters = 0

    for line in block.get("lines", []):

        for span in line.get("spans", []):

            span_text = span.get("text", "")
            font_name = span.get("font", "")

            meaningful_text = span_text.strip()

            if not meaningful_text:
                continue

            character_count = len(meaningful_text)

            total_characters += character_count

            if is_source_code_font(font_name):
                code_characters += character_count

    if total_characters == 0:
        return "text"

    code_ratio = code_characters / total_characters

    if code_ratio >= 0.75:
        return "code"

    if code_ratio > 0:
        return "mixed"

    return "text"


def extract_pdf_images(
    document,
    page,
    page_number: int,
    document_id: str,
) -> list:
    """Extract embedded raster images from a PDF page."""

    extracted_images = []

    for image_index, image_info in enumerate(
        page.get_images(full=True)
    ):

        xref = image_info[0]

        try:
            image_data = document.extract_image(xref)

            extension = image_data["ext"]

            image_filename = (
                f"{document_id}_page_{page_number}"
                f"_image_{image_index}.{extension}"
            )

            image_path = IMAGE_OUTPUT_DIR / image_filename

            image_path.write_bytes(image_data["image"])

            extracted_images.append({
                "image_id": (
                    f"{document_id}_p{page_number}"
                    f"_img{image_index}"
                ),
                "filename": image_filename,
                "path": str(
                    image_path.relative_to(BASE_DIR)
                ),
                "page_number": page_number,
                "xref": xref,
                "width": image_data["width"],
                "height": image_data["height"],
                "extension": extension,
                "size_bytes": len(image_data["image"]),
            })

        except Exception as error:

            extracted_images.append({
                "page_number": page_number,
                "xref": xref,
                "error": str(error),
            })

    return extracted_images


def extract_pdf(file_path: Path) -> dict:
    """Extract structured information from a PDF."""

    document = pymupdf.open(file_path)

    document_id = calculate_sha256(file_path)

    pages = []
    all_images = []

    try:

        metadata = document.metadata or {}

        for page_index, page in enumerate(document):

            page_number = page_index + 1

            page_data = page.get_text(
                "dict",
                sort=PDF_TEXT_SORT,
            )

            content_blocks = []

            for block_index, block in enumerate(
                page_data.get("blocks", [])
            ):

                # Extract text blocks only.
                if block.get("type") != 0:
                    continue

                extracted_lines = []

                for line in block.get("lines", []):

                    line_data = extract_line_data(line)

                    if line_data["text"].strip():
                        extracted_lines.append(line_data)

                block_text = normalize_block_text(
                    "\n".join(
                        line["text"]
                        for line in extracted_lines
                    )
                )

                if not block_text.strip():
                    continue

                font_metadata = get_font_metadata(
                    extracted_lines
                )

                content_type = classify_text_block(block)

                content_blocks.append({
                    "block_id": (
                        f"{document_id[:12]}_"
                        f"p{page_number}_b{block_index}"
                    ),
                    "content_type": content_type,
                    "text": block_text,
                    "bbox": block.get("bbox"),
                    "block_index": block_index,
                    "font_metadata": font_metadata,
                    "lines": extracted_lines,
                })

            # Extract embedded images.
            page_images = extract_pdf_images(
                document=document,
                page=page,
                page_number=page_number,
                document_id=document_id[:12],
            )

            all_images.extend(page_images)

            # Combine the extracted text blocks.
            extracted_text = "\n\n".join(
                block["text"]
                for block in content_blocks
            )

            # Store the extracted page information.
            pages.append({
                "page_number": page_number,
                "text": extracted_text,
                "content_blocks": content_blocks,
                "images": page_images,
                "character_count": len(extracted_text),
                "needs_ocr_review": (
                    len(extracted_text.strip()) < 30
                ),
            })

        return {
            "document_id": document_id,
            "document_name": file_path.name,
            "document_type": "pdf",
            "source_path": str(file_path),

            "metadata": {
                "title": metadata.get("title"),
                "author": metadata.get("author"),
                "subject": metadata.get("subject"),
                "creator": metadata.get("creator"),
                "producer": metadata.get("producer"),
                "creation_date": metadata.get("creationDate"),
                "modification_date": metadata.get("modDate"),
            },

            "page_count": len(document),
            "pages": pages,
            "images": all_images,
        }

    finally:
        document.close()


def extract_txt(file_path: Path) -> dict:
    """Extract a plain-text document."""

    raw_text = file_path.read_text(
        encoding="utf-8-sig"
    )

    text = normalize_text(raw_text)

    document_id = calculate_sha256(file_path)

    return {
        "document_id": document_id,
        "document_name": file_path.name,
        "document_type": "txt",
        "source_path": str(file_path),

        "metadata": {
            "title": file_path.stem,
            "author": None,
        },

        "page_count": None,

        "pages": [{
            "page_number": None,
            "text": text,

            "content_blocks": [{
                "block_id": f"{document_id[:12]}_b0",
                "content_type": "text",
                "text": text,
                "bbox": None,
                "block_index": 0,
                "font_metadata": None,
                "lines": [],
            }],

            "images": [],
            "character_count": len(text),
            "needs_ocr_review": False,
        }],

        "images": [],
    }


def extract_document(file_path: Path) -> dict:
    """Dispatch extraction according to file extension."""

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file_path)

    if extension == ".txt":
        return extract_txt(file_path)

    raise ValueError(
        f"Unsupported document format: {extension}"
    )
