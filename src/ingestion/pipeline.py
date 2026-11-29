
"""
Ingestion pipeline.

Responsibilities:
- Discover supported documents.
- Coordinate document extraction.
- Integrate reviewed visual annotations.
- Persist structured document data.
- Generate ingestion reports.
"""

import json
import traceback
from pathlib import Path

from .config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SUPPORTED_EXTENSIONS,
)

from .extractor import extract_document

from .visual.visual_extractor import (
    attach_visual_annotations,
)


def save_json(data: dict, output_path: Path) -> None:
    """Save extracted document data as JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


def process_document(file_path: Path) -> dict:
    """Extract and persist one document."""

    print(f"\nProcessing: {file_path.name}")

    # Stage 1: Extract ordinary document content.
    extracted = extract_document(file_path)

    # Stage 2: Integrate reviewed visual content.
    extracted = attach_visual_annotations(extracted)

    # Stage 3: Persist the complete document.
    output_path = (
        PROCESSED_DATA_DIR
        / f"{extracted['document_id'][:16]}.json"
    )

    save_json(extracted, output_path)

    # Calculate document statistics.
    total_characters = sum(
        page["character_count"]
        for page in extracted["pages"]
    )

    total_words = sum(
        len(page["text"].split())
        for page in extracted["pages"]
    )

    total_blocks = sum(
        len(page["content_blocks"])
        for page in extracted["pages"]
    )

    code_blocks = sum(
        block["content_type"] == "code"
        for page in extracted["pages"]
        for block in page["content_blocks"]
    )

    pages_needing_review = [
        page["page_number"]
        for page in extracted["pages"]
        if page["needs_ocr_review"]
    ]

    visual_summary = extracted.get(
        "visual_summary",
        {},
    )

    report = {
        "document_name": extracted["document_name"],
        "document_id": extracted["document_id"],
        "document_type": extracted["document_type"],
        "page_count": extracted["page_count"],
        "total_characters": total_characters,
        "total_words": total_words,
        "total_content_blocks": total_blocks,
        "probable_code_blocks": code_blocks,
        "total_images": len(extracted["images"]),
        "pages_needing_ocr_review": pages_needing_review,

        "visual_annotations": visual_summary.get(
            "annotations_found",
            0,
        ),

        "ocr_files_loaded": visual_summary.get(
            "ocr_files_loaded",
            0,
        ),

        "pages_with_visual_annotations": visual_summary.get(
            "pages_with_visual_annotations",
            [],
        ),

        "pages_with_ocr_results": visual_summary.get(
            "pages_with_ocr_results",
            [],
        ),

        "processed_file": str(output_path),
        "status": "success",
    }

    report_path = (
        REPORTS_DIR
        / f"{extracted['document_id'][:16]}_report.json"
    )

    save_json(report, report_path)

    # Display processing results.
    print(f"Document ID: {extracted['document_id'][:16]}")
    print(f"Characters: {total_characters:,}")
    print(f"Words: {total_words:,}")
    print(f"Content blocks: {total_blocks}")
    print(f"Probable code blocks: {code_blocks}")
    print(f"Images: {len(extracted['images'])}")

    print(
        f"Pages requiring OCR review: "
        f"{len(pages_needing_review)}"
    )

    print(
        f"Visual annotations: "
        f"{report['visual_annotations']}"
    )

    print(
        f"OCR files loaded: "
        f"{report['ocr_files_loaded']}"
    )

    print(f"Saved: {output_path}")

    return report


def run_ingestion():
    """Discover and process all supported documents."""

    documents = [
        path
        for path in RAW_DATA_DIR.iterdir()
        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    ]

    if not documents:
        print("No supported documents found.")
        return []

    reports = []

    for document_path in sorted(documents):

        try:

            report = process_document(document_path)
            reports.append(report)

        except Exception as error:

            print(
                f"Failed to process {document_path.name}"
            )

            print(f"Error type: {type(error).__name__}")
            print(f"Error message: {error}")

            traceback.print_exc()

            reports.append({
                "document_name": document_path.name,
                "status": "failed",
                "error": str(error),
                "error_type": type(error).__name__,
            })

    # Save ingestion summary.
    summary_path = REPORTS_DIR / "ingestion_summary.json"

    summary = {
        "total_documents": len(documents),

        "successful": sum(
            item["status"] == "success"
            for item in reports
        ),

        "failed": sum(
            item["status"] == "failed"
            for item in reports
        ),

        "documents": reports,
    }

    save_json(summary, summary_path)

    print(
        "\n"
        + "=" * 25
        + " INGESTION SUMMARY "
        + "=" * 25
    )

    print(f"Documents discovered: {len(documents)}")

    print(
        f"Successful: "
        f"{summary['successful']}"
    )

    print(
        f"Failed: "
        f"{summary['failed']}"
    )

    print(f"Summary saved: {summary_path}")

    return reports
