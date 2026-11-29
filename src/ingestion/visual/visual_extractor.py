
"""
Visual annotation integration engine.

Responsibilities:
- Discover structured visual representations.
- Match annotations to their source documents.
- Attach annotations to the correct document pages.
- Load referenced OCR text files.
- Preserve verification and interpretation metadata.
"""

import json
from pathlib import Path

from ..config import BASE_DIR, PROCESSED_DATA_DIR


def load_json_file(file_path: Path):
    """Load a JSON file safely."""

    try:
        with file_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError) as error:
        print(
            f"Could not load visual annotation "
            f"{file_path.name}: {error}"
        )

        return None


def is_visual_annotation(data) -> bool:
    """Determine whether a JSON object represents visual content."""

    if not isinstance(data, dict):
        return False

    has_identity = (
        "document_id" in data
        and "page_number" in data
    )

    has_visual_type = (
        "diagram_type" in data
        or "visual_type" in data
    )

    return has_identity and has_visual_type


def discover_visual_annotations() -> list:
    """Discover visual annotations in the processed directory."""

    annotations = []

    for file_path in PROCESSED_DATA_DIR.glob("*.json"):

        data = load_json_file(file_path)

        if isinstance(data, dict):

            if is_visual_annotation(data):
                annotations.append({
                    "source_file": file_path.name,
                    "data": data,
                })

        elif isinstance(data, list):

            for item in data:

                if is_visual_annotation(item):
                    annotations.append({
                        "source_file": file_path.name,
                        "data": item,
                    })

    return annotations


def document_id_matches(
    source_document_id: str,
    annotation_document_id: str,
) -> bool:
    """
    Match full SHA-256 IDs against shorter annotation IDs.

    Existing reviewed annotations use the first 16 characters
    of the original document ID.
    """

    if not source_document_id or not annotation_document_id:
        return False

    return (
        source_document_id.startswith(annotation_document_id)
        or annotation_document_id.startswith(source_document_id)
    )


def load_referenced_ocr(
    annotation: dict,
) -> list:
    """Load OCR files explicitly referenced by an annotation."""

    ocr_results = []

    for relative_path in annotation.get("raw_ocr_files", []):

        ocr_path = BASE_DIR / relative_path

        if not ocr_path.exists():

            ocr_results.append({
                "path": relative_path,
                "status": "missing",
                "extracted_text": None,
            })

            continue

        extracted_text = ocr_path.read_text(
            encoding="utf-8"
        )

        ocr_results.append({
            "path": relative_path,
            "status": "loaded",
            "extracted_text": extracted_text,
            "character_count": len(extracted_text),
            "word_count": len(extracted_text.split()),
            "ocr_engine": "tesseract",
        })

    return ocr_results


def attach_visual_annotations(document: dict) -> dict:
    """
    Attach matching visual annotations to document pages.

    The original extracted text and image data are preserved.
    """

    document_id = document["document_id"]

    # Initialize visual fields for every page.
    for page in document["pages"]:
        page["visual_annotations"] = []
        page["ocr_results"] = []

    annotations = discover_visual_annotations()

    matched_annotations = 0
    loaded_ocr_files = 0

    for item in annotations:

        annotation = item["data"]

        annotation_document_id = annotation.get(
            "document_id"
        )

        if not document_id_matches(
            document_id,
            annotation_document_id,
        ):
            continue

        annotation_page_number = annotation.get(
            "page_number"
        )

        matching_pages = [
            page
            for page in document["pages"]
            if page["page_number"] == annotation_page_number
        ]

        if not matching_pages:
            print(
                f"Warning: annotation page "
                f"{annotation_page_number} was not found "
                f"in {document['document_name']}"
            )

            continue

        page = matching_pages[0]

        # Keep the original annotation structure.
        visual_annotation = {
            **annotation,
            "source_annotation_file": item["source_file"],
        }

        page["visual_annotations"].append(
            visual_annotation
        )

        matched_annotations += 1

        # Load OCR files referenced by this annotation.
        ocr_results = load_referenced_ocr(annotation)

        page["ocr_results"].extend(ocr_results)

        loaded_ocr_files += sum(
            result["status"] == "loaded"
            for result in ocr_results
        )

    # Document-level visual summary.
    document["visual_summary"] = {
        "annotations_found": matched_annotations,
        "ocr_files_loaded": loaded_ocr_files,
        "pages_with_visual_annotations": [
            page["page_number"]
            for page in document["pages"]
            if page["visual_annotations"]
        ],
        "pages_with_ocr_results": [
            page["page_number"]
            for page in document["pages"]
            if page["ocr_results"]
        ],
    }

    return document
