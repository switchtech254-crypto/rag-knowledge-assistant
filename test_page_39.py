
from pathlib import Path
import json

from src.ingestion.visual.diagram import create_diagram_representation


DOCUMENT_ID = "926cba233940783d"
PAGE_NUMBER = 39

OUTPUT_PATH = Path(
    "data/processed/page_39_visual_representation.json"
)


def main():
    elements = [
        {
            "name": "Flow Statistics & Behavioral Analysis",
            "element_type": "interface_heading",
            "description": (
                "Main heading visible in the application screenshot."
            ),
            "verification": "ocr_detected",
        },
        {
            "name": "Flow Statistics",
            "element_type": "interface_section",
            "description": (
                "A section associated with network flow statistics."
            ),
            "verification": "partially_ocr_detected",
        },
        {
            "name": "Behavioral Analysis",
            "element_type": "interface_section",
            "description": (
                "A section associated with behavioural analysis."
            ),
            "verification": "heading_detected",
        },
    ]

    representation = {
        "document_id": DOCUMENT_ID,
        "page_number": PAGE_NUMBER,
        "title": "Flow Statistics & Behavioral Analysis",
        "visual_type": "application_screenshot",
        "interface_components": elements,
        "statistics": [],
        "charts": [],
        "tables": [],
        "observations": [],
        "application_state": [],
        "raw_ocr_files": [
            "data/processed/ocr_text/page_39_psm_6.txt",
            "data/processed/ocr_text/page_39_psm_11.txt",
        ],
        "interpretation_status": "partially_reviewed",
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(representation, indent=4),
        encoding="utf-8",
    )

    print(json.dumps(representation, indent=4))
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
