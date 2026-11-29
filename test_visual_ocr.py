
from pathlib import Path

from src.ingestion.visual.ocr import (
    extract_image_text,
    save_ocr_result,
)


pages = [33, 34]

for page_number in pages:

    image_path = (
        Path("data/processed/ocr_review")
        / f"page_{page_number}.png"
    )

    result = extract_image_text(image_path)

    output_path = (
        Path("data/processed/ocr_text")
        / f"page_{page_number}.txt"
    )

    save_ocr_result(result, output_path)

    print(f"\nPAGE {page_number}")
    print(f"Characters: {result['character_count']}")
    print(f"Words: {result['word_count']}")
    print(f"Saved: {output_path}")
    print("-" * 50)
    print(result["extracted_text"])
