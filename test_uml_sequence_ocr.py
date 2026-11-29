from pathlib import Path

from src.ingestion.visual.ocr import (extract_image_text, save_ocr_result)

#pages 36 and 37 were previously rendered into this directory for visual review

REVIEW_DIR = Path("data/processed/ocr_review")
OUTPUT_DIR = Path("data/processed/ocr_text")

PAGES = [36,37]


def main():
    for page_number in PAGES:
        image_path = REVIEW_DIR / f"page_{page_number}.png"

        print(f"\n{'=' * 60}")
        print(f"PROCESSING PAGE {page_number}")
        print(f"\n{'=' * 60}")

        if not image_path.exists():
            print("Image not found: {image_path}")

            continue

        result = extract_image_text(image_path)

        output_path = OUTPUT_DIR / f"page_{page_number}.txt"
        save_ocr_result(result,output_path)

        print(f"Characters: {result['character_count']}")
        print(f"Words: {result['word_count']}")
        print(f"Saved to: {output_path}")

        print("\nEXTRACTED TEXT:")
        print(result['extracted_text'])



if __name__ == "__main__":
    main()

