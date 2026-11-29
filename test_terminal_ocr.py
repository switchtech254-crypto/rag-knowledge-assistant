
import subprocess
from pathlib import Path


IMAGE_DIR = Path("data/processed/ocr_review")
OUTPUT_DIR = Path("data/processed/ocr_text")

PAGES = [58, 59]
PAGE_MODES = [6, 11]


def run_ocr(image_path: Path, page_mode: int) -> str:
    result = subprocess.run(
        [
            "tesseract",
            str(image_path),
            "stdout",
            "--psm",
            str(page_mode),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    return result.stdout.strip()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for page_number in PAGES:
        image_path = IMAGE_DIR / f"page_{page_number}.png"

        if not image_path.exists():
            print(f"\nImage not found: {image_path}")
            continue

        for page_mode in PAGE_MODES:
            print("\n" + "=" * 60)
            print(f"OCR PAGE {page_number} - PSM {page_mode}")
            print("=" * 60)

            extracted_text = run_ocr(
                image_path,
                page_mode,
            )

            output_path = (
                OUTPUT_DIR
                / f"page_{page_number}_psm_{page_mode}.txt"
            )

            output_path.write_text(
                extracted_text,
                encoding="utf-8",
            )

            print(extracted_text)
            print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
