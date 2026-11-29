"""
local OCR engine

Responsibilities
- extract text from document images
- preserve ocr output as seperate text files
- return structured ocr results
- keep a refrence to the original image

"""

import subprocess
from pathlib import Path

def extract_image_text(image_path:Path) -> dict:
    """Extract text from an image using tesseract"""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"image not found {image_path}")

    result = subprocess.run(["tesseract", str(image_path), "stdout", "--psm", "11"], capture_output=True, text=True, check=True,)

    extracted_text = result.stdout.strip()

    return {
        "image_path": str(image_path),
        "extracted_text": extracted_text,
        "character_count": len(extracted_text),
        "word_count": len(extracted_text.split()),
        "ocr_engine": "tesseract",
    }


def save_ocr_result(result:dict, output_path:Path) -> None:
    """Save OCR text to a file"""
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(result["extracted_text"], encoding="utf-8",)