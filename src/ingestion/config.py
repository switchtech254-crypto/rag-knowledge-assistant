from pathlib import Path

#project root
BASE_DIR = Path(__file__).resolve().parents[2]

#Directories
RAW_DATA_DIR = BASE_DIR / "data" / "documents"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
IMAGE_OUTPUT_DIR = PROCESSED_DATA_DIR / "images"
OCR_REVIEW_DIR = PROCESSED_DATA_DIR / "ocr_review"
OCR_TEXT_DIR = PROCESSED_DATA_DIR / "ocr_text"
REPORTS_DIR = BASE_DIR / "reports" 


#Extraction settings
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

#PDF extraction
PDF_TEXT_SORT = True

# OCR settings
ENABLE_OCR = False
OCR_PAGE_SEGMENTATION_MODE = 11

#visual annotation settings
ENABLE_VISUAL_ANNOTATIONS = True


#Create required directories
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, IMAGE_OUTPUT_DIR,OCR_REVIEW_DIR, OCR_TEXT_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

