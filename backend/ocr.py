"""
ocr.py
Step 1: Load the image-based scanned PDF and extract text from each page using Tesseract OCR.

Key principles:
- Never reads student_handbook_original.pdf.
- Processes every page independently at ~300 DPI.
- Inspects existing text-layer char count and embedded image count per page.
- Applies simple, explainable preprocessing (grayscale + slight contrast boost).
- Saves extracted text and per-page metadata to storage/extracted_text.json.
"""

import io
import json
from pathlib import Path
import pymupdf as fitz  # PyMuPDF
import pytesseract
from PIL import Image, ImageEnhance, ImageOps

from backend.config import EXTRACTED_TEXT_PATH, OCR_DPI, OCR_LANG, SCANNED_PDF_PATH


def preprocess_page_image(image: Image.Image) -> Image.Image:
    """
    Apply simple preprocessing to improve OCR accuracy:
    1. Convert RGB scan to grayscale.
    2. Increase contrast slightly so text stands out sharply.
    """
    gray = ImageOps.grayscale(image)
    enhanced = ImageEnhance.Contrast(gray).enhance(1.3)
    return enhanced


def extract_text_from_scanned_pdf(
    pdf_path: Path = SCANNED_PDF_PATH,
    output_path: Path = EXTRACTED_TEXT_PATH,
    dpi: int = OCR_DPI,
    lang: str = OCR_LANG,
    force: bool = False,
) -> dict:
    """
    Open the scanned PDF, verify each page, render at 300 DPI, and run Tesseract OCR.
    Returns a dictionary with file metadata and per-page extracted records.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Scanned PDF not found at {pdf_path}. Run scripts/generate_handbook.py first."
        )

    # Reuse existing OCR output when not doing a fresh rebuild
    if output_path.exists() and not force:
        with open(output_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("pages"):
            return cached

    doc = fitz.open(str(pdf_path))
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    pages_data = []
    total_ocr_chars = 0

    for page_index in range(len(doc)):
        page_number = page_index + 1
        page = doc[page_index]

        # Inspect existing PDF text layer and embedded raster images
        text_layer_chars = len(page.get_text("text").strip())
        image_count = len(page.get_images(full=True))

        # Render the PDF page into an image at 300 DPI
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        pil_image = Image.open(io.BytesIO(pix.tobytes("png")))
        processed_image = preprocess_page_image(pil_image)

        # Run Tesseract OCR on the preprocessed page image
        ocr_text = pytesseract.image_to_string(processed_image, lang=lang)
        ocr_chars = len(ocr_text)
        total_ocr_chars += ocr_chars

        pages_data.append(
            {
                "page": page_number,
                "source": pdf_path.name,
                "text_layer_chars": text_layer_chars,
                "images": image_count,
                "ocr_chars": ocr_chars,
                "method": "Tesseract OCR",
                "text": ocr_text,
            }
        )

    doc.close()

    result = {
        "file": pdf_path.name,
        "dpi": dpi,
        "pages_loaded": len(pages_data),
        "total_characters": total_ocr_chars,
        "pages": pages_data,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def print_step1_summary(ocr_result: dict) -> None:
    """Print the required Step 1 OCR summary table."""
    print("========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    print(f"File: {ocr_result['file']}")
    print(f"Pages loaded: {ocr_result['pages_loaded']}")
    print("Page | Text layer chars | Images | OCR chars | Method")
    for p in ocr_result["pages"]:
        print(
            f"{p['page']:>4} | {p['text_layer_chars']:>16} | {p['images']:>6} | "
            f"{p['ocr_chars']:>9} | {p['method']}"
        )
    print(f"Total characters: {ocr_result['total_characters']}")
    print()
