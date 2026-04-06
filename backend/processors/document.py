"""
Handles text extraction from:
  - Searchable PDFs   → PyMuPDF (fast, preserves page numbers)
  - Scanned PDFs      → PyMuPDF renders page as image → Tesseract OCR
  - Word documents    → python-docx
"""
import io
import fitz          # PyMuPDF
import pytesseract
from PIL import Image
from docx import Document as DocxDocument


def extract_text(file_bytes: bytes, filename: str) -> tuple[str, dict]:
    """
    Returns:
        raw_text  — full document as a single string
        page_map  — {page_number: (char_start, char_end)} for citation lookup
    """
    fn = filename.lower()
    if fn.endswith(".pdf"):
        return _from_pdf(file_bytes)
    elif fn.endswith(".docx"):
        return _from_docx(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {filename}")


def _from_pdf(file_bytes: bytes) -> tuple[str, dict]:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    full_text = ""
    page_map: dict[int, tuple[int, int]] = {}
    offset = 0

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")

        # If page has no selectable text it's a scan — use OCR
        if not text.strip():
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img)

        text = text + "\n"
        page_map[page_num] = (offset, offset + len(text))
        full_text += text
        offset += len(text)

    doc.close()
    return full_text, page_map


def _from_docx(file_bytes: bytes) -> tuple[str, dict]:
    doc = DocxDocument(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs)
    # DOCX has no concept of pages at extraction time
    return text, {}


def get_page_for_char(char_offset: int, page_map: dict) -> int:
    """Given a character offset in raw_text, return the page number."""
    for page_num, (start, end) in page_map.items():
        if start <= char_offset < end:
            return page_num
    return 1
