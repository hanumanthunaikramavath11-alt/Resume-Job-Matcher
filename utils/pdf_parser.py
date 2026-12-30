import io
import logging
from pathlib import Path

from utils.config import ProjectError
from utils.ocr import LocalOCR

log = logging.getLogger(__name__)


def _usable_chars(text):
    return sum(c.isalnum() for c in text)


def _requires_ocr(page, text, min_chars):
    if _usable_chars(text) >= min_chars:
        return False
    # Do not OCR a truly empty page or a short, legitimate text-only page.
    # Image pages, outlined text and pages with unreadable characters can
    # contain valuable information even if the document has other text pages.
    objects = page.objects
    if not any(objects.values()):
        return False
    return not text.strip() or any(
        kind != "char" and items for kind, items in objects.items()
    )


def extract_pdf(
    source,
    *,
    min_chars=40,
    max_mb=10,
    max_pages=30,
    ocr_enabled=True,
    ocr_language="eng",
    ocr_dpi=250,
    ocr_timeout_seconds=90,
    ocr_max_pages=10,
):
    """Extract native text first; OCR deficient nonblank pages locally if needed."""
    if source is None:
        raise ProjectError("Upload a PDF resume first.")
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ProjectError("Resume file does not exist.")
        if path.stat().st_size > max_mb * 1024**2:
            raise ProjectError(f"PDF exceeds {max_mb} MB.")
        payload = path.read_bytes()
    elif isinstance(source, bytes):
        payload = source
    else:
        raise ProjectError("Expected a PDF file.")
    if not payload or len(payload) > max_mb * 1024**2 or b"%PDF-" not in payload[:1024]:
        raise ProjectError("Invalid, empty or oversized PDF file.")

    primary_pages = []
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(payload))
        if reader.is_encrypted:
            raise ProjectError("Password-protected PDFs are not supported.")
        if len(reader.pages) > max_pages:
            raise ProjectError(f"PDF exceeds {max_pages} pages.")
        for page in reader.pages:
            try:
                primary_pages.append(page.extract_text() or "")
            except Exception as exc:
                log.warning(
                    "Primary PDF page extraction failed (%s)", type(exc).__name__
                )
                primary_pages.append("")
        if primary_pages and all(_usable_chars(p) >= min_chars for p in primary_pages):
            return "\n".join(primary_pages)
    except ProjectError:
        raise
    except Exception as exc:
        log.warning("Primary PDF extraction failed (%s)", type(exc).__name__)
        primary_pages = []

    ocr = LocalOCR(
        language=ocr_language,
        dpi=ocr_dpi,
        timeout_seconds=ocr_timeout_seconds,
        max_pages=ocr_max_pages,
    )
    pages = []
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(payload)) as doc:
            if len(doc.pages) > max_pages:
                raise ProjectError(f"PDF exceeds {max_pages} pages.")
            if primary_pages and len(doc.pages) != len(primary_pages):
                raise ProjectError(
                    "PDF parsers disagree about page count. Re-export the PDF."
                )
            for index, page in enumerate(doc.pages):
                best = primary_pages[index] if primary_pages else ""
                if _usable_chars(best) < min_chars:
                    try:
                        alternate = page.extract_text() or ""
                    except Exception as exc:
                        log.warning(
                            "Fallback PDF page extraction failed (%s)",
                            type(exc).__name__,
                        )
                        alternate = ""
                    if _usable_chars(alternate) > _usable_chars(best):
                        best = alternate
                    if _requires_ocr(page, best, min_chars):
                        if not ocr_enabled:
                            raise ProjectError(
                                "PDF has insufficient extractable text on a page and OCR "
                                "is disabled. Enable RJM_OCR_ENABLED or use a text-based PDF."
                            )
                        recognized = ocr.page_text(page)
                        if _usable_chars(recognized) > _usable_chars(best):
                            best = recognized
                pages.append(best)
    except ProjectError:
        raise
    except Exception as exc:
        log.warning("Fallback PDF extraction failed (%s)", type(exc).__name__)
        raise ProjectError(
            "Could not parse all PDF pages; the file may be corrupted or encrypted."
        ) from exc

    if ocr.pages_processed:
        log.info("Local OCR processed %d PDF page(s)", ocr.pages_processed)
    best = "\n".join(pages)
    if _usable_chars(best) < min_chars:
        raise ProjectError(
            "PDF has insufficient readable text (blank or poor-quality scan). "
            "Use a clearer scan or a text-based PDF."
        )
    return best
