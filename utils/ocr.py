"""Bounded, local Tesseract OCR for PDF pages without a usable text layer."""

import io
import math
import os
import shutil
import subprocess
import time

from utils.config import ProjectError


class LocalOCR:
    """Render one page at a time, send PNG bytes to Tesseract via stdin."""

    MAX_PIXELS = 12_000_000
    MAX_PAGE_SECONDS = 30

    def __init__(self, *, language="eng", dpi=250, timeout_seconds=90, max_pages=10):
        self.language = language
        self.dpi = dpi
        self.timeout_seconds = timeout_seconds
        self.max_pages = max_pages
        self.pages_processed = 0
        self.deadline = None
        self.executable = None

    def _remaining(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise ProjectError("Resume OCR timed out. Try a smaller or clearer PDF.")
        return min(remaining, self.MAX_PAGE_SECONDS)

    def page_text(self, page):
        if self.executable is None:
            self.executable = shutil.which("tesseract")
            if not self.executable:
                raise ProjectError(
                    "PDF has insufficient extractable text and requires OCR. "
                    "Install Tesseract (Ubuntu/WSL: sudo apt install "
                    "tesseract-ocr tesseract-ocr-eng), then try again."
                )
            self.deadline = time.monotonic() + self.timeout_seconds

        if self.pages_processed >= self.max_pages:
            raise ProjectError(
                f"Resume exceeds the {self.max_pages}-page OCR limit. "
                "Upload a shorter resume or a text-based PDF."
            )
        self._remaining()
        self.pages_processed += 1

        # PDFium renders the media box before cropping. Bound its pixel count
        # (and each side) before allocating the raster, not after rendering it.
        x0, y0, x1, y1 = page.mediabox
        width, height = abs(x1 - x0), abs(y1 - y0)
        if not all(math.isfinite(v) and v > 0 for v in (width, height)):
            raise ProjectError("PDF page has invalid dimensions.")
        resolution = min(
            self.dpi,
            71.9 * math.sqrt(self.MAX_PIXELS / (width * height)),
            71.9 * 5000 / max(width, height),
        )
        if resolution < 72:
            raise ProjectError("PDF page is too large to render safely for OCR.")

        try:
            image = page.to_image(resolution=resolution, antialias=True).original
            with image, io.BytesIO() as buffer:
                if image.width * image.height > self.MAX_PIXELS:
                    raise ProjectError("PDF page exceeds the OCR image size limit.")
                image.save(buffer, format="PNG", dpi=(resolution, resolution))
                png = buffer.getvalue()
        except ProjectError:
            raise
        except Exception as exc:
            raise ProjectError("Could not render the PDF page for OCR.") from exc

        try:
            completed = subprocess.run(
                [self.executable, "stdin", "stdout", "-l", self.language, "--psm", "3"],
                input=png,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=self._remaining(),
                check=False,
                env={**os.environ, "OMP_THREAD_LIMIT": "2"},
            )
        except subprocess.TimeoutExpired as exc:
            raise ProjectError(
                "Resume OCR timed out. Try a smaller or clearer PDF."
            ) from exc
        except OSError as exc:
            raise ProjectError(
                "Could not run local Tesseract. Check its installation."
            ) from exc

        if completed.returncode != 0:
            raise ProjectError(
                f"Tesseract could not read this page. Ensure the requested "
                f"language pack ({self.language}) is installed."
            )
        return completed.stdout.decode("utf-8", errors="replace").strip()
