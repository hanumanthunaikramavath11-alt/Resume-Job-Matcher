import io
import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PyPDF2 import PdfReader, PdfWriter

from app.job_database import save_jobs
from app.job_recommender import build_index
from app.pipeline import ResumeJobPipeline
from scripts.smoke_app import make_resume_pdf
from tests.conftest import TinyEmbedding
from utils.config import Config, ProjectError
from utils.ocr import LocalOCR
from utils.pdf_parser import extract_pdf


@pytest.fixture
def scanned_pdf(tmp_path):
    path = tmp_path / "scan.pdf"
    make_resume_pdf(path, scanned=True)
    payload = path.read_bytes()
    assert not PdfReader(io.BytesIO(payload)).pages[0].extract_text().strip()
    return payload


def join_pdfs(*payloads):
    dest = PdfWriter()
    for payload in payloads:
        for page in PdfReader(io.BytesIO(payload)).pages:
            dest.add_page(page)
    with io.BytesIO() as buffer:
        dest.write(buffer)
        return buffer.getvalue()


def test_native_pdf_does_not_run_ocr(pdf_bytes, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("OCR should not run for a normal text PDF")

    monkeypatch.setattr(LocalOCR, "page_text", unexpected)
    payload = pdf_bytes(
        "Python SQL engineer with several years of application experience."
    )
    assert "Python" in extract_pdf(payload)


def test_missing_engine_is_actionable(scanned_pdf, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda *_: None)
    with pytest.raises(ProjectError, match="Install Tesseract"):
        extract_pdf(scanned_pdf)


def test_disabled_ocr_is_actionable(scanned_pdf):
    with pytest.raises(ProjectError, match="OCR is disabled"):
        extract_pdf(scanned_pdf, ocr_enabled=False)


def test_mixed_document_only_ocr_deficient_page(scanned_pdf, pdf_bytes, monkeypatch):
    calls = []

    def fake(self, page):
        calls.append(page.page_number)
        return "Python and SQL experience building database applications."

    monkeypatch.setattr(LocalOCR, "page_text", fake)
    native = pdf_bytes(
        "First page contains Java and Linux systems engineering experience."
    )
    result = extract_pdf(join_pdfs(native, scanned_pdf))
    assert calls == [2]
    assert "First page" in result and "Python and SQL" in result
    assert result.index("First page") < result.index("Python")


def test_timeout_does_not_return_partial_text(scanned_pdf, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda *_: "/usr/bin/tesseract")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(ProjectError, match="timed out"):
        extract_pdf(scanned_pdf)


def test_page_budget(scanned_pdf, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda *_: "/usr/bin/tesseract")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout=b"Python and SQL application development experience."
        ),
    )
    with pytest.raises(ProjectError, match="1-page OCR limit"):
        extract_pdf(join_pdfs(scanned_pdf, scanned_pdf), ocr_max_pages=1)


def test_engine_failure(scanned_pdf, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda *_: "/usr/bin/tesseract")
    monkeypatch.setattr(
        subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(returncode=1)
    )
    with pytest.raises(ProjectError, match="language pack"):
        extract_pdf(scanned_pdf, ocr_language="eng")


def test_invalid_ocr_settings(config, monkeypatch):
    with pytest.raises(ProjectError, match="OCR DPI"):
        replace(config, ocr_dpi=400)
    with pytest.raises(ProjectError, match="OCR timeout"):
        replace(config, ocr_timeout_seconds=0)
    with pytest.raises(ProjectError, match="OCR language"):
        replace(config, ocr_language="--invalid")
    monkeypatch.setenv("RJM_OCR_ENABLED", "false")
    assert not Config.from_env().ocr_enabled


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="Install Tesseract to run real OCR"
)
def test_real_ocr_and_both_workflows(config, catalog, extractor, scanned_pdf):
    text = extract_pdf(scanned_pdf)
    assert "Python" in text and "SQL" in text

    save_jobs(catalog, config.dataset_path)
    build_index(catalog, TinyEmbedding(), extractor, config).save(config)
    pipeline = ResumeJobPipeline(config, TinyEmbedding())
    result = pipeline.match_pdf(scanned_pdf, "Required skills: Python, SQL, Docker")
    assert result.matched == ("Python", "SQL")
    assert result.missing == ("Docker",)
    assert len(pipeline.recommend_pdf(scanned_pdf)) == 5


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="Install Tesseract to run real OCR"
)
def test_real_mixed_pdf(scanned_pdf, pdf_bytes):
    native = pdf_bytes(
        "Native text page contains Java and Linux application development."
    )
    result = extract_pdf(join_pdfs(native, scanned_pdf))
    assert "Native text page" in result
    assert "Python" in result and "SQL" in result
