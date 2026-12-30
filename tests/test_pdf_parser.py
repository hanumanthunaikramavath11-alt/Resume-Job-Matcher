import pytest

from utils.config import ProjectError
from utils.pdf_parser import extract_pdf


def test_valid_pdf(pdf_bytes):
    payload = pdf_bytes(
        "Technical resume: Python C++ SQL PostgreSQL Docker Kubernetes."
    )
    assert "C++" in extract_pdf(payload)
    assert "PostgreSQL" in extract_pdf(payload)


def test_mult_page(pdf_bytes):
    assert "second page" in extract_pdf(
        pdf_bytes(
            "First page contains Python and multiple years of programming experience.",
            "This second page contains an additional systems engineering project.",
        )
    )


@pytest.mark.parametrize("payload", [b"", b"not a pdf", b"%PDF-1.7 broken"])
def test_invalid(payload):
    with pytest.raises(ProjectError):
        extract_pdf(payload)


def test_empty(pdf_bytes):
    with pytest.raises(ProjectError, match="insufficient"):
        extract_pdf(pdf_bytes(""))


def test_insufficient(pdf_bytes):
    with pytest.raises(ProjectError, match="insufficient"):
        extract_pdf(pdf_bytes("A B"))


def test_limit(pdf_bytes):
    with pytest.raises(ProjectError, match="pages"):
        extract_pdf(pdf_bytes("a", "b"), max_pages=1)


def test_pdfplumber_fallback(pdf_bytes, monkeypatch):
    import PyPDF2

    def fail(*args, **kwargs):
        raise ValueError("test failure")

    monkeypatch.setattr(PyPDF2, "PdfReader", fail)
    assert "Python" in extract_pdf(
        pdf_bytes("A candidate with Python programming experience and SQL databases.")
    )
