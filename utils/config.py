"""Environment-based settings; all relative paths resolve from the project root."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_SOURCE = "https://www.kaggle.com/dsv/9200871"


class ProjectError(Exception):
    """An expected error that can be shown to a user."""


@dataclass(frozen=True)
class Config:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    model_cache: Path = ROOT / "models"
    raw_path: Path = ROOT / "data/raw/postings.csv"
    dataset_path: Path = ROOT / "data/processed/jobs.csv"
    index_dir: Path = ROOT / "indexes"
    taxonomy_path: Path = ROOT / "data/skills_taxonomy.json"
    batch_size: int = 32
    chunk_size: int = 220
    chunk_overlap: int = 40
    semantic_weight: float = 0.70
    skill_weight: float = 0.30
    fuzzy_threshold: float = 92
    retrieve_k: int = 50
    top_k: int = 5
    dataset_limit: int = 2000
    threads: int = 4
    offline: bool = False
    host: str = "127.0.0.1"
    port: int = 7860
    max_pdf_mb: int = 10
    max_pdf_pages: int = 30
    max_text_chars: int = 150_000
    ocr_enabled: bool = True
    ocr_language: str = "eng"
    ocr_dpi: int = 250
    ocr_timeout_seconds: int = 90
    ocr_max_pages: int = 10

    @property
    def index_path(self):
        return self.index_dir / "jobs.faiss"

    @property
    def metadata_path(self):
        return self.index_dir / "jobs.json"

    def __post_init__(self):
        if not self.model_name.strip():
            raise ProjectError("Model name cannot be empty.")
        if not (16 <= self.chunk_size and 0 <= self.chunk_overlap < self.chunk_size):
            raise ProjectError("Chunk size must be >=16; overlap must be smaller.")
        if (
            not 0 <= self.semantic_weight <= 1
            or not 0 <= self.skill_weight <= 1
            or abs(self.semantic_weight + self.skill_weight - 1) > 1e-8
        ):
            raise ProjectError("Score weights must be nonnegative and sum to 1.")
        if not 0 <= self.fuzzy_threshold <= 100:
            raise ProjectError("Fuzzy threshold must be between 0 and 100.")
        if (
            min(
                self.batch_size,
                self.top_k,
                self.threads,
                self.max_pdf_mb,
                self.max_pdf_pages,
                self.max_text_chars,
            )
            < 1
        ):
            raise ProjectError(
                "Batch, top-k, thread and upload limits must be positive."
            )
        if self.retrieve_k < self.top_k or self.dataset_limit < 0:
            raise ProjectError(
                "Retrieve-k must be >= top-k; dataset limit cannot be negative."
            )
        if not re.fullmatch(r"[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*", self.ocr_language):
            raise ProjectError(
                "OCR language must be a Tesseract language code (e.g. eng)."
            )
        if not 100 <= self.ocr_dpi <= 300:
            raise ProjectError("OCR DPI must be between 100 and 300.")
        if (
            not 1 <= self.ocr_timeout_seconds <= 300
            or not 1 <= self.ocr_max_pages <= 30
        ):
            raise ProjectError("OCR timeout must be 1–300 seconds; page limit 1–30.")
        if not 1 <= self.port <= 65535:
            raise ProjectError("Port must be between 1 and 65535.")

    @classmethod
    def from_env(cls):
        defaults = cls()
        values = {}
        try:
            for key, default in vars(defaults).items():
                raw = os.getenv("RJM_" + key.upper())
                if raw is None:
                    continue
                if isinstance(default, Path):
                    values[key] = ROOT / Path(raw).expanduser()
                elif isinstance(default, bool):
                    if raw.lower() not in {"true", "false", "1", "0"}:
                        raise ValueError(key)
                    values[key] = raw.lower() in {"true", "1"}
                else:
                    values[key] = type(default)(raw)
            return cls(**values)
        except ValueError as exc:
            raise ProjectError("Invalid RJM_ environment variable value.") from exc
