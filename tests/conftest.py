from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from reportlab.pdfgen import canvas

from utils.config import Config, ROOT
from utils.skill_extractor import SkillExtractor


@pytest.fixture
def config(tmp_path):
    return replace(
        Config(),
        dataset_path=tmp_path / "jobs.csv",
        index_dir=tmp_path / "indexes",
        dataset_limit=0,
    )


@pytest.fixture
def extractor(config):
    return SkillExtractor(config.taxonomy_path)


@pytest.fixture
def pdf_bytes():
    def make(*pages):
        buffer = BytesIO()
        doc = canvas.Canvas(buffer)
        for page in pages:
            text = doc.beginText(60, 780)
            for line in page.splitlines():
                text.textLine(line)
            doc.drawText(text)
            doc.showPage()
        doc.save()
        return buffer.getvalue()

    return make


@pytest.fixture
def catalog():
    from app.job_database import load_jobs

    return load_jobs(ROOT / "tests/fixtures/jobs.csv")


class TinyEmbedding:
    """Controlled test double, never used in the application or measured evaluation."""

    def encode(self, documents):
        result = []
        for text in documents:
            low = text.casefold()
            vector = np.array(
                [
                    1 + low.count("python"),
                    1 + low.count("java"),
                    1 + low.count("docker"),
                    1 + low.count("sql"),
                ],
                dtype=np.float32,
            )
            result.append(vector / np.linalg.norm(vector))
        return np.stack(result)

    def embed(self, text):
        return self.encode([text])[0]
