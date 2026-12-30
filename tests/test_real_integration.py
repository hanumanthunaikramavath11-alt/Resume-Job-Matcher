import os

import numpy as np
import pytest

from app.embedding_pipeline import EmbeddingPipeline
from app.job_database import save_jobs
from app.job_recommender import build_index
from app.pipeline import ResumeJobPipeline
from utils.config import Config

pytestmark = [
    pytest.mark.real_model,
    pytest.mark.skipif(
        os.getenv("RJM_RUN_REAL_MODEL") != "1",
        reason="Opt in to pretrained model integration",
    ),
]


def test_real_pdf_embedding_and_index(config, catalog, extractor, pdf_bytes):
    from dataclasses import replace

    env = Config.from_env()
    config = replace(
        config,
        model_name=env.model_name,
        model_cache=env.model_cache,
        offline=env.offline,
        model_revision=env.model_revision,
    )
    embedder = EmbeddingPipeline(config)
    text = "Python machine learning and scikit-learn. " * 100 + "Kubernetes deployment."
    windows = list(embedder.token_windows(text))
    assert len(windows) > 1 and "Kubernetes" in windows[-1][0]
    vectors = embedder.encode([text, "Database SQL queries"])
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    save_jobs(catalog, config.dataset_path)
    build_index(catalog, embedder, extractor, config).save(config)
    pipeline = ResumeJobPipeline(config, embedder)
    pdf = pdf_bytes(
        "Python machine learning classification models using Pandas and scikit-learn."
    )
    result = pipeline.match_pdf(pdf, "Required: Python, Pandas, Docker")
    assert result.coverage == pytest.approx(200 / 3)
    assert result.missing == ("Docker",)
    ranked = pipeline.recommend_pdf(pdf)
    assert len(ranked) == 5
    assert "j01" in {r.job["job_id"] for r in ranked}
