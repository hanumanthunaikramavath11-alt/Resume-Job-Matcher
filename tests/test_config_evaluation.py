from dataclasses import replace

import pytest

from scripts.evaluate import ranking_metrics
from utils.config import Config, ProjectError


def test_config_validates(config):
    with pytest.raises(ProjectError):
        replace(config, chunk_overlap=config.chunk_size)
    with pytest.raises(ProjectError):
        replace(config, semantic_weight=0.9)
    with pytest.raises(ProjectError):
        replace(config, retrieve_k=1)


def test_config_env(monkeypatch):
    monkeypatch.setenv("RJM_OFFLINE", "true")
    monkeypatch.setenv("RJM_BATCH_SIZE", "8")
    assert Config.from_env().offline
    assert Config.from_env().batch_size == 8


def test_metrics():
    metrics = ranking_metrics(["a", "x", "b"], {"a": 2, "b": 1}, 3)
    assert metrics["precision@3"] == pytest.approx(2 / 3)
    assert metrics["recall@3"] == 1
    assert metrics["mrr"] == 1
    assert 0 < metrics["ndcg@3"] < 1
