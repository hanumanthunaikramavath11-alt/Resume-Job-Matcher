import numpy as np
import pytest

from app.faiss_index import FaissJobIndex
from app.job_database import save_jobs
from app.job_recommender import enrich_jobs
from utils.config import ProjectError


@pytest.fixture
def bundle(config, catalog, extractor):
    jobs = catalog[:3]
    save_jobs(jobs, config.dataset_path)
    return FaissJobIndex.create(np.eye(3), enrich_jobs(jobs, extractor))


def test_retrieval_metadata(bundle):
    hits = bundle.search([0, 1, 0], 5)
    assert hits[0] == (1, 1)
    assert bundle.jobs[hits[0][0]]["job_id"] == "j02"
    assert bundle.search([0, 1, 0], 1, {2})[0][0] == 2
    assert bundle.search([0, 1, 0], 5, set()) == []


def test_persistence(config, bundle):
    bundle.save(config)
    loaded = FaissJobIndex.load(config)
    assert loaded.jobs == bundle.jobs
    assert loaded.search([0, 0, 1], 1) == [(2, 1)]


def test_metadata_corruption(config, bundle):
    bundle.save(config)
    config.metadata_path.write_text("[]")
    with pytest.raises(ProjectError, match="checksum"):
        FaissJobIndex.load(config)


def test_stale(config, bundle):
    bundle.save(config)
    with config.dataset_path.open("a") as out:
        out.write("\n")
    with pytest.raises(ProjectError, match="stale"):
        FaissJobIndex.load(config)


def test_missing(config):
    with pytest.raises(ProjectError):
        FaissJobIndex.load(config)


def test_empty_and_bad_vectors():
    with pytest.raises(ProjectError):
        FaissJobIndex.create(np.empty((0, 3)), [])
    with pytest.raises(ProjectError):
        FaissJobIndex.create([[0, 0]], [{}])
