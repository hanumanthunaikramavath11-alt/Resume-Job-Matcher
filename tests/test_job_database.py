import pandas as pd
import pytest

from app.job_database import load_jobs, save_jobs, dataset_stats
from utils.config import ProjectError


def test_mapping_dedup_and_limit(tmp_path):
    path = tmp_path / "raw.csv"
    pd.DataFrame(
        {
            "identifier": ["1", "1", "2", "3", "4"],
            "role": ["A", "B", "A", "", "C"],
            "body": ["Python", "SQL", "Python", "SQL", "Docker"],
        }
    ).to_csv(path, index=False)
    rows = load_jobs(
        path, mapping={"job_id": "identifier", "title": "role", "description": "body"}
    )
    assert [r["job_id"] for r in rows] == ["1", "4"]
    assert rows[0]["company"] == ""
    assert (
        len(
            load_jobs(
                path,
                limit=1,
                mapping={
                    "job_id": "identifier",
                    "title": "role",
                    "description": "body",
                },
            )
        )
        == 1
    )


def test_invalid_csv(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("title\nExample")
    with pytest.raises(ProjectError, match="required column"):
        load_jobs(path)
    with pytest.raises(ProjectError):
        load_jobs(tmp_path / "missing.csv")


def test_roundtrip(config, catalog, extractor):
    save_jobs(catalog, config.dataset_path)
    result = load_jobs(config.dataset_path)
    assert result == catalog
    stats = dataset_stats(result, extractor)
    assert stats["jobs"] == 24
    assert stats["companies"] > 0
    assert stats["skills"]


def test_empty_dataset(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("job_id,title,description\n,,\n")
    with pytest.raises(ProjectError, match="no valid"):
        load_jobs(path)
