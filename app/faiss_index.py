import json
import logging
import os
import tempfile
from pathlib import Path

import faiss
import numpy as np

from app.embedding_pipeline import normalize_rows
from app.job_database import FIELDS, file_digest
from utils.config import ProjectError

log = logging.getLogger(__name__)
SCHEMA = 2


def index_signature(config):
    try:
        return {
            "schema": SCHEMA,
            "dataset_sha256": file_digest(config.dataset_path),
            "taxonomy_sha256": file_digest(config.taxonomy_path),
            "model": config.model_name,
            "revision": config.model_revision or "default model revision",
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "fuzzy_threshold": config.fuzzy_threshold,
            "dataset_limit": config.dataset_limit,
            "max_text_chars": config.max_text_chars,
        }
    except OSError as exc:
        raise ProjectError(
            "Missing dataset or taxonomy. Prepare the dataset first."
        ) from exc


class FaissJobIndex:
    def __init__(self, index, jobs):
        if not jobs or index.ntotal != len(jobs) or index.d < 1:
            raise ProjectError("FAISS index and metadata are empty or inconsistent.")
        self.index, self.jobs = index, jobs

    @classmethod
    def create(cls, embeddings, jobs):
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or not len(matrix) or len(matrix) != len(jobs):
            raise ProjectError("Invalid embeddings or empty job dataset.")
        if not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0):
            raise ProjectError("Index cannot contain zero or non-finite vectors.")
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(np.ascontiguousarray(normalize_rows(matrix)))
        return cls(index, jobs)

    def search(self, query, k, eligible=None):
        query = np.asarray(query, dtype=np.float32)
        if (
            query.shape != (self.index.d,)
            or not np.isfinite(query).all()
            or np.linalg.norm(query) == 0
            or k < 1
        ):
            raise ProjectError("Invalid search vector or retrieval count.")
        if eligible is not None and not eligible:
            return []
        # Flat exact search: when filtered, search all IDs then keep eligible results.
        # This avoids post-filtering only 50 matches and missing valid jobs.
        count = self.index.ntotal if eligible is not None else min(k, self.index.ntotal)
        scores, ids = self.index.search(
            np.ascontiguousarray(normalize_rows(query)[None]), count
        )
        hits = [
            (int(i), float(s))
            for i, s in zip(ids[0], scores[0])
            if i >= 0 and (eligible is None or int(i) in eligible)
        ]
        return hits[:k]

    def save(self, config):
        config.index_dir.mkdir(parents=True, exist_ok=True)
        # Temporary directory keeps partially generated files out of the active bundle.
        with tempfile.TemporaryDirectory(dir=config.index_dir) as directory:
            directory = Path(directory)
            binary, metadata = directory / "jobs.faiss", directory / "jobs.json"
            faiss.write_index(self.index, str(binary))
            metadata.write_text(
                json.dumps(self.jobs, ensure_ascii=False), encoding="utf-8"
            )
            manifest = {
                "signature": index_signature(config),
                "index_sha256": file_digest(binary),
                "metadata_sha256": file_digest(metadata),
                "count": len(self.jobs),
                "dimension": self.index.d,
            }
            (directory / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            os.replace(binary, config.index_path)
            os.replace(metadata, config.metadata_path)
            os.replace(directory / "manifest.json", config.index_dir / "manifest.json")
        log.info("Saved FAISS bundle: %d vectors, d=%d", len(self.jobs), self.index.d)

    @classmethod
    def load(cls, config):
        try:
            manifest = json.loads(
                (config.index_dir / "manifest.json").read_text(encoding="utf-8")
            )
            if manifest["signature"] != index_signature(config):
                raise ProjectError(
                    "Index is stale: dataset, model, taxonomy or settings changed. "
                    "Run scripts/build_index.py."
                )
            if manifest["index_sha256"] != file_digest(config.index_path) or manifest[
                "metadata_sha256"
            ] != file_digest(config.metadata_path):
                raise ProjectError("Index bundle checksum mismatch. Rebuild the index.")
            jobs = json.loads(config.metadata_path.read_text(encoding="utf-8"))
            if not isinstance(jobs, list) or any(
                not isinstance(j, dict)
                or not set(FIELDS).issubset(j)
                or not isinstance(j.get("target_skills"), list)
                or not isinstance(j.get("preferred_skills"), list)
                or not isinstance(j.get("skill_basis"), str)
                for j in jobs
            ):
                raise ProjectError("Invalid index metadata. Rebuild the index.")
            if len({j["job_id"] for j in jobs}) != len(jobs):
                raise ProjectError("Duplicate IDs in metadata. Rebuild the index.")
            index = faiss.read_index(str(config.index_path))
            if (
                not isinstance(index, faiss.IndexFlatIP)
                or index.ntotal != manifest["count"]
                or index.d != manifest["dimension"]
            ):
                raise ProjectError(
                    "Index dimensions or type mismatch. Rebuild the index."
                )
            bundle = cls(index, jobs)
        except ProjectError:
            raise
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise ProjectError(
                "Missing or corrupt FAISS bundle. Run scripts/build_index.py."
            ) from exc
        log.info("Loaded FAISS bundle with %d jobs", len(bundle.jobs))
        return bundle
