import logging
import time
from dataclasses import dataclass

from app.faiss_index import FaissJobIndex
from app.similarity_engine import score_match
from utils.skill_extractor import JobSkills

log = logging.getLogger(__name__)


def embed_job_text(job):
    return f"{job['title']}\n{job['description']}"


def enrich_jobs(jobs, extractor):
    enriched = []
    for job in jobs:
        skills = extractor.job_skills(job["description"])
        enriched.append(
            {
                **job,
                "target_skills": sorted(skills.target),
                "preferred_skills": sorted(skills.preferred),
                "skill_basis": skills.basis,
            }
        )
    return enriched


def build_index(jobs, embedding, extractor, config):
    jobs = enrich_jobs(jobs, extractor)
    # Encode groups of documents, while the embedding pipeline also batches chunks.
    import numpy as np

    batches = []
    for offset in range(0, len(jobs), max(config.batch_size * 4, 1)):
        batches.append(
            embedding.encode(
                [
                    embed_job_text(j)
                    for j in jobs[offset : offset + config.batch_size * 4]
                ]
            )
        )
    if not batches:
        from utils.config import ProjectError

        raise ProjectError("No jobs to index.")
    return FaissJobIndex.create(np.concatenate(batches), jobs)


@dataclass(frozen=True)
class Recommendation:
    job: dict
    match: object


class JobRecommender:
    def __init__(self, bundle, config):
        self.bundle, self.config = bundle, config

    def recommend(self, vector, resume_skills, filters=None):
        start = time.perf_counter()
        filters = {
            key: value.strip().casefold()
            for key, value in (filters or {}).items()
            if key in {"title", "location", "experience", "job_type"}
            and value
            and value.strip()
        }
        eligible = None
        if filters:
            eligible = {
                i
                for i, job in enumerate(self.bundle.jobs)
                if all(
                    value in job[field].casefold() for field, value in filters.items()
                )
            }
        hits = self.bundle.search(vector, self.config.retrieve_k, eligible)
        results = []
        for i, similarity in hits:
            job = self.bundle.jobs[i]
            skills = JobSkills(
                frozenset(job["target_skills"]),
                frozenset(job["preferred_skills"]),
                job["skill_basis"],
            )
            results.append(
                Recommendation(
                    job, score_match(similarity, resume_skills, skills, self.config)
                )
            )
        results.sort(
            key=lambda result: (
                -result.match.overall,
                -result.match.semantic,
                result.job["job_id"],
            )
        )
        log.info(
            "Reranked %d candidates in %.3f s",
            len(results),
            time.perf_counter() - start,
        )
        return results[: self.config.top_k]
