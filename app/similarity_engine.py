from dataclasses import dataclass

import numpy as np

from utils.config import ProjectError


def cosine_similarity(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ProjectError(
            "Cosine similarity requires matching one-dimensional vectors."
        )
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ProjectError("Embedding contains non-finite values.")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / denominator, -1, 1)) if denominator else 0.0


@dataclass(frozen=True)
class MatchResult:
    overall: float
    semantic: float
    coverage: float | None
    matched: tuple
    missing: tuple
    additional: tuple
    target: tuple
    preferred: tuple
    preferred_matched: tuple
    basis: str

    @property
    def advice(self):
        if self.missing:
            return (
                "Review these target skills: "
                + ", ".join(self.missing)
                + ". Learn or demonstrate them through genuine coursework or projects; "
                "include them on your resume only if you can support them."
            )
        if self.coverage is None:
            return "No target skills detected. Review the description manually."
        return "All detected target skills are mentioned. Add concrete evidence where accurate."


def score_match(cosine, resume_skills, job_skills, config):
    if not np.isfinite(cosine):
        raise ProjectError("Invalid semantic similarity.")
    # Negative similarities do not indicate compatibility; do not turn zero into 50%.
    semantic = float(np.clip(cosine, 0, 1)) * 100
    target, preferred = set(job_skills.target), set(job_skills.preferred)
    resume = set(resume_skills)
    matched, missing = resume & target, target - resume
    coverage = 100 * len(matched) / len(target) if target else None
    overall = (
        semantic
        if coverage is None
        else config.semantic_weight * semantic + config.skill_weight * coverage
    )
    return MatchResult(
        overall,
        semantic,
        coverage,
        tuple(sorted(matched)),
        tuple(sorted(missing)),
        tuple(sorted(resume - target - preferred)),
        tuple(sorted(target)),
        tuple(sorted(preferred)),
        tuple(sorted(resume & preferred)),
        job_skills.basis,
    )
