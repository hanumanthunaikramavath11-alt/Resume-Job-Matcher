import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

import pandas as pd

from utils.config import ProjectError
from utils.text_cleaner import semantic_text

log = logging.getLogger(__name__)
FIELDS = (
    "job_id",
    "title",
    "company",
    "location",
    "description",
    "experience",
    "job_type",
    "salary",
    "url",
    "source",
)
ALIASES = {
    "job_id": ("job_id", "id"),
    "title": ("title", "job_title"),
    "company": ("company", "company_name", "name"),
    "description": ("description", "job_description"),
    "location": ("location",),
    "experience": ("experience", "formatted_experience_level", "experience_level"),
    "job_type": ("job_type", "formatted_work_type", "work_type"),
    "salary": ("salary", "normalized_salary", "med_salary"),
    "url": ("url", "application_url", "job_posting_url", "job_url"),
    "source": ("source",),
}


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jobs(path, *, limit=0, mapping=None, source=None):
    path = Path(path)
    if not path.is_file():
        raise ProjectError(f"Dataset missing: {path}. Run scripts/prepare_dataset.py.")
    mapping = mapping or {}
    if set(mapping) - set(FIELDS):
        raise ProjectError("Column mapping contains unknown canonical fields.")
    if limit < 0:
        raise ProjectError("Dataset limit cannot be negative.")
    jobs, seen_ids, seen_content = [], set(), set()
    try:
        columns = pd.read_csv(path, nrows=0).columns
        selected = {}
        for field, aliases in ALIASES.items():
            if field in mapping:
                if mapping[field] not in columns:
                    raise ProjectError(f"Mapped column missing for {field}.")
                selected[field] = mapping[field]
            else:
                selected[field] = next(
                    (name for name in aliases if name in columns), None
                )
        for field in ("job_id", "title", "description"):
            if not selected[field]:
                raise ProjectError(f"CSV missing required column: {field}.")
        url_fallbacks = [col for col in ALIASES["url"] if col in columns]
        included = set(selected.values()) - {None}
        if "url" not in mapping:
            included.update(url_fallbacks)
        for chunk in pd.read_csv(
            path,
            usecols=list(included),
            dtype=str,
            keep_default_na=False,
            chunksize=2000,
        ):
            for record in chunk.to_dict("records"):
                job = {
                    field: str(record.get(col, "")).strip() if col else ""
                    for field, col in selected.items()
                }
                if not job["url"] and "url" not in mapping:
                    job["url"] = next(
                        (
                            record[col].strip()
                            for col in url_fallbacks
                            if record[col].strip()
                        ),
                        "",
                    )
                job["description"] = semantic_text(job["description"])
                if not all(job[field] for field in ("job_id", "title", "description")):
                    continue
                if not job["source"]:
                    job["source"] = source or "User-provided CSV (source not specified)"
                key = tuple(
                    " ".join(job[field].casefold().split())
                    for field in ("title", "company", "location", "description")
                )
                content = hashlib.sha256(json.dumps(key).encode()).digest()
                if job["job_id"] in seen_ids or content in seen_content:
                    continue
                seen_ids.add(job["job_id"])
                seen_content.add(content)
                jobs.append(job)
                if limit and len(jobs) >= limit:
                    log.info("Loaded %d unique jobs (configured limit)", len(jobs))
                    return jobs
    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeError,
        OSError,
        ValueError,
    ) as exc:
        raise ProjectError(
            "Could not read CSV. Check encoding, delimiter and columns."
        ) from exc
    if not jobs:
        raise ProjectError("Dataset contains no valid job postings.")
    log.info("Loaded %d unique jobs", len(jobs))
    return jobs


def save_jobs(jobs, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(jobs, columns=FIELDS).to_csv(temporary, index=False)
    temporary.replace(path)


def dataset_stats(jobs, extractor=None):
    counts = Counter()
    for job in jobs:
        if "target_skills" in job:
            counts.update(
                set(job["target_skills"]) | set(job.get("preferred_skills", []))
            )
        elif extractor:
            skills = extractor.job_skills(job["description"])
            counts.update(skills.target | skills.preferred)
    return {
        "jobs": len(jobs),
        "companies": len({j["company"] for j in jobs if j["company"]}),
        "locations": len({j["location"] for j in jobs if j["location"]}),
        "titles": Counter(j["title"] for j in jobs).most_common(10),
        "skills": counts.most_common(10),
        "sources": sorted({j["source"] for j in jobs}),
        "filters": {
            field: sorted({j[field] for j in jobs if j[field]})
            for field in ("title", "location", "experience", "job_type")
        },
    }
