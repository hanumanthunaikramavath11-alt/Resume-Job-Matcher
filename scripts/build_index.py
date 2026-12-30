import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.embedding_pipeline import EmbeddingPipeline
from app.faiss_index import FaissJobIndex, index_signature
from app.job_database import load_jobs
from app.job_recommender import build_index
from utils.config import Config, ProjectError
from utils.logger import configure_logging
from utils.skill_extractor import SkillExtractor


def main():
    parser = argparse.ArgumentParser(
        description="Build or reuse a persistent FAISS bundle."
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = Config.from_env()
    try:
        if not args.force:
            try:
                existing = FaissJobIndex.load(config)
                print(f"Reusing {len(existing.jobs)} indexed jobs.")
                return
            except ProjectError as exc:
                print(f"Building index: {exc}")
        signature = index_signature(config)
        jobs = load_jobs(config.dataset_path, limit=config.dataset_limit)
        bundle = build_index(
            jobs,
            EmbeddingPipeline(config),
            SkillExtractor(config.taxonomy_path, config.fuzzy_threshold),
            config,
        )
        if signature != index_signature(config):
            raise ProjectError("Inputs changed during the build; retry.")
        bundle.save(config)
        print(f"Indexed {len(jobs)} jobs, {bundle.index.d} dimensions.")
    except ProjectError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    configure_logging()
    main()
