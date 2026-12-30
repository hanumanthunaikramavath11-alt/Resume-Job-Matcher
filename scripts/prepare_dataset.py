import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.job_database import load_jobs, save_jobs
from utils.config import Config, DATASET_SOURCE, ProjectError, ROOT
from utils.logger import configure_logging


def main():
    config = Config.from_env()
    parser = argparse.ArgumentParser(
        description="Validate, clean and deduplicate a jobs CSV."
    )
    parser.add_argument("--input", type=Path, default=config.raw_path)
    parser.add_argument("--output", type=Path, default=config.dataset_path)
    parser.add_argument(
        "--limit", type=int, default=config.dataset_limit, help="0 selects all jobs"
    )
    parser.add_argument(
        "--mapping", type=Path, help="JSON mapping canonical fields to CSV columns"
    )
    parser.add_argument(
        "--source", default=None, help="Optional dataset provenance label"
    )
    parser.add_argument(
        "--fixture", action="store_true", help="Use fictional evaluation jobs"
    )
    args = parser.parse_args()
    try:
        path = ROOT / "tests/fixtures/jobs.csv" if args.fixture else args.input
        if not args.fixture and not path.exists() and path == config.raw_path:
            alternative = path.with_name("job_postings.csv")
            if alternative.exists():
                path = alternative
        mapping = (
            json.loads(args.mapping.read_text(encoding="utf-8")) if args.mapping else {}
        )
        source = (
            "Synthetic evaluation fixture (not real listings)"
            if args.fixture
            else args.source
            or (
                DATASET_SOURCE
                if path
                in {config.raw_path, config.raw_path.with_name("job_postings.csv")}
                else None
            )
        )
        jobs = load_jobs(path, limit=args.limit, mapping=mapping, source=source)
        save_jobs(jobs, args.output)
        print(f"Prepared {len(jobs)} jobs -> {args.output}")
    except (ProjectError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    configure_logging()
    main()
