"""Compare three rankings on the same authored profiles and fictional job corpus."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer

from app.embedding_pipeline import EmbeddingPipeline
from app.faiss_index import FaissJobIndex
from app.job_database import file_digest, load_jobs
from app.job_recommender import JobRecommender, embed_job_text, enrich_jobs
from utils.config import Config, ProjectError, ROOT
from utils.logger import configure_logging
from utils.skill_extractor import SkillExtractor

METHODS = (
    "TF-IDF + cosine",
    "Sentence Transformer + cosine",
    "FAISS + weighted reranking",
)


def ranking_metrics(ranking, relevance, k):
    if not relevance or k < 1:
        raise ValueError(
            "Evaluation requires at least one relevant job and positive K."
        )
    if len(set(ranking)) != len(ranking):
        raise ValueError("Duplicate IDs in ranking.")
    relevant = {key for key, grade in relevance.items() if grade > 0}
    hits = sum(key in relevant for key in ranking[:k])
    dcg = sum(
        (2 ** relevance.get(key, 0) - 1) / np.log2(i + 2)
        for i, key in enumerate(ranking[:k])
    )
    ideal = sum(
        (2**grade - 1) / np.log2(i + 2)
        for i, grade in enumerate(sorted(relevance.values(), reverse=True)[:k])
    )
    return {
        f"precision@{k}": hits / k,
        f"recall@{k}": hits / len(relevant),
        "mrr": next(
            (1 / (i + 1) for i, key in enumerate(ranking) if key in relevant), 0
        ),
        f"ndcg@{k}": dcg / ideal if ideal else 0.0,
    }


def run_evaluation(config, jobs, judgments, *, k=5, baseline_only=False):
    if len(jobs) < k or k < 1:
        raise ProjectError("Evaluation requires at least K jobs and K > 0.")
    if config.retrieve_k < k:
        raise ProjectError("Evaluation K exceeds configured retrieval count.")
    from dataclasses import replace

    config = replace(config, top_k=k)
    ids = [job["job_id"] for job in jobs]
    id_set = set(ids)
    seen = set()
    for item in judgments:
        if (
            item["query_id"] in seen
            or not item["relevance"]
            or set(item["relevance"]) - id_set
            or any(grade not in (0, 1, 2) for grade in item["relevance"].values())
            or not any(item["relevance"].values())
        ):
            raise ProjectError("Invalid evaluation labels or missing referenced job.")
        seen.add(item["query_id"])
    if not judgments:
        raise ProjectError("Evaluation judgments are empty.")
    texts = [embed_job_text(job) for job in jobs]
    process = psutil.Process(os.getpid())
    rows = []
    metadata = {
        "corpus_size": len(jobs),
        "queries": len(judgments),
        "k": k,
        "retrieve_k": min(config.retrieve_k, len(jobs)),
        "model": config.model_name,
        "model_revision": config.model_revision or "default",
        "weights": [config.semantic_weight, config.skill_weight],
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "fuzzy_threshold": config.fuzzy_threshold,
        "threads": config.threads,
        "timing_note": "Query encoding excludes model startup; retrieval excludes query "
        "encoding. RSS is process memory at stage boundary, not peak.",
        "mrr_note": f"MRR is truncated to top {k} for all methods.",
        "dataset_note": "Bundled corpus and relevance judgments are authored synthetic fixtures, not LinkedIn or hiring outcomes.",
    }

    def record(name, item, ranked, query_ms, retrieval_ms):
        rows.append(
            {
                "method": name,
                "query_id": item["query_id"],
                **ranking_metrics(ranked[:k], item["relevance"], k),
                "query_embedding_ms": query_ms,
                "retrieval_ms": retrieval_ms,
                "ranked_ids": " ".join(ranked[:k]),
            }
        )

    start = time.perf_counter()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w[\w+#.\-]*",
        norm="l2",
    )
    matrix = vectorizer.fit_transform(texts)
    metadata["tfidf_fit_seconds"] = time.perf_counter() - start
    for item in judgments:
        start = time.perf_counter()
        query = vectorizer.transform([item["resume"]])
        elapsed = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        scores = (matrix @ query.T).toarray().ravel()
        rank = np.argsort(-scores, kind="stable")
        record(
            METHODS[0],
            item,
            [ids[i] for i in rank],
            elapsed,
            (time.perf_counter() - start) * 1000,
        )
    metadata["rss_after_tfidf_mb"] = process.memory_info().rss / 1024**2
    if not baseline_only:
        import faiss

        faiss.omp_set_num_threads(config.threads)
        model = EmbeddingPipeline(config)
        extractor = SkillExtractor(config.taxonomy_path, config.fuzzy_threshold)
        start = time.perf_counter()
        model._get_model()
        metadata["model_load_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        vectors = model.encode(texts)
        metadata["job_embedding_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        bundle = FaissJobIndex.create(vectors, enrich_jobs(jobs, extractor))
        metadata["index_build_seconds"] = time.perf_counter() - start
        metadata["faiss_index_bytes"] = int(faiss.serialize_index(bundle.index).nbytes)
        metadata["rss_after_index_mb"] = process.memory_info().rss / 1024**2
        recommender = JobRecommender(bundle, config)
        for item in judgments:
            start = time.perf_counter()
            query = model.embed(item["resume"])
            elapsed = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            rank = np.argsort(-(vectors @ query), kind="stable")
            record(
                METHODS[1],
                item,
                [ids[i] for i in rank],
                elapsed,
                (time.perf_counter() - start) * 1000,
            )
            start = time.perf_counter()
            results = recommender.recommend(query, extractor.extract(item["resume"]))
            record(
                METHODS[2],
                item,
                [r.job["job_id"] for r in results],
                elapsed,
                (time.perf_counter() - start) * 1000,
            )
    metadata["baseline_only"] = baseline_only
    return pd.DataFrame(rows), metadata


def save_results(rows, metadata, output):
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "per_query.csv", index=False)
    metrics = (
        rows.drop(columns=["query_id", "ranked_ids"])
        .groupby("method", sort=False)
        .mean()
    )
    metrics.to_csv(output / "metrics.csv", float_format="%.6f")
    (output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    quality = metrics.drop(columns=["query_embedding_ms", "retrieval_ms"])
    long = quality.reset_index().melt(
        id_vars="method", var_name="metric", value_name="score"
    )
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    sns.barplot(
        data=long, x="metric", y="score", hue="method", ax=ax, palette="colorblind"
    )
    ax.set_ylim(0, 1.08)
    ax.set(
        xlabel="", ylabel="Mean score", title="Retrieval evaluation (synthetic fixture)"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False)
    fig.savefig(output / "comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(metrics.round(4).to_string())
    print(f"Results: {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--jobs", type=Path, default=ROOT / "tests/fixtures/jobs.csv")
    parser.add_argument(
        "--judgments", type=Path, default=ROOT / "tests/fixtures/judgments.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "docs/evaluation_results")
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Run TF-IDF only if pretrained model cannot be obtained.",
    )
    args = parser.parse_args()
    try:
        config = Config.from_env()
        jobs = load_jobs(args.jobs)
        judgments = json.loads(args.judgments.read_text(encoding="utf-8"))
        rows, metadata = run_evaluation(
            config, jobs, judgments, k=args.k, baseline_only=args.baseline_only
        )
        from importlib.metadata import version
        import platform

        metadata.update(
            {
                "jobs_sha256": file_digest(args.jobs),
                "judgments_sha256": file_digest(args.judgments),
                "dataset_note": (
                    "Bundled fictional fixture, not LinkedIn or hiring outcomes."
                    if args.jobs.resolve()
                    == (ROOT / "tests/fixtures/jobs.csv").resolve()
                    else "User-provided evaluation corpus; review its provenance and labels."
                ),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "versions": {
                    name: version(name)
                    for name in (
                        "sentence-transformers",
                        "transformers",
                        "torch",
                        "faiss-cpu",
                        "numpy",
                        "pandas",
                        "scikit-learn",
                        "rapidfuzz",
                    )
                },
            }
        )
        save_results(rows, metadata, args.output)
    except (ProjectError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    configure_logging()
    main()
