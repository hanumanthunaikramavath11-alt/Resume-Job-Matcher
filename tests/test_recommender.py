from dataclasses import replace


from app.faiss_index import FaissJobIndex
from app.job_database import save_jobs
from app.job_recommender import JobRecommender, build_index, enrich_jobs
from app.pipeline import ResumeJobPipeline
from tests.conftest import TinyEmbedding


def test_reranking(config, catalog, extractor):
    # Slightly less similar vector with full skill coverage should win.
    jobs = enrich_jobs(catalog[:2], extractor)
    jobs[0]["target_skills"] = ["Docker"]
    jobs[1]["target_skills"] = ["Python"]
    bundle = FaissJobIndex.create([[1, 0], [0.98, 0.2]], jobs)
    results = JobRecommender(bundle, config).recommend([1, 0], {"Python"})
    assert [r.job["job_id"] for r in results] == ["j02", "j01"]


def test_top_five_and_filtered(config, catalog, extractor):
    bundle = build_index(catalog, TinyEmbedding(), extractor, config)
    recommender = JobRecommender(bundle, replace(config, retrieve_k=5))
    results = recommender.recommend([1, 0, 0, 0], {"Python"})
    assert len(results) == 5
    assert all(a.match.overall >= b.match.overall for a, b in zip(results, results[1:]))
    filtered = recommender.recommend([1, 0, 0, 0], {"Python"}, {"location": "Mumbai"})
    assert len(filtered) == sum(j["location"] == "Mumbai" for j in catalog)
    assert all(r.job["location"] == "Mumbai" for r in filtered)
    assert recommender.recommend([1, 0, 0, 0], set(), {"location": "Nowhere"}) == []


def test_pdf_to_persisted_recommendations(config, catalog, extractor, pdf_bytes):
    save_jobs(catalog, config.dataset_path)
    build_index(catalog, TinyEmbedding(), extractor, config).save(config)
    pipeline = ResumeJobPipeline(config, TinyEmbedding())
    file = pdf_bytes(
        "Programming skills: Python, Pandas, SQL. Developed a machine learning model."
    )
    match = pipeline.match_pdf(file, "Required skills: Python, SQL")
    assert match.coverage == 100
    assert len(pipeline.recommend_pdf(file)) == 5
    assert pipeline.bundle() is pipeline.bundle()
    assert pipeline.statistics()["jobs"] == 24
