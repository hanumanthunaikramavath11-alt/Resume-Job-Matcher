# Evaluation protocol

The bundled corpus in `tests/fixtures/jobs.csv` is **24 fictional job postings**
written for functional and retrieval testing. It is not scraped, downloaded,
or presented as a sample of LinkedIn. Each profile in `judgments.json` includes
a short synthetic resume and an explicit relevance mapping: 2 = direct fit,
1 = adjacent/partially relevant, 0 = irrelevant/unlabelled. Twelve profiles
cover tabular ML, RAG/retrieval, CV, C++ systems, backend, data engineering,
DevOps, frontend, NLP, analytics, databases and a nontechnical role. The
labels were authored for this project and have not been independently reviewed.

An actual Kaggle archive is used separately for ingestion and application
verification, not for the labelled retrieval metrics.

## Protocol

Use identical jobs, query profiles, labels and K (default 5) for all methods.
No training on the labels and no weight tuning on these results. Fit TF-IDF
(unigram+bigram, sublinear TF, L2 normalization) on job title+description only.
Use cosine over TF-IDF for baseline 1. Generate normalized MiniLM document
vectors for baseline 2, rank by exact cosine over the full corpus. Use the
same vectors for FAISS exact IP candidate retrieval and skill reranking for
the proposed method. With 24 jobs and default retrieve-k=50, all 24 jobs reach
reranking. This tests reranking, **not approximate search quality at scale**.

All metrics average across profiles. Precision@K = number of relevant results
in top K divided by K. Recall@K = relevant retrieved / all relevant jobs. MRR
is computed over the first K ranks (reciprocal of the first relevant rank,
zero if absent). NDCG@K uses graded gain (2^grade - 1) and log2(rank + 1)
discount, divided by ideal discounted cumulative gain. Any positive grade is
relevant for precision, recall and MRR.

## Reproduce

```bash
python scripts/evaluate.py
```

Outputs: `docs/evaluation_results/metrics.csv`, `per_query.csv`,
`run_metadata.json`, `comparison.png`. Pass `--output path` to retain a
separate run. Use `--baseline-only` solely when model access is unavailable;
its output will not contain semantic or reranking metrics. For a real
judged corpus, pass `--jobs` and `--judgments` pointing to compatible files
and record their provenance. The result metadata records job and judgment CSV/JSON fingerprints.

Timings use perf_counter. Job encoding is measured separately from model
startup. Per-query embedding excludes startup, and ranking latencies exclude
query encoding. Weighted reranking latency includes extraction of query skills
and FAISS search. Process RSS is a point-in-time measurement (not peak and
not exclusively model RAM). The serialized FAISS index size excludes metadata
and model weights. Latencies are hardware, library version, corpus-size and
warmup dependent.

## Interpretation

See README and the generated CSV for measured results. This fixture is small,
deliberately domain-themed, and built alongside the implementation. It is not
an independent test population; lexical and taxonomy overlap may favor
the approaches differently. No statistical significance or hiring performance
claim follows. The appropriate next experiment is a larger held-out set of
genuine postings plus independently rated anonymized/synthetic profiles,
stratified by domain, seniority and location, with inter-rater agreement.
