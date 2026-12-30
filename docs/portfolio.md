# Portfolio and interview presentation

## Project title

**Resume–Job Matcher | Semantic Retrieval & Skill-Gap Analysis**

Suggested resume bullets (use after running and understanding the project;
edit to reflect your own contribution rather than claiming work you did not do):

- Built a CPU-based resume matching and recommendation application using
  Python, Sentence Transformers (MiniLM), FAISS, RapidFuzz and Gradio,
  combining semantic relevance with interpretable technical skill coverage.
- Implemented token-aware overlapping document chunking, normalized embedding
  aggregation, batched inference and persistent FAISS exact-cosine retrieval
  with metadata integrity checks and weighted reranking.
- Developed PDF parsing with fallback, configurable JSON skill aliases,
  required/preferred skill inference and metadata-aware top-five recommendations.
- Benchmarked TF-IDF, sentence embeddings and weighted reranking using
  Precision@5, Recall@5, MRR@5 and NDCG@5 over 12 authored profiles and
  24 fictional postings; verified the pipeline with automated tests and
  a 250-job sample of the Kaggle LinkedIn postings dataset.

## 60-second interview introduction

"I worked on a local resume-to-job matching system to go beyond exact keyword
matching. It takes a PDF resume, extracts and cleans its text, and represents
the resume and job descriptions in two ways. MiniLM generates semantic vectors,
while a configurable technical taxonomy identifies skills and aliases. I use
overlapping token-aware windows so long documents are not silently truncated.
The score combines normalized cosine similarity and skill coverage, with
preferred skills separated when the description makes that clear. For job
recommendations I store normalized job vectors and metadata in FAISS, retrieve
a candidate set and rerank it by the weighted score. The Gradio interface
shows matching and skill gaps and supports optional job filters. I compared
TF-IDF, pure semantic similarity and the weighted approach using retrieval
metrics on a small synthetic labelled fixture, and separately verified
ingestion and retrieval on a real Kaggle sample. The system is CPU-only and
runs locally. Its score is a heuristic: it does not establish proficiency or
predict hiring outcomes."

## Explaining the system in an interview

1. **Problem:** keyword search misses paraphrases; pure vectors may overlook
   concrete requirements. A two-signal score is interpretable and practical.
2. **Data:** Kaggle 2023–2024 historical LinkedIn archive; prepare CSV fields,
   remove invalid and duplicate rows, cap valid rows. Controlled fictional
   profiles/jobs provide explicit relevance labels, not real hiring judgments.
3. **Architecture:** offline build (CSV→skills and embeddings→FAISS+metadata);
   online request (PDF→cleaned text→vector/skills→scoring or search→UI).
4. **Preprocessing:** normalize Unicode and whitespace; remove HTML, personal
   contact patterns and duplicate lines, retain C++, C#, .NET and punctuation.
5. **Skill extraction:** canonical aliases, longest-first regex with boundaries,
   short-token context, conservative RapidFuzz fallback; detect clearly
   required/preferred blocks. Cannot establish competency.
6. **Embedding:** 384 features from MiniLM, batched CPU windows of up to 220
   content tokens with overlap, weighted L2-normalized document aggregation.
7. **Scoring:** cosine scaled via clipping to positive [0,100], coverage as
   target intersection fraction, weighted 70/30 or semantic-only when no
   extracted target.
8. **Indexing:** exact IndexFlatIP, normalized vectors and row-order metadata.
   Checksum and signature validation prevent accidental stale/corrupt reuse.
9. **Ranking:** filter eligibility, retrieve up to 50 semantic candidates,
   rerank using target skills and score, return five. Filtered exact search
   covers the full index before limiting candidates.
10. **Evaluation:** compare same inputs and labels across three methods; report
    quality, latency and memory independently. Small authored dataset is
    illustrative, not evidence of hiring accuracy or large-scale performance.
11. **Challenges:** tokenizer length, ambiguous short skills, stale index
    artifacts, avoiding misleading coverage when no skills exist, and
    filtering correctly without excluding eligible jobs.
12. **Future:** larger independent labelled holdout, skill NER, improved OCR accuracy, hybrid/
    cross-encoder retrieval and deployment privacy/security.

For specifics, review `docs/architecture.md` and the actual test code. Prepare
to walk through at least one method in each core module without a script.
