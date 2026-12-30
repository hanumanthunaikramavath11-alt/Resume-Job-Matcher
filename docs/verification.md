# Verification report

**OCR update:** The follow-up automated suite passed **57 tests** and the
actual Gradio API smoke test using an image-only resume and the existing
250-job FAISS index passed. See [OCR upgrade verification](ocr_upgrade.md).
The report below records the original release verification.

Date: 2026-12-30. Executed in the Linux development environment with
Python 3.12.16, CPU-only PyTorch 2.16.0+cpu, Sentence Transformers 5.7.0,
Transformers 4.57.6, FAISS CPU 1.16.1, RapidFuzz 3.14.7 and Gradio 5.50.0.
The exact dependency versions and model snapshot are also recorded in the
evaluation metadata. Platform and latency are not the user's laptop.

## Automated tests

Command (model already downloaded):

```bash
RJM_RUN_REAL_MODEL=1 RJM_OFFLINE=true python -m pytest -v
```

Observed result: **47 passed, 1 warning**. A separate clean staging copy containing only the distributable files ran the default suite: **46 passed, 1 skipped, 1 warning** (the real-model test intentionally skipped without opt-in). The warning is PyPDF2 upstream
deprecation; PyPDF2 is retained to meet the specified technology stack.
Unit tests do not require external downloads, and the real-model integration
is opt-in. The integration test uses an actual synthetic PDF, the pretrained
MiniLM model, long-document chunking, in-memory inference, actual FAISS
persistence and recommendation results. The full test transcript is in `test_results.txt`. Unit and controlled integration
tests also cover parser fallback, empty/corrupt PDF, symbol preservation,
skill aliases/fuzzy/short-context handling, cosine math, CSV integrity,
index corruption/staleness, filtering and ranking.

## Real Kaggle verification

Retrieved the Kaggle source archive from the documented dataset
`arshkon/linkedin-job-postings` and confirmed `postings.csv` exists.
Archive SHA-256:
`4890ecccfdbd6b7ec0e57af6012cae2e960ba74c10702f5957be365469acc7a4`.
The dataset is not redistributed in this repository.

Using RJM_DATASET_LIMIT=250, ran the dataset preparation and index build
commands on the first 250 valid unique records. Actual sample statistics:

| Property | Value |
|---|---:|
| Indexed jobs | 250 |
| Unique nonempty company names | 205 |
| Unique nonempty locations | 179 |
| Document embedding dimensions | 384 |
| FAISS binary bytes | 384,045 |
| Taxonomy canonical skills | 123 |

The final build logged successful encoding of 128 and 122 documents,
with 41.45 s combined stage time (including initial model load within the
first encode). The unchanged follow-up build command reported
"Reusing 250 indexed jobs". These numbers are development-environment
observations, not a promised laptop performance target. The sample is
the first 250 valid records, not a stratified sample or full dataset.

## Application verification

Started the Gradio application on localhost and confirmed HTTP success.
Used the actual running Gradio API to upload a ReportLab PDF containing a
fictional engineering profile and analyze a job with Python, SQL, Docker
as required and AWS as preferred. Observed Python and SQL matched, Docker
missing, AWS preferred, and the completed match output. Requested jobs from
the real 250-record index; five actual recommendations were returned.
A deliberately impossible location filter returned zero results. This
exercises Gradio upload, callback, model load/reuse, FAISS load, weighted
ranking and empty-filter handling. Repeated with the final runnable script
`python scripts/smoke_app.py --url http://127.0.0.1:7863 --expected-jobs 250`:
all four checks passed, including the dataset statistics and both plots.
See `smoke_results.txt`. The fictional fixture CLI was also run independently:
24 jobs prepared, 24 indexed, and the follow-up build reused the index.

A browser-rendered screenshot was attempted, but this environment lacked a working Chromium binary and the browser download endpoint was blocked. No screenshot is included or claimed. HTTP and actual Gradio callback tests succeeded; visual browser verification remains a local follow-up.

## Evaluation

The actual 3-method run completed on 24 synthetic postings and 12 manually
specified fictional profile judgements. All metrics and generated visualization
are saved in `docs/evaluation_results/`. The final model revision is pinned,
and corpus/judgment hashes are recorded. The proposed method's NDCG@5 was
0.9572 compared with 0.9419 for semantic cosine and 0.9267 for TF-IDF.
Precision/recall for proposed and semantic baseline are identical on this
fixture. No real-world relevance or generalized superiority claim is made.

## Final checklist

- [x] Source modules, configurable settings and taxonomy
- [x] PDF parsing and meaningful errors
- [x] CPU MiniLM with chunking and normalization
- [x] FAISS exact search, manifest checks, metadata mapping, index reuse
- [x] Weighted scoring, skill-gap analysis and filtered recommendations
- [x] Real Kaggle ingestion and capped index build
- [x] Gradio starts, actual upload and both user workflows exercised via API
- [x] 47 automated tests pass, including actual pretrained model test
- [x] Actual labelled-fixture experiment, per-query and aggregate metrics
- [x] README, math, architecture, setup, interview Q&A, portfolio material
- [x] Dataset, model weights, generated index, private resumes and environment ignored
- [ ] Native Windows smoke test and user laptop performance (not run here)
- [ ] Full 124k+ posting build (not run; capped CPU development sample verified)
- [ ] Independently judged real-world evaluation (future work)
- [ ] GitHub remote push (intentionally not performed)

No fabricated screenshots, metrics, Git history or private candidate data
are included.
