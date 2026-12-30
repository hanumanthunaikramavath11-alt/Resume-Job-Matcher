# Resume–Job Matching & Recommendation System

[![Automated Tests](https://github.com/hanumanthunaikramavath11-alt/Resume-Job-Matcher/actions/workflows/tests.yml/badge.svg)](https://github.com/hanumanthunaikramavath11-alt/Resume-Job-Matcher/actions/workflows/tests.yml)

A local CPU NLP application that compares a PDF resume with a job description
and recommends relevant postings. It combines Sentence Transformers for semantic
similarity, a canonical technical skills taxonomy for gap analysis, and FAISS
for vector retrieval followed by weighted reranking.

**Problem:** keyword-only matching misses related terminology; pure semantic
ranking can overlook explicit technical requirements. This project combines
both approaches and exposes the detected matches and gaps to the candidate.
It is not an ATS or a predictor of hiring outcomes.

## Features

- Multi-page PDF extraction: PyPDF2 and pdfplumber, with automatic local
  Tesseract OCR for scanned or otherwise unreadable visual pages.
- Symbol-preserving preprocessing and contact redaction.
- JSON technical taxonomy, exact/alias/customizable fuzzy matching and
  explicit required/preferred skill handling.
- Token-budget-aware overlapping MiniLM chunks, batched CPU inference and
  normalized document vectors.
- Match score, semantic score, skill coverage, missing and additional skills.
- Persistent FAISS IndexFlatIP with integrity checks and job metadata.
- Top-five weighted job recommendations; optional title, location,
  experience and job-type filters.
- Four-tab Gradio UI, dataset statistics, evaluation and automated tests.

## Architecture

```mermaid
flowchart TD
    A[PDF resume] --> B[PDF parser]
    B --> X{Usable page text?}
    X -->|Yes| C[Text preprocessing]
    X -->|No: visual content| Y[Local Tesseract OCR]
    Y --> C
    C --> D[Resume skill set]
    C --> E[MiniLM chunk embeddings]
    F[Job description] --> G[Text preprocessing]
    G --> H[Job skill set]
    G --> I[MiniLM chunk embeddings]
    E --> J[Cosine similarity]
    I --> J
    D --> K[Skill gap analysis]
    H --> K
    J --> L[Weighted score]
    K --> L
    M[Kaggle postings CSV] --> N[Clean and deduplicate]
    N --> O[Batch job embeddings]
    N --> Q[Cached skill metadata]
    O --> P[Persistent FAISS IndexFlatIP]
    E --> R[Vector search and eligible filters]
    P --> R
    R --> S[Candidate jobs]
    Q --> T[Weighted reranking]
    S --> T
    D --> T
    T --> U[Top 5 recommendations]
    L --> V[Gradio interface]
    U --> V
```

Stack: Python 3.11/3.12, Sentence Transformers (all-MiniLM-L6-v2), RapidFuzz,
FAISS CPU, PyPDF2, pdfplumber, Tesseract OCR, Pandas, NumPy, scikit-learn, Gradio, Matplotlib,
Seaborn and Pytest. ReportLab is used for synthetic PDF tests; psutil for RSS.

## Quick start (WSL Ubuntu recommended)

Open the extracted project folder in WSL. Run all commands from this directory,
not the surrounding ZIP extraction folder.

```bash
cd resume_job_matcher
python3 --version              # Python 3.11 or 3.12
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -v
```

If Ubuntu reports that venv is missing, install the venv package for your
Python version (e.g. `sudo apt install python3-venv`). Use Python 3.11 or 3.12,
not an unspecified newer system Python. PyTorch is installed from the CPU
wheel index first to avoid downloading unnecessary GPU runtimes.

For scanned PDFs, install the separately distributed local OCR engine (no new
Python dependency is required):

```bash
sudo apt update
sudo apt install -y tesseract-ocr tesseract-ocr-eng
tesseract --version
```

The engine is optional for readable text PDFs. With it installed, scanned-page
OCR is automatic in both application tabs. Native Windows users need to
install Tesseract with its English language data and add the executable to PATH;
native Windows OCR was not tested here.

**Windows PowerShell (native Python 3.12):**

```powershell
cd resume_job_matcher
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -v
```

If activating a venv is blocked by PowerShell policy, use
`.\.venv\Scripts\python.exe` in place of `python` without changing a system
policy. Native Windows has not been run-tested; WSL is the verified-style
Linux workflow and is recommended if native FAISS/PyTorch wheels cause issues.

### Option A: immediate fictional demo

No Kaggle archive is needed. The public model is downloaded once (~90 MB)
and cached under models/. Internet is needed for first install/model download.

```bash
python scripts/prepare_dataset.py --fixture
python scripts/build_index.py
python app.py
```

Open **http://127.0.0.1:7860** in your Windows browser. The dataset tab
explicitly identifies the fixture as synthetic. This mode is for testing and
learning, not live job searching.

### Option B: real historical LinkedIn dataset

Source: [LinkedIn Job Postings (2023–2024), Arsh Koneru and collaborator,
Kaggle version 9200871](https://www.kaggle.com/dsv/9200871).
[Kaggle dataset page](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings).
The publisher describes over 124,000 historical postings and lists a
CC BY-SA 4.0 license. The retrieved archive contains `postings.csv` (about
517 MB uncompressed), company and job metadata files. These jobs may be
expired. The MIT license below applies to code, not the Kaggle data or
model weights.

1. Open the Kaggle page and click Download (sign in/accept conditions if asked).
2. Extract the archive. Place the original **postings.csv** in `data/raw/`
   (not the separate jobs/skills or company CSV). The alternative filename
   `job_postings.csv` is accepted if provided by an earlier version.
3. Prepare and index the dataset, then launch:

```bash
python scripts/prepare_dataset.py
python scripts/build_index.py
python app.py
```

Optional Kaggle CLI, installed separately: after configuring Kaggle credentials,
`kaggle datasets download -d arshkon/linkedin-job-postings -p data/raw --unzip`.
Do not commit your API token or dataset. No LinkedIn scraping is performed.

The project defaults to **2,000 valid distinct jobs** to limit CPU development
cost; choose a smaller sample for the first real run.

```bash
export RJM_DATASET_LIMIT=250
python scripts/prepare_dataset.py
python scripts/build_index.py
python app.py
```

PowerShell equivalent: `$env:RJM_DATASET_LIMIT="250"`.
Set the same environment variable for preparation, build and launch.
Use 0 to remove the limit. Increase incrementally; full dataset embedding
can take considerable time, RAM and disk. Build and app use the processed CSV,
not the raw CSV; their index must correspond to the same dataset/configuration.
Running build again with unchanged inputs reuses the saved index; use
`python scripts/build_index.py --force` to explicitly rebuild. Restart the
app after a rebuild. Once downloaded, `RJM_OFFLINE=true` enables local-only
model loading.

For another CSV, required fields are ID, title and description. Standard
Kaggle aliases are recognized, including company_name, formatted_work_type,
formatted_experience_level, application_url and job_posting_url. Optional
fields may be absent. Use `--input path/to/jobs.csv --source "Description of source"`
and `--mapping mapping.json`. Map canonical keys to actual CSV columns, e.g.

```json
{"job_id":"posting_id","title":"role","description":"body","company":"employer"}
```

Optional canonical fields: company, location, experience, job_type, salary,
url, source. The default Kaggle location and original application link are
preserved when supplied. Missing metadata is not invented.

## Usage

**Matching:** Upload a text-based or scanned PDF (Tesseract required for scanned pages). Paste the job description. Click Analyze
match. The output gives overall and component scores, inferred target skills,
matched/missing/additional and preferred skills. Review the gap suggestions.
For a fictional example, paste:

```text
Required skills:
Python, SQL, Docker
Preferred skills:
AWS
```

**Recommendations:** Upload the same PDF. Enter optional filters (case-insensitive
substring, all filters ANDed). Click Recommend jobs. Expand a job description
and open its original link if available.

**Dataset Information:** Shows the actual indexed dataset size, companies,
locations, common titles and requested skills detected by the taxonomy. If no
index is present, statistics use the processed CSV. **About** describes the
weights, privacy, and limitations. Match analysis works without a job index;
recommendations require preparation and build.

## Matching methodology

For resume vector A and job vector B:

```math
\cos(A,B)=\frac{A\cdot B}{\|A\|_2\|B\|_2}
```

MiniLM creates 384-dimensional embeddings. Use tokenizer offsets to split long
inputs into up to 220 content tokens with 40-token overlap, fitting the model
token limit and preferring sentence boundaries. Normalize chunk embeddings,
weight each by newly covered tokens, sum and normalize again. For unit vectors,
FAISS inner product equals cosine. Display semantic score as
`S = 100 * clip(cosine, 0, 1)`.

```math
C=100\times\frac{|S_r\cap S_j|}{|S_j|}
```

S_r = extracted candidate skills; S_j = detected job target skills. Explicit
required skills are used when detected; otherwise unclassified mentions are
labelled as targets. Preferred skills are reported separately.

```math
M=0.7S+0.3C
```

If no target skills can be extracted, C is N/A and M=S. The weights are initial,
configurable heuristics, not hiring probability or measured skill proficiency.
FAISS retrieves up to 50 semantically similar eligible jobs, then reranks them
by M and returns five (or fewer if available). Filters are applied before
candidate truncation.

## Configuration

Set the environment variable name (all `RJM_` prefixes); relative paths
resolve from the project root. See `utils/config.py` for all defaults.

| Variable | Default |
|---|---|
| RJM_MODEL_NAME | sentence-transformers/all-MiniLM-L6-v2 |
| RJM_MODEL_REVISION | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |
| RJM_MODEL_CACHE | models/ |
| RJM_RAW_PATH | data/raw/postings.csv |
| RJM_DATASET_PATH | data/processed/jobs.csv |
| RJM_INDEX_DIR | indexes/ (jobs.faiss, jobs.json, manifest.json) |
| RJM_TAXONOMY_PATH | data/skills_taxonomy.json |
| RJM_DATASET_LIMIT | 2000 (0 = all) |
| RJM_BATCH_SIZE | 32 |
| RJM_CHUNK_SIZE / RJM_CHUNK_OVERLAP | 220 / 40 |
| RJM_SEMANTIC_WEIGHT / RJM_SKILL_WEIGHT | 0.7 / 0.3 |
| RJM_FUZZY_THRESHOLD | 92 |
| RJM_RETRIEVE_K / RJM_TOP_K | 50 / 5 |
| RJM_THREADS | 4 |
| RJM_OFFLINE | false |
| RJM_HOST / RJM_PORT | 127.0.0.1 / 7860 |
| RJM_MAX_PDF_MB / RJM_MAX_PDF_PAGES | 10 / 30 |
| RJM_MAX_TEXT_CHARS | 150000 |
| RJM_OCR_ENABLED | true |
| RJM_OCR_LANGUAGE | eng |
| RJM_OCR_DPI | 250 (100–300; raster capped) |
| RJM_OCR_TIMEOUT_SECONDS | 90 (overall OCR budget; max 30 s per Tesseract call) |
| RJM_OCR_MAX_PAGES | 10 (OCR pages, not total PDF pages) |

For a different model, set RJM_MODEL_NAME and the corresponding revision,
or set RJM_MODEL_REVISION to an empty string (less reproducible). Rebuild
the index on embedding settings/model/taxonomy/data changes. Weights need
not rebuild the index. Do not treat the local server as an authenticated
production service.

## Evaluation and test results

```bash
python scripts/evaluate.py
python -m pytest -v

# Actual pretrained-model integration (downloads if not cached):
RJM_RUN_REAL_MODEL=1 python -m pytest -v
```

On PowerShell: `$env:RJM_RUN_REAL_MODEL="1"; python -m pytest -v`.
With the app running, reproduce the upload/callback check in a second terminal:

```bash
python scripts/smoke_app.py --expected-jobs 250   # use your actual indexed count
# Image-only resume exercises the actual OCR fallback (requires Tesseract).
python scripts/smoke_app.py --scanned --expected-jobs 250
```

The default suite uses test doubles for unit/integration tests where appropriate,
and skips the optional actual-model test. The optional test covers PDF upload,
real 384-dimensional vectors, long text, persistence and ranking.

The evaluation compares TF-IDF cosine, MiniLM cosine, and MiniLM + FAISS +
skill reranking on the **same 24 fictional postings and 12 manually specified
synthetic profile relevance judgments**. None are real hiring outcomes.
All three methods were executed with the actual pinned MiniLM model.

| Method | Precision@5 | Recall@5 | MRR@5 | NDCG@5 | Mean query encoding (ms) | Mean ranking (ms) |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + cosine | 0.5000 | 0.8681 | 1.0000 | 0.9267 | 0.502 | 0.184 |
| Sentence Transformer + cosine | 0.5167 | 0.8889 | 1.0000 | 0.9419 | 26.686 | 0.095 |
| FAISS + weighted reranking | 0.5167 | 0.8889 | 1.0000 | 0.9572 | 26.686 | 1.151 |

CPU run: model load 8.83 s; 24 job embeddings 0.216 s; index 36,909 bytes; process RSS after indexing 608.7 MiB. Timing is environment-specific. Weighted reranking increased NDCG@5 from 0.9419 to 0.9572 over pure semantic scoring, with identical precision, recall and MRR on this fixture.

![Comparison of retrieval methods on synthetic evaluation profiles](docs/evaluation_results/comparison.png)

The results are a controlled demonstration, not a validated claim of
superiority on real-world jobs. There are no independently judged profiles,
and 50 candidate retrieval covers the entire 24-job corpus. See
[protocol](docs/evaluation.md), [per-query results](docs/evaluation_results/per_query.csv),
[run details](docs/evaluation_results/run_metadata.json) and
[verification report](docs/verification.md). The real Kaggle dataset is
used separately for ingestion/index/UI verification.

## Repository structure

```text
resume_job_matcher/
  app/                  embedding, scoring, index, recommender, Gradio
  utils/                config, PDF, text, skill extraction, logging
  data/                 taxonomy, ignored raw/processed CSV directories
  models/               ignored downloaded model cache
  indexes/              ignored FAISS artifacts
  scripts/              prepare_dataset, build_index, evaluate, smoke_app
  tests/                unit and integration tests, fictional fixtures
  docs/                 architecture, evaluation, interview, verification
  app.py                application entry point
  requirements.txt      direct dependencies
  README.md / LICENSE
```

## Scanned PDF support

The parser keeps native text where available. Deficient visual pages are
rendered one at a time; Tesseract receives PNG bytes over stdin and returns
text over stdout. Images and OCR output are handled locally, without creating
a separate persistent OCR PDF. The existing Gradio upload-cache policy still
applies. Blank or unreadable documents generate actionable errors. OCR accuracy
depends on resolution, orientation and language; inspect the skill results.
Very short text-only pages stay native. Existing job vectors and index files
do not need to be rebuilt solely because OCR was added.

[OCR upgrade and verification](docs/ocr_upgrade.md)

## Limitations / future work

- OCR can misread small text, technical symbols, or unusual layouts; richer layout extraction and multilingual models remain future improvements.
- Contextual skill NER, proficiency evidence, stronger negation handling.
- Cross-encoder/hybrid retrieval, experience and education matching, more
  detailed explanations, learning recommendations.
- Real labelled holdout evaluation, fairness review and feedback.
- FastAPI/Docker/Hugging Face Spaces and scalable vector storage when needed.
- Historic jobs may be closed; links are not checked live. Do not infer suitability
  solely from a score. Names and other demographic proxies can remain even
  after basic redaction; pretrained language models may encode bias.
- The application processes data locally and does not keep a resume database.
  Temporary uploads are periodically expired and cleaned on normal shutdown;
  abnormal shutdown may leave temporary files. Do not put private resumes in Git.

[Architecture and mathematics](docs/architecture.md) ·
[Interview Q&A](docs/interview_questions.md) ·
[Resume and interview pitch](docs/portfolio.md)

## GitHub setup

After reviewing the implementation and actual results, initialize a new repo
or use the ZIP's project folder (no fabricated development history).

```bash
git init
git add .
git status
git commit -m "Implement local resume job matching and recommendation system"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/resume-job-matcher.git
git push -u origin main
```

Create the empty GitHub repository first and substitute your URL. Inspect
`git status` before committing; datasets, model weights, indexes, logs,
private PDFs, and virtual environments are ignored. No remote push has been
performed here.

## License

MIT for project code. Kaggle dataset and pretrained model have separate
licenses; download them from their original sources and comply with their terms.

## Application Screenshots

### Resume–Job Matching
![Resume Matching](docs/screenshots/01-matching.png)

### Job Recommendations
![Job Recommendations](docs/screenshots/02-recommendations.png)

### Dataset Information
![Dataset Information](docs/screenshots/03-dataset.png)

### Automatic OCR
![Scanned Resume Matching](docs/screenshots/04-ocr.png)

