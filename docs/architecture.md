# Architecture and engineering decisions

## Module responsibilities

| Module | Responsibility |
|---|---|
| `utils/config.py` | Validates environment-based project settings; paths are relative to the repository |
| `utils/pdf_parser.py` | Bytes/path input, per-page native text extraction, local OCR fallback, limits and errors |
| `utils/ocr.py` | Local PDF page rasterization and bounded Tesseract subprocess using in-memory PNG bytes |
| `utils/text_cleaner.py` | Unicode NFKC, whitespace, HTML, contact stripping; no stemming or stopword removal |
| `utils/skill_extractor.py` | JSON aliases, boundary-aware patterns, conservative fuzzy fallback, requirement blocks |
| `app/embedding_pipeline.py` | Lazy CPU model, overlapping token windows, batching, normalized document vectors |
| `app/similarity_engine.py` | Cosine and weighted scoring, skill-set comparison and advice |
| `app/job_database.py` | Chunked CSV validation, mapping, duplicate removal, statistics |
| `app/faiss_index.py` | Exact inner-product search; persistence, checksums, mismatch detection |
| `app/job_recommender.py` | Precompute job skill sets, build vectors, eligible filtering, reranking |
| `app/pipeline.py` | Shared model/index and orchestration |
| `app/gradio_app.py` | Four tabs, progress/errors, metadata filters, charts, safe HTML rendering |
| `scripts/` | Repeatable data preparation, build/reuse, evaluation |

## Resume ingestion and OCR

PyPDF2 is the fast path. If a page has fewer than 40 alphanumeric
characters, pdfplumber tries another native extraction. Deficient visual
pages then use local Tesseract OCR, with native text retained if it is more
complete. Blank and short text-only pages are not unnecessarily rasterized.
The parser preserves page order and does not concatenate duplicate native
and OCR text for the same page. A successful OCR result goes through exactly
the same preprocessing, matching and recommendation pipeline as native text.

OCR defaults to English, 250 DPI, at most 10 OCR pages, a 90-second total
OCR budget and a 30-second limit per Tesseract invocation. Rendering is
bounded to 12 million pixels and a 5000-pixel side; oversized pages are
downscaled or rejected. A missing engine, disabled OCR, language failure or
timeout is surfaced as a user-facing error. The recognizer runs with no shell
and receives an in-memory PNG; stderr and extracted text are not logged.
OCR does not use any paid or remote API. Configure the language using
`RJM_OCR_LANGUAGE`; required Tesseract language packs must be installed.
An adequate but inaccurate native text layer is not automatically replaced,
and poor scan quality can still lead to missing or misspelled skills.

## Online vs offline

The offline pipeline reads only selected CSV fields in chunks of 2,000. Rows
with empty ID, title or description are skipped. Duplicate IDs and duplicate
(title, company, location, description) records are removed. The first N valid
unique jobs are kept; this is a deterministic development sample, not a
representative random sample. Cleaned data is saved separately. Salary is an
optional raw field, not used for scoring; no salary comparisons are inferred.

The build command enriches each posting with canonical target/preferred skills,
embeds its title and description, and adds normalized float32 vectors to an
exact FAISS IndexFlatIP. FAISS vector position corresponds to the row position
in jobs.json. Index data is the persisted embedding cache, not a separate
redundant NPY file. The manifest includes SHA-256 of the source CSV, taxonomy,
index binary and metadata; embedding model name and pinned revision; chunk
and fuzzy settings; row count and dimensions. Files are staged in a temporary
directory and manifest is replaced last. Incomplete bundles fail validation.
Build/rebuild is explicit; the app does not rebuild in a request. Restart the
app after rebuilding (in-memory index remains stable during the session).
Do not load index bundles from untrusted parties; checksums detect accidental
mismatch, not malicious coordinated replacement.

For each request, PDF bytes are read in memory, followed by cleaned text and
two separate representations: inferred skill sets and document-vector
embeddings. The model is not reloaded per request. Recommendation encodes the
resume once, then performs exact search, retrieves up to 50 candidates and
reranks by the same score used in one-job matching. The model and FAISS bundle
are lazy and reused. Metadata has precomputed skills; requests do not extract
skills from all jobs.

### Filtering

A case-insensitive substring filter is applied over fields containing data.
All conditions are ANDed. For a filtered request, exact search over every
vector returns the semantic ordering; eligible IDs are selected before
truncation to retrieve-k. This prevents a valid job below the global top-50
from being missed solely due to filtering. It does not guarantee the global
weighted optimum outside the top semantic candidates. For larger collections,
use metadata partitions or a candidate-generation method that supports filters.

## Embeddings and chunking

MiniLM outputs 384-dimensional dense vectors. Each coordinate is learned by
the encoder; coordinates need not have human-readable meanings. The tokenizer
determines token offsets on the original normalized document. Windows contain
at most 220 content tokens, or the model's maximum sequence length minus
special tokens if that is smaller. A 40-token overlap preserves boundary
context. Nearby sentence/line boundaries are preferred after 75% of the
window, and each substring is retokenized to verify it fits. No silent
truncation of long documents. Documents exceeding the explicit
150,000-character input limit raise an error.

Normalize individual chunk vectors; weight each by its number of newly covered
tokens (first chunk uses its full token count). Aggregate by weighted sum and
L2-normalize the result. Dividing by sum of weights before L2 normalization is
mathematically equivalent. Weighting reduces overcounting from overlap, but
does not precisely de-duplicate overlapping semantic information. Long text
can still dilute a relevant short passage; max/attention pooling or chunk-level
retrieval could help.

## Mathematics

For vectors A and B, the dot product is the sum of the products of corresponding
coordinates. L2 magnitude is the square root of the sum of squared coordinates.

```math
\cos(A,B) = \frac{A\cdot B}{\|A\|_2\|B\|_2}
```

Cosine ranges from -1 to 1. With normalized vectors, inner product equals
cosine. It measures orientation rather than absolute magnitude. Zero-vector
similarity returns 0; zero/non-finite embeddings are rejected before indexing.
The display score is S = 100 × max(0, min(1, cosine)). Orthogonality therefore
means 0, not 50; negative comparisons do not produce a positive match score.

```math
C=100\times\frac{|S_r\cap S_j|}{|S_j|}
```

S_r is the candidate's extracted set, S_j is the detected target set. Explicit
required skills are used when recognized; otherwise unclassified mentions are
used (labelled as such). Clearly preferred skills are tracked separately and
not penalized. If target is empty, coverage is not available, not zero or 100.

```math
M = 0.70 S + 0.30 C
```

When C is unavailable, M = S. Weights are initial heuristic preferences:
semantic matching catches paraphrases, skill matching makes gaps inspectable.
They are not calibrated probabilities or scientifically established constants.
Tuning should use separately labelled validation data, not the evaluation set.

## Skill extraction trade-offs

Exact alias patterns are sorted longest-first and guard against substrings in
words, language symbols and dotted tokens. Short/ambiguous names use case and
context checks. Fuzzy ratio (RapidFuzz) applies only to sufficiently long
single-token candidate technology names and requires a high threshold plus
similar token lengths. These rules reduce false positives but may miss variants.
Simple heading-based rules distinguish preferred/required when explicit; mixed
lines are conservatively unclassified. Negation handling is line-level, not
syntactic; extracted mentions are not demonstrated competence. A skill taxonomy
is language/domain-specific, and multilingual resumes may need further work.

## Complexity

For N jobs and d=384, flat IP vector storage is 4Nd bytes plus index header:
approximately 1.54 GB for a million jobs (decimal), excluding metadata. Search
is O(Nd), with top-k selection overhead, while reranking O(Ks) compares sets
of s skills for K candidates (ignoring sorting O(K log K)). Model inference
dominates small-corpus timing. Prepared CSV, metadata and model cache also
consume disk/memory. Dataset reading is chunked but unique IDs, returned
metadata and vectors are held in memory. Larger workloads need partitioning,
incremental builds, IVF/HNSW/PQ or a metadata-aware vector store.

## Responsible AI

This is a candidate-facing text-matching tool, not a hiring system. The
pipeline does not score explicit age, gender, caste, religion or ethnicity
fields. It removes labelled personal fields, telephone/email/URL patterns
and avoids PII logging. Names and contextual demographic proxies can remain
in free text; deterministic cleaning cannot guarantee anonymity or fairness.
MiniLM and historical postings may encode biases. The model download contacts
Hugging Face but resume inference is local. Gradio analytics/sharing are
disabled; bind to localhost by default. Uploads may occupy a private temporary
cache for up to roughly ten minutes (periodic expiry), cleaned on normal
shutdown. A force-kill may leave temporary files; never expose the dev
server with sensitive resumes to the public Internet. No persistent resume
database or external inference API is used.

## Extension roadmap (not implemented)

- Improve OCR accuracy for rotated pages, complex layouts and technical symbols.
- Transformer-based skill extraction and NER, negation and proficiency evidence.
- Cross-encoder reranking and hybrid lexical/semantic retrieval.
- Experience/education matching that uses job-relevant criteria without proxies.
- Attributed recommendation explanations and personalized learning roadmaps/resources.
- FastAPI backend, Docker and Hugging Face Spaces deployment (auth, privacy, quotas).
- Cloud vector storage and consent-based feedback evaluation.
