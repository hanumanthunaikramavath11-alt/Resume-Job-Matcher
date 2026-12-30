# Technical interview preparation

Use these to understand the code, not to memorize unsupported claims.

## NLP and embeddings

1. **What is an embedding?** A learned numerical vector representing a token,
   sentence or document. Similar concepts often occupy nearby directions.
2. **Word vs sentence embeddings?** Word vectors represent lexical items;
   contextual token vectors vary with surrounding text. Sentence embeddings
   aggregate contextual meaning into a fixed-size vector.
3. **How do transformers differ from TF-IDF?** Self-attention models contextual
   token interactions; TF-IDF uses corpus term frequency and sparse overlap.
4. **Why Sentence Transformers?** MiniLM offers efficient CPU sentence-level
   384-d embeddings optimized for similarity, unlike raw arbitrary token outputs.
5. **What is tokenization?** Mapping strings into model vocabulary subwords and
   numeric IDs, with special tokens for boundaries.
6. **Why chunk?** The model has a finite context window; exceeding it may silently
   truncate the description. We use bounded overlapping windows and verify
   retokenized lengths.
7. **How are chunks aggregated?** Weighted sum of individually normalized vectors,
   weighting by new tokens, followed by L2 normalization. Overlap preserves
   context but does not perfectly remove duplicate semantics.
8. **Why no stopword removal or stemming?** Contextual meaning depends on original
   sentence structure; stripping negation or technical symbols can alter meaning.
9. **Why use two text strategies?** Semantics preserves natural sentences; skill
   recognition needs case-folded aliases and contextual case checks.
10. **Why choose this model?** Compact CPU inference fits a laptop better than
    larger models. It is English-oriented and can miss domain-specific meaning.

## Similarity and scoring

11. **What is cosine similarity?** Dot product divided by magnitudes, measuring
    orientation in [-1,1]. Normalize each embedding for efficient IP search.
12. **Why not Euclidean distance?** Magnitudes affect raw Euclidean distance,
    while cosine captures orientation. For unit vectors squared Euclidean
    distance equals 2-2cos, so their rankings are equivalent.
13. **What if one vector is zero?** The mathematical cosine is undefined; the
    helper returns zero; indexing rejects zero/non-finite vectors.
14. **How is TF-IDF computed?** Terms receive sublinear frequency weights and
    higher inverse-document-frequency weights if rare; vectors are L2-normalized.
15. **How is the final score computed?** Clamp cosine to [0,1], scale to 100,
    combine with target skill coverage at 70/30. If target is empty, use semantic
    score alone and mark coverage N/A.
16. **Why 70/30?** Initial heuristic balancing semantic context and explainable
    skills. It is not calibrated; tune only on separate validation data.
17. **Does 80% mean 80% chance of hiring?** No, it is textual compatibility.
    It does not estimate admission probabilities or candidate competence.

## FAISS and scaling

18. **What is FAISS?** A library implementing efficient similarity search over
    dense vectors; here a CPU exact flat inner-product index.
19. **What is IndexFlatIP?** Stores all dense vectors and computes inner products
    without approximation or training. Larger score means closer direction.
20. **Why normalize?** Inner product equals cosine for unit vectors. Otherwise
    vector magnitude biases the ordering.
21. **How is vector ID mapped?** Position equals metadata row order; manifest
    verifies checksums, count, dimension and settings.
22. **What is exact-search complexity?** O(Nd) for brute-force comparisons, plus
    top-k selection. Vector storage is 4Nd bytes for float32.
23. **How would you scale to one million jobs?** ~1.54 GB for vectors alone.
    Use IVF/HNSW/PQ, batching, partitioned metadata and incremental refresh;
    benchmark recall and latency against exact search.
24. **Why retrieve 50 and return five?** Candidate generation improves cost of
    skill reranking, which can promote a slightly less semantic match. A
    relevant job outside the retrieved set may be missed.
25. **How do filters avoid missing candidates?** Exact full-index search for
    filtered requests, select eligible IDs before limiting semantic candidates.
26. **When is the index rebuilt?** The build CLI compares a manifest containing
    identity/settings and dataset/taxonomy digests; mismatch triggers a rebuild.
    The app asks for rebuild rather than doing expensive inference on request.

## Skill extraction

27. **What is fuzzy matching?** Approximate string comparison, not semantic
    matching. RapidFuzz ratio provides normalized edit-like similarity.
28. **How prevent false positives?** Longest-first boundary regex avoids Java
    inside JavaScript and C inside C++; short words use case/context checks.
    Fuzzy is restricted to long technology tokens, threshold 92 by default.
29. **How are aliases handled?** JSON maps a canonical name to alternative
    spellings/abbreviations; a set removes duplicates.
30. **Required vs preferred?** Explicit headings/markers determine categories.
    If no required skills are clear, unclassified mentions are labelled as
    targets, not claimed as mandatory. Preferred are informational.
31. **How handle negation?** Basic line-level suppression detects some phrases
    such as "no experience with". It is conservative but imperfect. Future NER
    and dependency-based context could help.
32. **How improve extraction?** Annotated skill spans, contextual entity models,
    better alias testing, support for multiword typos, proficiency and negation.

## Evaluation

33. **What is Precision@K?** Number of relevant results in first K divided by K.
34. **Recall@K?** Retrieved relevant jobs divided by total judged relevant jobs.
35. **MRR?** Average reciprocal first relevant rank. Here truncated at K.
36. **NDCG?** Graded discounted gain normalized by the ideal ranking. It
    rewards ranking more relevant jobs near the top.
37. **Fair baseline comparison?** Same corpus/title-description, same query
    profiles, labels and K. Fit TF-IDF on jobs; MiniLM frozen; weight unchanged.
38. **Can we conclude superiority?** No. Small synthetic labels, no independent
    raters, full retrieval of all fixture jobs. Results show behavior, not
    externally validated performance.
39. **How measure latency?** Use perf_counter, separate initial loading,
    query encoding, indexing/build and reranking; RSS is measured at boundaries.
40. **How build a stronger evaluation?** Label real postings against diverse
    anonymized profiles independently, use stratification and a held-out set,
    measure inter-rater agreement, confidence intervals and bias.

## Software engineering and responsibility

41. **Why modular?** PDF, skill taxonomy, model, scoring, CSV and index modules
    can be tested/changed independently. Pipeline assembles them for the UI.
42. **How is inference optimized?** CPU threads, batched chunks, model reuse,
    persistent normalized vectors and cached job skills.
43. **How handle missing/corrupt files?** Domain-specific errors, parser
    fallback, CSV schema validation and manifest/hash checks. UI returns
    a safe explanation; logs only operation/error type.
44. **Why two PDF parsers?** Different text extraction engines may recover
    differently encoded PDFs. If native text is insufficient, the parser renders deficient visual pages and invokes local Tesseract OCR with bounded size and time. Native text takes precedence when more complete.
45. **How protect privacy?** Local CPU inference, no share link, no resume
    database, private expiring upload cache, contact stripping and no text logs.
    Residual proxy bias and names may remain.
46. **What changes for production?** Authentication, secure upload scanning,
    retention enforcement, deployment observability, rate limits, evaluation
    with consent, model/version tracking and independent fairness audit.
47. **What are key challenges?** Long text context limits, ambiguous skill names,
    job relevance judgments, stale file consistency, preference classification
    and retrieval filtering.
48. **What are limitations?** OCR can misread complex layouts or poor scans; no proficiency/experience calibration,
    English-biased taxonomy, historical postings, exact search memory/time,
    no evidence of hiring outcomes.

See `architecture.md` for the implementation-level walkthrough and
`evaluation.md` for the experiment design.
