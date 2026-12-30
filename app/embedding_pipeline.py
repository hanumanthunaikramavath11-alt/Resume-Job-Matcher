import logging
import threading
import time

import numpy as np

from utils.config import ProjectError
from utils.text_cleaner import semantic_text

log = logging.getLogger(__name__)


def normalize_rows(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


class EmbeddingPipeline:
    """One lazy CPU model per application; aggregate overlapping token windows."""

    def __init__(self, config, model=None):
        self.config = config
        self._model = model
        self._lock = threading.RLock()

    def _get_model(self):
        with self._lock:
            if self._model is None:
                try:
                    import torch
                    from sentence_transformers import SentenceTransformer

                    torch.set_num_threads(self.config.threads)
                    model = SentenceTransformer(
                        self.config.model_name,
                        device="cpu",
                        revision=self.config.model_revision or None,
                        cache_folder=str(self.config.model_cache),
                        local_files_only=self.config.offline,
                        trust_remote_code=False,
                    )
                    log.info("CPU sentence transformer initialized")
                    self._model = model
                except Exception as exc:
                    log.error("Model initialization failed (%s)", type(exc).__name__)
                    raise ProjectError(
                        "Could not load the embedding model. Check internet "
                        "access for the first download, the configured model "
                        "name/revision and local cache."
                    ) from exc
            return self._model

    def token_windows(self, text):
        model = self._get_model()
        tokenizer = model.tokenizer
        special = tokenizer.num_special_tokens_to_add(pair=False)
        size = min(self.config.chunk_size, model.max_seq_length - special)
        overlap = self.config.chunk_overlap
        if size <= overlap:
            raise ProjectError(
                "Chunk overlap exceeds the effective model token budget."
            )
        # Fast tokenizer offsets preserve original words and punctuation instead of decoding
        # WordPiece fragments. Shrink windows at subword boundaries when needed.
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        offsets = encoded["offset_mapping"]
        count = len(offsets)
        if not count:
            raise ProjectError("Document has no usable tokens.")
        start = 0
        while start < count:
            end = min(start + size, count)
            # Prefer a nearby sentence/paragraph boundary; never drop tokens.
            if end < count:
                floor = max(start + overlap + 1, start + int(size * 0.75))
                for cut in range(end, floor - 1, -1):
                    boundary = text[offsets[cut - 1][1] : offsets[cut][0]]
                    last = text[offsets[cut - 1][0] : offsets[cut - 1][1]]
                    if "\n" in boundary or last in {".", "!", "?"}:
                        end = cut
                        break
            chunk = text[offsets[start][0] : offsets[end - 1][1]]
            # Retokenization at a word boundary can occasionally change token count.
            while (
                len(
                    tokenizer(
                        chunk, add_special_tokens=False, truncation=False, verbose=False
                    )["input_ids"]
                )
                > size
            ):
                end -= 1
                if end <= start:
                    raise ProjectError("Unable to fit document chunk in model budget.")
                chunk = text[offsets[start][0] : offsets[end - 1][1]]
            yield chunk, end - start if start == 0 else end - start - overlap
            if end == count:
                break
            start = max(start + 1, end - overlap)

    def encode(self, documents):
        if not documents:
            raise ProjectError("No documents to embed.")
        start_time = time.perf_counter()
        model = self._get_model()
        dimension = (
            model.get_embedding_dimension()
            if hasattr(model, "get_embedding_dimension")
            else model.get_sentence_embedding_dimension()
        )
        aggregated = np.zeros((len(documents), dimension), dtype=np.float32)
        chunks, owners, weights = [], [], []

        def flush():
            if not chunks:
                return
            with self._lock:
                embeddings = model.encode(
                    chunks,
                    batch_size=self.config.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            for owner, weight, embedding in zip(owners, weights, embeddings):
                aggregated[owner] += weight * embedding
            chunks.clear()
            owners.clear()
            weights.clear()

        for i, document in enumerate(documents):
            cleaned = semantic_text(document)
            if not cleaned:
                raise ProjectError("Document is empty after preprocessing.")
            if len(cleaned) > self.config.max_text_chars:
                raise ProjectError(
                    "Document exceeds configured text limit; shorten it."
                )
            for chunk, weight in self.token_windows(cleaned):
                chunks.append(chunk)
                owners.append(i)
                weights.append(max(1, weight))
                if len(chunks) >= self.config.batch_size:
                    flush()
        flush()
        if not np.isfinite(aggregated).all() or np.any(
            np.linalg.norm(aggregated, axis=1) == 0
        ):
            raise ProjectError("Model returned invalid document embeddings.")
        log.info(
            "Embedded %d documents in %.3f s",
            len(documents),
            time.perf_counter() - start_time,
        )
        return np.ascontiguousarray(normalize_rows(aggregated))

    def embed(self, document):
        return self.encode([document])[0]
