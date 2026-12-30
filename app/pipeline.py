import faiss
import threading

from app.embedding_pipeline import EmbeddingPipeline
from app.faiss_index import FaissJobIndex
from app.job_database import dataset_stats, load_jobs
from app.job_recommender import JobRecommender
from app.similarity_engine import cosine_similarity, score_match
from utils.config import ProjectError
from utils.pdf_parser import extract_pdf
from utils.skill_extractor import SkillExtractor
from utils.text_cleaner import semantic_text


class ResumeJobPipeline:
    def __init__(self, config, embedding=None):
        self.config = config
        faiss.omp_set_num_threads(config.threads)
        self.extractor = SkillExtractor(config.taxonomy_path, config.fuzzy_threshold)
        self.embedding = embedding or EmbeddingPipeline(config)
        self._bundle = None
        self._lock = threading.Lock()

    def resume_text(self, file):
        text = semantic_text(
            extract_pdf(
                file,
                max_mb=self.config.max_pdf_mb,
                max_pages=self.config.max_pdf_pages,
                ocr_enabled=self.config.ocr_enabled,
                ocr_language=self.config.ocr_language,
                ocr_dpi=self.config.ocr_dpi,
                ocr_timeout_seconds=self.config.ocr_timeout_seconds,
                ocr_max_pages=self.config.ocr_max_pages,
            )
        )
        if not text or len(text) > self.config.max_text_chars:
            raise ProjectError(
                "Resume is empty after cleaning or exceeds the text limit."
            )
        return text

    def match_text(self, resume, description):
        resume, description = semantic_text(resume), semantic_text(description)
        if not resume or not description:
            raise ProjectError("Resume and job description must contain text.")
        vectors = self.embedding.encode([resume, description])
        return score_match(
            cosine_similarity(*vectors),
            self.extractor.extract(resume),
            self.extractor.job_skills(description),
            self.config,
        )

    def match_pdf(self, file, description):
        if not description or not description.strip():
            raise ProjectError("Enter a job description.")
        return self.match_text(self.resume_text(file), description)

    def bundle(self):
        with self._lock:
            if self._bundle is None:
                self._bundle = FaissJobIndex.load(self.config)
            return self._bundle

    def recommend_pdf(self, file, filters=None):
        bundle = self.bundle()
        resume = self.resume_text(file)
        vector = self.embedding.embed(resume)
        return JobRecommender(bundle, self.config).recommend(
            vector, self.extractor.extract(resume), filters
        )

    def statistics(self):
        try:
            return dataset_stats(self.bundle().jobs)
        except ProjectError:
            return dataset_stats(
                load_jobs(self.config.dataset_path, limit=self.config.dataset_limit),
                self.extractor,
            )
