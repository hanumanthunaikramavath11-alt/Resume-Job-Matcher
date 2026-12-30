import json
import re
from dataclasses import dataclass

from rapidfuzz import fuzz, process

from utils.config import ProjectError
from utils.text_cleaner import clean_text

# These can be ordinary words or letters; demand contextual evidence/case.
AMBIGUOUS = {
    "c",
    "r",
    "go",
    "rust",
    "lambda",
    "spark",
    "cv",
    "js",
    "ts",
    "ml",
    "dl",
    "rag",
    "git",
    "s3",
    "ner",
    "sql",
    "oop",
    "bert",
    "lora",
}
CONTEXT = re.compile(
    r"\b(?:skills?|languages?|programming|proficient|experience|"
    r"knowledge|proficiency|expertise|coding|stack|familiar|using|"
    r"develop(?:ment|ed)?|worked|required|preferred|nice to have)\b",
    re.I,
)
PREFERRED = re.compile(
    r"\b(?:preferred|nice[- ]to[- ]have|desirable|bonus|a plus|optional)\b", re.I
)
REQUIRED = re.compile(
    r"\b(?:required|requirements?|must[- ]have|essential|mandatory|minimum qualifications)\b",
    re.I,
)
NEGATED = re.compile(
    r"\b(?:no experience (?:with|in)|not familiar with|do not know|"
    r"not required|no knowledge of|without experience (?:in|with))\b",
    re.I,
)
TOKEN = re.compile(r"(?<![\w+#])(?:\.?[\w]+(?:[.+/#-][\w+#]+)*\+{0,2}#?)(?![\w+#])")


@dataclass(frozen=True)
class JobSkills:
    target: frozenset
    preferred: frozenset
    basis: str


class SkillExtractor:
    def __init__(self, taxonomy_path, threshold=92):
        self.threshold = threshold
        try:
            taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
            self.aliases = {}
            self.canonical = set()
            for skills in taxonomy.values():
                for name, aliases in skills.items():
                    self.canonical.add(name)
                    for alias in [name, *aliases]:
                        key = alias.casefold()
                        if key in self.aliases and self.aliases[key] != name:
                            raise ValueError("Duplicate alias")
                        self.aliases[key] = name
        except (ValueError, OSError, TypeError, AttributeError) as exc:
            raise ProjectError("Invalid or missing skills taxonomy.") from exc
        # Boundary excludes word chars and language symbols, but allows sentence punctuation.
        alternatives = sorted(self.aliases, key=len, reverse=True)
        self.pattern = re.compile(
            r"(?<![\w+#])(?:"
            + "|".join(re.escape(a) for a in alternatives)
            + r")(?![\w+#]|\.[A-Za-z0-9])",
            re.I,
        )
        # Only long, single-token technology aliases are eligible for fuzzy matching.
        self.fuzzy_terms = sorted(
            a
            for a in self.aliases
            if len(a) >= 7
            and re.fullmatch(r"[a-z0-9-]+", a)
            and a
            not in {
                "regression",
                "classification",
                "clustering",
                "algorithms",
                "statistics",
                "embeddings",
                "embedding",
                "tokenization",
                "transformers",
                "autoencoders",
                "microservices",
            }
        )

    def extract(self, text, *, fuzzy=True):
        found = set()
        for line in clean_text(text, deduplicate=False).splitlines():
            if NEGATED.search(line):
                continue  # conservative line-level suppression; not full negation parsing
            for match in self.pattern.finditer(line):
                alias = match[0].casefold()
                if alias in AMBIGUOUS:
                    context = bool(CONTEXT.search(line) or re.search(r"[,;|]", line))
                    suffix = line[match.end() :]
                    if alias in {"c", "r"}:
                        if re.match(r"(?:-[A-Za-z]|&)", suffix) or not (
                            context or line.strip() == match[0].upper()
                        ):
                            continue
                    elif alias == "go":
                        if (
                            not context
                            or match[0].islower()
                            or re.match(
                                r"\s+(?:to|ahead|over|through|back|along|out|above|beyond)\b",
                                suffix,
                                re.I,
                            )
                            or re.match(r"-to\b", suffix, re.I)
                        ):
                            continue
                    elif alias == "cv":
                        if not re.search(
                            r"\b(?:vision|image|video|opencv|yolo)\b", line, re.I
                        ):
                            continue
                    elif alias in {"rust", "lambda", "spark", "rag"}:
                        if not context or match[0].islower():
                            continue
                    elif not context and not match[0].isupper() and alias != "git":
                        continue
                found.add(self.aliases[alias])
            if fuzzy and self.fuzzy_terms:
                for match in TOKEN.finditer(line):
                    word = match[0].casefold()
                    if (
                        len(word) < 7
                        or word in self.aliases
                        or not re.fullmatch(r"[a-z0-9-]+", word)
                    ):
                        continue
                    hit = process.extractOne(
                        word,
                        self.fuzzy_terms,
                        scorer=fuzz.ratio,
                        score_cutoff=self.threshold,
                    )
                    if hit and abs(len(word) - len(hit[0])) <= 2:
                        found.add(self.aliases[hit[0]])
        return frozenset(found)

    def job_skills(self, description):
        required, preferred, unspecified = set(), set(), set()
        state = None
        for line in clean_text(description, deduplicate=False).splitlines():
            # Recognize headings and inline markers; prefer explicit preferred on mixed lines.
            if PREFERRED.search(line) and REQUIRED.search(line):
                unspecified.update(self.extract(line))
                continue
            if PREFERRED.search(line):
                state = "preferred" if line.rstrip().endswith(":") else state
                preferred.update(self.extract(line))
            elif REQUIRED.search(line):
                state = "required" if line.rstrip().endswith(":") else state
                required.update(self.extract(line))
            elif re.match(r"^[A-Za-z ]{3,40}:$", line):
                state = None
            else:
                {"required": required, "preferred": preferred, None: unspecified}[
                    state
                ].update(self.extract(line))
        if required:
            target = required
            basis = "explicit required skills"
        else:
            target = unspecified - preferred
            basis = "unclassified mentioned skills (not confirmed requirements)"
        return JobSkills(frozenset(target), frozenset(preferred - target), basis)
