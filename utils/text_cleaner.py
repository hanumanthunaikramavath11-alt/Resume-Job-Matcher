import html
import re
import unicodedata

EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.I)
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ().-]{8,}\d)(?!\w)")
TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]*?)?\s*/?>")
PERSONAL_LINE = re.compile(
    r"^\s*(?:name|age|date of birth|dob|gender|sex|religion|caste|ethnicity|"
    r"marital status|nationality|address|phone|mobile|email)\s*[:=-]",
    re.I,
)


def clean_text(text: str, *, remove_contacts=True, deduplicate=True) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text or ""))
    text = re.sub(
        r"<(?:script|style)\b[^>]*>.*?</(?:script|style)>", " ", text, flags=re.I | re.S
    )
    text = re.sub(r"</?(?:p|div|li|br|h[1-6])\b[^>]*>", "\n", text, flags=re.I)
    text = TAG.sub(" ", text)
    text = "".join(
        c for c in text if c in "\n\t\r" or not unicodedata.category(c).startswith("C")
    )
    if remove_contacts:
        text = URL.sub(" ", EMAIL.sub(" ", text))
        text = PHONE.sub(
            lambda m: " " if len(re.sub(r"\D", "", m[0])) >= 10 else m[0], text
        )
    lines, seen = [], set()
    for line in text.splitlines():
        line = " ".join(line.split())
        if not line or (remove_contacts and PERSONAL_LINE.match(line)):
            continue
        if deduplicate and line.casefold() in seen:
            continue
        seen.add(line.casefold())
        lines.append(line)
    return "\n".join(lines)


def semantic_text(text: str) -> str:
    return clean_text(text)


def skill_text(text: str) -> str:
    return clean_text(text, deduplicate=False).casefold()
