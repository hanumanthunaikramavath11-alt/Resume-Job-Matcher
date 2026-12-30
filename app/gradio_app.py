import html
import logging
from urllib.parse import urlsplit

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.config import ProjectError

log = logging.getLogger(__name__)
CSS = """
.gradio-container {max-width: 1180px !important; margin: auto !important;}
#intro {padding: 8px 0 16px; border-bottom: 1px solid var(--border-color-primary);}
#intro h1 {font-size: 2.05rem; letter-spacing: -0.04em; margin-bottom: 0.4rem;}
.score-panel {border: 1px solid var(--border-color-primary); border-radius: 12px;
  padding: 18px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px;}
.score-value {font-size: 1.9rem; font-weight: 700; color: var(--body-text-color);}
.score-label {font-size: .84rem; color: var(--body-text-color-subdued);}
.bar {height: 7px; background: var(--background-fill-secondary); border-radius: 10px;
  overflow:hidden; margin-top: 12px;}
.bar > div {background: #238b86; height:100%; border-radius: 10px;}
.job-card {border: 1px solid var(--border-color-primary); border-radius: 12px;
           padding: 16px 20px; margin: 10px 0;}
.job-card summary {cursor: pointer; font-weight: 600;}
.job-card p {margin: 6px 0;}
@media(max-width: 600px){.score-panel {grid-template-columns: 1fr;}}
"""


def safe(value):
    return html.escape(str(value), quote=True)


def pct(value):
    return "N/A" if value is None else f"{value:.1f}%"


def skills(values):
    return ", ".join(values) if values else "None detected"


def score_html(match):
    cards = []
    for title, value in (
        ("Overall match", match.overall),
        ("Semantic similarity", match.semantic),
        ("Skill coverage", match.coverage),
    ):
        width = 0 if value is None else value
        cards.append(
            f'<div><div class="score-label">{title}</div>'
            f'<div class="score-value">{pct(value)}</div>'
            f'<div class="bar"><div style="width:{width:.2f}%"></div></div></div>'
        )
    return '<div class="score-panel">' + "".join(cards) + "</div>"


def gap_markdown(match):
    # Names originate from a local trusted taxonomy, not the PDF or dataset.
    return (
        f"**Coverage basis:** {match.basis}\n\n"
        f"**Matched ({len(match.matched)}):** {skills(match.matched)}\n\n"
        f"**Missing ({len(match.missing)}):** {skills(match.missing)}\n\n"
        f"**Additional:** {skills(match.additional)}\n\n"
        f"**Target skills ({len(match.target)}):** {skills(match.target)}\n\n"
        f"**Preferred:** {skills(match.preferred)}\n\n"
        f"**Preferred matched:** {skills(match.preferred_matched)}\n\n"
        f"**Next step:** {match.advice}"
    )


def safe_url(url):
    try:
        parsed = urlsplit(url)
        return (
            url
            if parsed.scheme in {"https", "http"}
            and parsed.netloc
            and not parsed.username
            else ""
        )
    except ValueError:
        return ""


def recommendations_html(results):
    if not results:
        return (
            "<p>No eligible jobs. Try removing a filter or broadening your search.</p>"
        )
    cards = []
    for rank, result in enumerate(results, 1):
        job, match = result.job, result.match
        url = safe_url(job["url"])
        link = (
            (
                f'<p><a href="{safe(url)}" target="_blank" rel="noopener noreferrer">'
                "View original posting</a></p>"
            )
            if url
            else ""
        )
        description = safe(job["description"]).replace("\n", "<br>")
        cards.append(
            f'<article class="job-card"><h3>{rank}. {safe(job["title"])}'
            f" — {pct(match.overall)}</h3>"
            f"<p>{safe(job['company'] or 'Company not listed')} · "
            f"{safe(job['location'] or 'Location not listed')}</p>"
            f"<p>{safe(job['experience'])} {safe(job['job_type'])}</p>"
            f"<p>Semantic: {pct(match.semantic)} · Coverage: {pct(match.coverage)}</p>"
            f"<p>Coverage basis: {safe(match.basis)}</p>"
            f"<p><b>Matched:</b> {safe(skills(match.matched))}</p>"
            f"<p><b>Missing:</b> {safe(skills(match.missing))}</p>"
            f"<details><summary>Job description</summary><p>{description}</p></details>{link}</article>"
        )
    return "".join(cards)


def chart_rows(rows, title):
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    if rows:
        labels, values = zip(*reversed(rows))
        ax.barh(labels, values, color="#238b86")
        ax.set_xlabel("Job postings")
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.close(fig)
    return fig


def create_app(pipeline):
    def get_stats():
        try:
            stats = pipeline.statistics()
            source = "; ".join(stats["sources"])
            summary = (
                f"**{stats['jobs']:,} postings** · {stats['companies']:,} unique companies · "
                f"{stats['locations']:,} unique locations\n\nSource: {html.escape(source)}"
            )
            return (
                summary,
                chart_rows(stats["titles"], "Most common job titles"),
                chart_rows(
                    stats["skills"], "Most frequently detected target/preferred skills"
                ),
            )
        except ProjectError as exc:
            return str(exc), None, None

    def get_filter_updates():
        try:
            filters = pipeline.statistics()["filters"]
        except ProjectError:
            filters = {}
        return [
            gr.update(visible=bool(filters.get(field)), value="")
            for field in ("title", "location", "experience", "job_type")
        ]

    def analyze(file, description, progress=gr.Progress()):
        try:
            progress(0.15, desc="Reading resume (local OCR if needed)")
            result = pipeline.match_pdf(file, description)
            progress(1, desc="Analysis complete")
            return score_html(result), gap_markdown(result), "Analysis complete."
        except ProjectError as exc:
            return "", "", str(exc)
        except Exception as exc:
            log.error("Matching failed (%s)", type(exc).__name__)
            return "", "", "Unexpected matching error. Check the terminal logs."

    def recommend(file, title, location, experience, work_type, progress=gr.Progress()):
        try:
            progress(
                0.15, desc="Reading resume (local OCR if needed) and searching jobs"
            )
            results = pipeline.recommend_pdf(
                file,
                {
                    "title": title,
                    "location": location,
                    "experience": experience,
                    "job_type": work_type,
                },
            )
            progress(1, desc="Recommendations complete")
            return recommendations_html(
                results
            ), f"{len(results)} eligible recommendations."
        except ProjectError as exc:
            return "", str(exc)
        except Exception as exc:
            log.error("Recommendation failed (%s)", type(exc).__name__)
            return "", "Unexpected recommendation error. Check the terminal logs."

    theme = gr.themes.Soft(
        primary_hue="teal",
        neutral_hue="slate",
        font=["Arial", "sans-serif"],
        font_mono=["monospace"],
    )
    with gr.Blocks(
        title="Resume–Job Matcher",
        theme=theme,
        css=CSS,
        analytics_enabled=False,
        delete_cache=(60, 600),
    ) as demo:
        gr.Markdown(
            "# Resume–Job Matcher\n"
            "Assess skill coverage and explore jobs using local semantic search. "
            "Scores indicate textual compatibility, not hiring probability.",
            elem_id="intro",
        )
        with gr.Tab("Resume–Job Matching"):
            with gr.Row():
                with gr.Column(scale=2):
                    pdf = gr.File(
                        label="Resume (PDF)", file_types=[".pdf"], type="binary"
                    )
                    description = gr.Textbox(
                        label="Job description",
                        lines=12,
                        placeholder="Paste the role description here",
                    )
                    with gr.Row():
                        submit = gr.Button("Analyze match", variant="primary")
                        clear = gr.Button("Clear")
                with gr.Column(scale=3):
                    status = gr.Markdown(
                        "Upload a resume and enter the job description."
                    )
                    scores = gr.HTML()
                    gaps = gr.Markdown()
            submit.click(
                analyze, [pdf, description], [scores, gaps, status], api_name="analyze"
            )
            clear.click(
                lambda: (None, "", "", "", "Ready."),
                None,
                [pdf, description, scores, gaps, status],
                queue=False,
            )
        with gr.Tab("Job Recommendations"):
            with gr.Row():
                with gr.Column(scale=1):
                    rec_pdf = gr.File(
                        label="Resume (PDF)", file_types=[".pdf"], type="binary"
                    )
                    gr.Markdown("Optional filters (case-insensitive substring)")
                    title = gr.Textbox(label="Job title", visible=False)
                    location = gr.Textbox(label="Location", visible=False)
                    experience = gr.Textbox(label="Experience level", visible=False)
                    work_type = gr.Textbox(label="Job type", visible=False)
                    rec_btn = gr.Button("Recommend jobs", variant="primary")
                with gr.Column(scale=2):
                    rec_status = gr.Markdown(
                        "Build the dataset index before requesting jobs."
                    )
                    rec_output = gr.HTML()
            rec_btn.click(
                recommend,
                [rec_pdf, title, location, experience, work_type],
                [rec_output, rec_status],
                api_name="recommend",
            )
        with gr.Tab("Dataset Information"):
            summary = gr.Markdown()
            with gr.Row():
                titles = gr.Plot(label="Job titles")
                common_skills = gr.Plot(label="Requested skills")
            refresh = gr.Button("Refresh statistics")
            refresh.click(get_stats, None, [summary, titles, common_skills])
            refresh.click(
                get_filter_updates, None, [title, location, experience, work_type]
            )
        with gr.Tab("About"):
            gr.Markdown(
                "### How matching works\n"
                "PDF text → preprocessing → technical skills and sentence embeddings → cosine "
                "similarity and skill coverage. FAISS retrieves semantically similar postings, "
                "which are reranked with the same weighted score.\n\n"
                f"Current weights: **{pipeline.config.semantic_weight:.0%} semantic similarity**, "
                f"**{pipeline.config.skill_weight:.0%} skill coverage**. If no target skills "
                "are detected, the score uses semantic similarity alone.\n\n"
                "### Privacy and limitations\n"
                "CPU inference runs locally. The model may need an initial download. "
                "Uploaded files are temporarily cached by Gradio and expired periodically; "
                "close the app to end your session. Not an ATS or hiring decision tool. "
                "Scanned pages use local Tesseract OCR when needed (install Tesseract separately). OCR may misread symbols or low-quality scans. Skill mentions do not prove competency, and "
                "historical job listings may no longer be active.\n\n"
                "Python · Sentence Transformers · RapidFuzz · FAISS · Gradio"
            )
        demo.load(get_stats, None, [summary, titles, common_skills])
        demo.load(get_filter_updates, None, [title, location, experience, work_type])
    return demo.queue(default_concurrency_limit=1, max_size=8)
