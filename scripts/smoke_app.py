"""Exercise the running localhost Gradio API using an ephemeral fictional resume."""

import argparse
import io
from pathlib import Path
from tempfile import TemporaryDirectory

from gradio_client import Client, handle_file
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from PIL import Image, ImageDraw, ImageFont


SAMPLE_LINES = (
    "Sample engineering candidate (fictional)",
    "Skills: Python, Pandas, SQL, scikit-learn, FastAPI, Git",
    "Built a machine learning classifier on tabular data.",
    "Developed REST APIs with Python and PostgreSQL.",
)


def make_resume_pdf(path, scanned=False):
    document = canvas.Canvas(str(path), pagesize=(612, 792))
    if scanned:
        # A genuine image-only page, not a PDF with hidden searchable text.
        with Image.new("RGB", (1836, 2376), "white") as image, io.BytesIO() as buffer:
            draw = ImageDraw.Draw(image)
            font = ImageFont.load_default(size=50)
            for index, line in enumerate(SAMPLE_LINES):
                draw.text((120, 140 + index * 110), line, fill="black", font=font)
            image.save(buffer, format="PNG")
            buffer.seek(0)
            document.drawImage(ImageReader(buffer), 0, 0, width=612, height=792)
    else:
        text = document.beginText(60, 730)
        for line in SAMPLE_LINES:
            text.textLine(line)
        document.drawText(text)
    document.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--expected-recommendations", type=int, default=5)
    parser.add_argument("--expected-jobs", type=int)
    parser.add_argument(
        "--scanned", action="store_true", help="Use an image-only PDF to test OCR."
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="rjm-smoke-") as directory:
        pdf = Path(directory) / "fictional_resume.pdf"
        make_resume_pdf(pdf, scanned=args.scanned)

        client = Client(args.url, verbose=False)
        result = client.predict(
            handle_file(str(pdf)),
            "Required skills: Python, SQL, Docker\nPreferred: AWS",
            api_name="/analyze",
        )
        assert "Overall match" in result[0], "Match score was not returned."
        assert "**Matched (2):** Python, SQL" in result[1], "Incorrect skill matches."
        assert "**Missing (1):** Docker" in result[1], "Incorrect missing skills."
        assert "Analysis complete" in result[2], "Analysis did not complete."
        print("PASS: PDF upload, score and skill-gap analysis")

        jobs_html, status = client.predict(
            handle_file(str(pdf)), "", "", "", "", api_name="/recommend"
        )
        assert (
            jobs_html.count('article class="job-card"') == args.expected_recommendations
        )
        assert f"{args.expected_recommendations} eligible" in status
        print(f"PASS: {args.expected_recommendations} recommendations")

        _, status = client.predict(
            handle_file(str(pdf)),
            "",
            "Clearly nonexistent location",
            "",
            "",
            api_name="/recommend",
        )
        assert "0 eligible" in status, "Empty filter result failed."
        print("PASS: no eligible jobs")

        if args.expected_jobs is not None:
            summary, titles, skills = client.predict(api_name="/get_stats")
            assert f"{args.expected_jobs:,} postings" in summary
            assert titles is not None and skills is not None
            print(f"PASS: statistics for {args.expected_jobs:,} jobs and both plots")


if __name__ == "__main__":
    main()
