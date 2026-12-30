import os
from tempfile import TemporaryDirectory

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from utils.config import Config, ProjectError
from utils.logger import configure_logging


def main():
    configure_logging()
    try:
        config = Config.from_env()
        with TemporaryDirectory(prefix="resume-job-matcher-") as directory:
            os.environ["GRADIO_TEMP_DIR"] = directory
            from app.gradio_app import create_app
            from app.pipeline import ResumeJobPipeline

            create_app(ResumeJobPipeline(config)).launch(
                server_name=config.host,
                server_port=config.port,
                share=False,
                show_error=False,
                max_file_size=f"{config.max_pdf_mb}mb",
            )
    except ProjectError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
