import logging


def configure_logging():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    for name in ("httpx", "httpcore", "huggingface_hub", "transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)
