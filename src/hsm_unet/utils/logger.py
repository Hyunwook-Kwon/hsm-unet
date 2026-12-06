import logging
from pathlib import Path
from typing import Optional


def setup_logger(save_dir: Optional[str] = None, name: str = "mamba3d"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.hasHandlers():
        logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)

    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(Path(save_dir) / "train.log")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger
