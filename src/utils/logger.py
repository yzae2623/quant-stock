import sys
from pathlib import Path

from loguru import logger


def setup_logger(log_dir: str = "logs", level: str = "INFO") -> None:
    """配置 loguru 日志。"""
    Path(log_dir).mkdir(exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level=level, format="{time:HH:mm:ss} | {level:<7} | {message}")
    logger.add(f"{log_dir}/{{time:YYYY-MM-DD}}.log", rotation="1 day", retention="30 days", level=level)
