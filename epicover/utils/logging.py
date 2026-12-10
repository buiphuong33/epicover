"""Log ra stdout và ra tệp, một dòng một sự kiện."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

_FMT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"


def setup_logging(log_file: Optional[str | Path] = None, level: int = logging.INFO) -> logging.Logger:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level, format=_FMT, handlers=handlers, force=True)
    return logging.getLogger("epicover")


class JsonlWriter:
    """Ghi từng bản ghi metric ra jsonl để vẽ lại sau."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: Dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")
