
"""Small reusable project helpers."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Iterable


def ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_pickle(value: Any, path: str | Path) -> None:
    destination = Path(path)
    ensure_directory(destination.parent)
    with destination.open("wb") as output:
        pickle.dump(value, output, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: str | Path) -> Any:
    with Path(path).open("rb") as source:
        return pickle.load(source)


def save_json(value: Any, path: str | Path, ensure_ascii: bool = False) -> None:
    destination = Path(path)
    ensure_directory(destination.parent)
    with destination.open("w", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=ensure_ascii, indent=2)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as source:
        return json.load(source)


def format_recommendation(row) -> str:
    title = row.get("title", "") if hasattr(row, "get") else ""
    publisher = row.get("publisher", "") if hasattr(row, "get") else ""
    score = row.get("score", 0.0) if hasattr(row, "get") else 0.0
    return "{} | {} | skor: {:.4f}".format(title or "Baslik yok", publisher or "-", score)
