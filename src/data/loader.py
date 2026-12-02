
"""Data loading utilities for Goodreads gzip JSON Lines files."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterable, Iterator, Optional, Union

import pandas as pd


PathLike = Union[str, Path]


def iter_jsonl_gzip(path: PathLike, max_rows: Optional[int] = None) -> Iterator[dict]:
    """Stream records from a gzip-compressed JSON Lines file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError("Veri dosyasi bulunamadi: {}".format(file_path))

    with gzip.open(file_path, "rt", encoding="utf-8") as source:
        for index, line in enumerate(source):
            if max_rows is not None and index >= max_rows:
                break
            line = line.strip()
            if line:
                yield json.loads(line)


def load_jsonl_gzip(path: PathLike, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load a gzip JSON Lines file into a pandas DataFrame."""
    records = iter_jsonl_gzip(path, max_rows=max_rows)
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        return frame
    return frame


def load_books(data_dir: PathLike, category: str = "children", max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load a Goodreads books file for the selected category."""
    path = Path(data_dir) / "goodreads_books_{}.json.gz".format(category)
    return load_jsonl_gzip(path, max_rows=max_rows)


def load_interactions(data_dir: PathLike, category: str = "children", max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load a Goodreads interaction file for the selected category."""
    path = Path(data_dir) / "goodreads_interactions_{}.json.gz".format(category)
    return load_jsonl_gzip(path, max_rows=max_rows)


def load_reviews(data_dir: PathLike, category: str = "children", max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load a Goodreads reviews file for the selected category."""
    path = Path(data_dir) / "goodreads_reviews_{}.json.gz".format(category)
    return load_jsonl_gzip(path, max_rows=max_rows)


def merge_books_with_interactions(
    books: pd.DataFrame,
    interactions: pd.DataFrame,
) -> pd.DataFrame:
    """Attach interaction records to available book metadata."""
    if "book_id" not in books.columns:
        raise KeyError("books verisinde 'book_id' sutunu gerekli.")
    if "book_id" not in interactions.columns:
        raise KeyError("interactions verisinde 'book_id' sutunu gerekli.")

    books = books.copy()
    books["book_id"] = books["book_id"].astype(str)
    interactions = interactions.copy()
    interactions["book_id"] = interactions["book_id"].astype(str)
    return interactions.merge(books, on="book_id", how="left", validate="many_to_one")
