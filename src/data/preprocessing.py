
"""Cleaning and preprocessing utilities."""

from __future__ import annotations

import re
from typing import Iterable, Optional

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


PUNCTUATION_RE = re.compile(r"[^a-z0-9\s]")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(value: object) -> str:
    """Normalize text for TF-IDF feature extraction."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (list, tuple, set)):
        value = " ".join(str(item) for item in value)

    text = str(value).lower()
    text = PUNCTUATION_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    words = [word for word in text.split() if word not in ENGLISH_STOP_WORDS]
    return " ".join(words)


def prepare_books(books: pd.DataFrame) -> pd.DataFrame:
    """Clean metadata and create a combined content field."""
    frame = books.copy()
    for column in ("book_id", "title", "description", "publisher", "language_code"):
        if column not in frame.columns:
            frame[column] = ""

    frame["book_id"] = frame["book_id"].astype(str)
    frame["title"] = frame["title"].fillna("").astype(str)
    frame["description"] = frame["description"].fillna("").astype(str)
    frame["publisher"] = frame["publisher"].fillna("").astype(str)
    frame["language_code"] = frame["language_code"].fillna("").astype(str)

    if "authors" in frame.columns:
        frame["authors"] = frame["authors"].apply(
            lambda authors: " ".join(
                str(author.get("author_id", "")) + " " + str(author.get("role", ""))
                for author in authors
                if isinstance(author, dict)
            ) if isinstance(authors, list) else ""
        )
    else:
        frame["authors"] = ""

    frame["popular_shelves"] = (
        frame["popular_shelves"].apply(
            lambda shelves: " ".join(
                str(shelf.get("name", ""))
                for shelf in shelves
                if isinstance(shelf, dict)
            ) if isinstance(shelves, list) else ""
        )
        if "popular_shelves" in frame.columns
        else ""
    )

    frame = frame.drop_duplicates(subset=["book_id"], keep="first")
    frame = frame[frame["book_id"].str.strip() != ""]
    frame["content"] = (
        frame["title"].map(clean_text)
        + " "
        + frame["description"].map(clean_text)
        + " "
        + frame["authors"].map(clean_text)
        + " "
        + frame["popular_shelves"].map(clean_text)
        + " "
        + frame["publisher"].map(clean_text)
    ).map(clean_text)
    return frame.reset_index(drop=True)


def prepare_interactions(interactions: pd.DataFrame) -> pd.DataFrame:
    """Normalize interaction identifiers and positive-feedback fields."""
    frame = interactions.copy()
    required = ("user_id", "book_id")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError("Eksik etkileşim sutunlari: {}".format(", ".join(missing)))

    frame["user_id"] = frame["user_id"].astype(str)
    frame["book_id"] = frame["book_id"].astype(str)
    frame = frame[frame["user_id"].str.strip() != ""]
    frame = frame[frame["book_id"].str.strip() != ""]

    if "rating" in frame.columns:
        frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce").fillna(0)
    else:
        frame["rating"] = 0
    if "is_read" not in frame.columns:
        frame["is_read"] = False
    else:
        frame["is_read"] = (
            frame["is_read"]
            .fillna(False)
            .replace(
                {
                    "true": True,
                    "True": True,
                    "false": False,
                    "False": False,
                }
            )
            .astype(bool)
        )

    frame["positive"] = (frame["rating"] >= 4) | (
        (frame["rating"] == 0) & frame["is_read"]
    )
    return frame.drop_duplicates(
        subset=["user_id", "book_id"], keep="last"
    ).reset_index(drop=True)


def per_user_train_test_split(
    interactions: pd.DataFrame,
    test_ratio: float = 0.2,
    random_state: int = 42,
    positive_only: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split positive interactions while retaining each user in the training set."""
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio 0 ile 1 arasinda olmalidir.")

    frame = prepare_interactions(interactions)
    if positive_only:
        frame = frame[frame["positive"]].copy()
    if frame.empty:
        return frame.copy(), frame.copy()

    counts = frame.groupby("user_id").size()
    eligible_users = counts[counts >= 2].index
    eligible = frame[frame["user_id"].isin(eligible_users)].copy()
    test_parts = []
    train_parts = []

    for _, user_rows in eligible.groupby("user_id"):
        shuffled = user_rows.sample(
            frac=1.0,
            random_state=random_state + len(train_parts),
        )
        test_size = max(1, int(round(len(shuffled) * test_ratio)))
        test_size = min(test_size, len(shuffled) - 1)
        test_parts.append(shuffled.iloc[:test_size])
        train_parts.append(shuffled.iloc[test_size:])

    other = frame[~frame["user_id"].isin(eligible_users)]
    train_frame = pd.concat(train_parts + [other], ignore_index=True) if train_parts else other.copy()
    test_frame = pd.concat(test_parts, ignore_index=True) if test_parts else frame.iloc[0:0].copy()
    return train_frame.reset_index(drop=True), test_frame.reset_index(drop=True)
