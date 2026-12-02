
"""Content-based recommendation model."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """TF-IDF and cosine-similarity based item recommender."""

    def __init__(
        self,
        max_features: int = 50000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,
        )
        self.tfidf_matrix: Optional[sparse.csr_matrix] = None
        self.books = pd.DataFrame()
        self.book_id_to_row: dict[str, int] = {}

    def fit(self, books: pd.DataFrame) -> "ContentBasedRecommender":
        if "book_id" not in books.columns or "content" not in books.columns:
            raise KeyError("Egitim icin 'book_id' ve 'content' sutunlari gerekli.")

        self.books = books.copy().reset_index(drop=True)
        self.books["book_id"] = self.books["book_id"].astype(str)
        contents = self.books["content"].fillna("").astype(str)
        if (contents.str.strip() == "").all():
            raise ValueError("TF-IDF icin kullanilabilir metin bulunamadi.")

        self.tfidf_matrix = self.vectorizer.fit_transform(contents)
        self.book_id_to_row = {
            str(book_id): index
            for index, book_id in enumerate(self.books["book_id"])
        }
        return self

    def get_similar_items(
        self,
        book_id: str,
        k: int = 5,
        exclude_ids: Optional[Iterable[str]] = None,
    ) -> pd.DataFrame:
        """Recommend the top-k items most similar to a selected item."""
        if k < 1:
            raise ValueError("k en az 1 olmalidir.")
        if self.tfidf_matrix is None:
            raise RuntimeError("Once recommender.fit(books) cagirilmalidir.")

        book_id = str(book_id)
        if book_id not in self.book_id_to_row:
            raise ValueError("Bilinmeyen kitap kimligi: {}".format(book_id))

        row = self.book_id_to_row[book_id]
        scores = cosine_similarity(
            self.tfidf_matrix[row],
            self.tfidf_matrix,
        ).ravel()
        excluded = {book_id}
        if exclude_ids:
            excluded.update(str(item) for item in exclude_ids)

        candidate_ids = np.array(
            [str(value) for value in self.books["book_id"]],
            dtype=object,
        )
        candidate_mask = np.array(
            [value not in excluded for value in candidate_ids],
            dtype=bool,
        )
        indices = np.flatnonzero(candidate_mask)
        if len(indices) == 0:
            return self.books.iloc[0:0].copy()

        ranked = indices[np.argsort(-scores[indices], kind="stable")[:k]]
        recommendations = self.books.iloc[ranked].copy()
        recommendations.insert(0, "score", scores[ranked])
        return recommendations

    def recommend_for_items(
        self,
        book_ids: Iterable[str],
        k: int = 5,
    ) -> pd.DataFrame:
        """Recommend items similar to the combined content profile of selected books."""
        if k < 1:
            raise ValueError("k en az 1 olmalidir.")
        if self.tfidf_matrix is None:
            raise RuntimeError("Once recommender.fit(books) cagirilmalidir.")

        selected_ids = list(dict.fromkeys(str(book_id) for book_id in book_ids))
        if not selected_ids:
            raise ValueError("En az bir kitap secin.")

        unknown_ids = [
            book_id for book_id in selected_ids
            if book_id not in self.book_id_to_row
        ]
        if unknown_ids:
            raise ValueError(
                "Katalogda bulunmayan kitap kimligi: {}".format(unknown_ids[0])
            )

        selected_rows = [
            self.book_id_to_row[book_id] for book_id in selected_ids
        ]
        profile = sparse.csr_matrix(
            np.asarray(self.tfidf_matrix[selected_rows].sum(axis=0)).reshape(1, -1)
        )
        scores = cosine_similarity(profile, self.tfidf_matrix).ravel()
        excluded_rows = set(selected_rows)
        candidate_indices = np.array(
            [
                index
                for index in range(len(self.books))
                if index not in excluded_rows
            ],
            dtype=int,
        )
        ranked = candidate_indices[
            np.argsort(-scores[candidate_indices], kind="stable")[:k]
        ]

        recommendations = self.books.iloc[ranked].copy()
        recommendations.insert(0, "score", scores[ranked])
        return recommendations

    def recommend_for_user(
        self,
        user_id: str,
        interactions: pd.DataFrame,
        k: int = 5,
        rating_threshold: float = 4.0,
    ) -> pd.DataFrame:
        """Build a user profile from positively rated or read items."""
        if k < 1:
            raise ValueError("k en az 1 olmalidir.")
        if self.tfidf_matrix is None:
            raise RuntimeError("Once recommender.fit(books) cagirilmalidir.")
        if "user_id" not in interactions.columns or "book_id" not in interactions.columns:
            raise KeyError("Etkilesimler 'user_id' ve 'book_id' sutunlarini icermeli.")

        frame = interactions.copy()
        frame["user_id"] = frame["user_id"].astype(str)
        frame["book_id"] = frame["book_id"].astype(str)
        if "rating" in frame.columns:
            frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce").fillna(0)
        else:
            frame["rating"] = 0

        user_rows = frame[
            (frame["user_id"] == str(user_id))
            & (frame["rating"] >= rating_threshold)
        ]
        interacted = set(frame.loc[frame["user_id"] == str(user_id), "book_id"].astype(str))

        if user_rows.empty and "is_read" in frame.columns:
            user_rows = frame[
                (frame["user_id"] == str(user_id))
                & frame["is_read"].fillna(False).astype(bool)
            ]

        profile_indices = [
            self.book_id_to_row[book_id]
            for book_id in user_rows["book_id"]
            if book_id in self.book_id_to_row
        ]
        if not profile_indices:
            raise ValueError("Kullanici icin bilinen pozitif etkileşim bulunamadi.")

        profile = sparse.csr_matrix(
            np.asarray(self.tfidf_matrix[profile_indices].sum(axis=0)).reshape(1, -1)
        )
        scores = cosine_similarity(profile, self.tfidf_matrix).ravel()
        candidate_mask = np.array(
            [
                str(book_id) not in interacted
                for book_id in self.books["book_id"]
            ],
            dtype=bool,
        )
        indices = np.flatnonzero(candidate_mask)
        ranked = indices[np.argsort(-scores[indices], kind="stable")[:k]]

        recommendations = self.books.iloc[ranked].copy()
        recommendations.insert(0, "score", scores[ranked])
        return recommendations
