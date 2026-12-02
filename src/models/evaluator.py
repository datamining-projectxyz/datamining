
"""Offline evaluation metrics for recommendations."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


def precision_at_k(recommended: Iterable[str], relevant: Iterable[str], k: int = 5) -> float:
    recommended_items = [str(item) for item in list(recommended)[:k]]
    relevant_items = {str(item) for item in relevant}
    if not recommended_items:
        return 0.0
    hits = sum(item in relevant_items for item in recommended_items)
    return hits / len(recommended_items)


def recall_at_k(recommended: Iterable[str], relevant: Iterable[str], k: int = 5) -> float:
    recommended_items = {str(item) for item in list(recommended)[:k]}
    relevant_items = {str(item) for item in relevant}
    if not relevant_items:
        return 0.0
    return len(recommended_items & relevant_items) / len(relevant_items)


def average_precision_at_k(recommended: Iterable[str], relevant: Iterable[str], k: int = 5) -> float:
    recommended_items = [str(item) for item in list(recommended)[:k]]
    relevant_items = {str(item) for item in relevant}
    if not relevant_items:
        return 0.0

    hit_count = 0
    precision_sum = 0.0
    for rank, item in enumerate(recommended_items, start=1):
        if item in relevant_items:
            hit_count += 1
            precision_sum += hit_count / rank
    return precision_sum / min(len(relevant_items), k)


def mean_average_precision(
    recommendations: Mapping[str, Sequence[str]],
    relevant_by_user: Mapping[str, Iterable[str]],
    k: int = 5,
) -> float:
    values = []
    for user_id, recommended in recommendations.items():
        relevant = relevant_by_user.get(str(user_id), [])
        values.append(average_precision_at_k(recommended, relevant, k=k))
    return float(np.mean(values)) if values else 0.0


def evaluate_recommender(
    recommender,
    train_interactions: pd.DataFrame,
    test_interactions: pd.DataFrame,
    k: int = 5,
) -> dict[str, float]:
    """Evaluate per-user recommendations against a positive-feedback test set."""
    relevant_by_user = (
        test_interactions.groupby("user_id")["book_id"]
        .apply(lambda values: [str(value) for value in values])
        .to_dict()
    )
    recommendations = {}

    for user_id in relevant_by_user:
        try:
            results = recommender.recommend_for_user(
                str(user_id),
                train_interactions,
                k=k,
            )
            recommendations[str(user_id)] = results["book_id"].astype(str).tolist()
        except (ValueError, KeyError):
            recommendations[str(user_id)] = []

    precision_values = [
        precision_at_k(recommendations[user], relevant_by_user[user], k=k)
        for user in relevant_by_user
    ]
    recall_values = [
        recall_at_k(recommendations[user], relevant_by_user[user], k=k)
        for user in relevant_by_user
    ]

    return {
        "precision_at_{}".format(k): float(np.mean(precision_values)) if precision_values else 0.0,
        "recall": float(np.mean(recall_values)) if recall_values else 0.0,
        "map": mean_average_precision(recommendations, relevant_by_user, k=k),
        "users_evaluated": len(relevant_by_user),
    }
